#pragma once

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace wire {
constexpr size_t chunk_size = 1152;
constexpr size_t header_size = 32;
constexpr size_t max_message = 8 * 1024 * 1024;
enum Kind : uint8_t { control=1, ack=2, stereo_png=3, truth=4 };
inline void le16(std::vector<uint8_t>& out, uint16_t v) { out.push_back(v); out.push_back(v >> 8); }
inline void le32(std::vector<uint8_t>& out, uint32_t v) { le16(out,v); le16(out,v>>16); }
inline void le64(std::vector<uint8_t>& out, uint64_t v) { le32(out,v); le32(out,v>>32); }
inline uint16_t u16(const uint8_t* p) { return uint16_t(p[0]) | uint16_t(p[1])<<8; }
inline uint32_t u32(const uint8_t* p) { return uint32_t(u16(p)) | uint32_t(u16(p+2))<<16; }
inline uint64_t u64(const uint8_t* p) { return uint64_t(u32(p)) | uint64_t(u32(p+4))<<32; }
inline uint32_t crc32(const uint8_t* data, size_t size) {
  static const std::array<uint32_t,256> table=[] {
    std::array<uint32_t,256> values{};
    for(uint32_t i=0;i<256;++i) {
      uint32_t crc=i;
      for(int bit=0;bit<8;++bit)crc=(crc>>1)^(0xedb88320u&-(crc&1u));
      values[i]=crc;
    }
    return values;
  }();
  uint32_t crc=0xffffffffu;
  for(size_t i=0;i<size;++i)crc=(crc>>8)^table[(crc^data[i])&255];
  return ~crc;
}
struct Message { uint8_t kind; uint32_t id; uint64_t stamp; std::vector<uint8_t> payload; };
inline std::vector<std::vector<uint8_t>> encode(const Message& message) {
  if(message.payload.size()>max_message) throw std::runtime_error("SUD1 message exceeds 8 MiB");
  size_t count=std::max<size_t>(1,(message.payload.size()+chunk_size-1)/chunk_size);
  std::vector<std::vector<uint8_t>> packets; packets.reserve(count);
  for(size_t i=0;i<count;++i) {
    size_t start=i*chunk_size, length=std::min(chunk_size,message.payload.size()-start);
    std::vector<uint8_t> p{'S','U','D','1',1,message.kind,0,0};
    le32(p,message.id);le16(p,i);le16(p,count);le32(p,message.payload.size());le64(p,message.stamp);
    le32(p,crc32(message.payload.data()+start,length));
    p.insert(p.end(),message.payload.begin()+start,message.payload.begin()+start+length);
    packets.emplace_back(std::move(p));
  }
  return packets;
}
inline void send(int fd,const sockaddr_in& to,const Message& message) {
  for(const auto& p:encode(message))
    if(sendto(fd,p.data(),p.size(),0,reinterpret_cast<const sockaddr*>(&to),sizeof(to))!=(ssize_t)p.size())
      throw std::runtime_error("UDP sendto failed");
}
class Reassembler {
  struct Pending { size_t total; uint64_t stamp; std::vector<std::vector<uint8_t>> parts;
    size_t received=0; std::chrono::steady_clock::time_point since=std::chrono::steady_clock::now(); };
  std::map<std::tuple<uint32_t,uint16_t,uint8_t,uint32_t>,Pending> pending_;
 public:
  bool push(const uint8_t* p,size_t size,const sockaddr_in& from,Message& out) {
    if(size<header_size || std::memcmp(p,"SUD1",4) || p[4]!=1 || p[5]<1 || p[5]>5 || p[6] || p[7]) return false;
    uint32_t id=u32(p+8),total=u32(p+16);uint16_t index=u16(p+12),count=u16(p+14);
    if(!count || index>=count || total>max_message || count!=std::max<size_t>(1,(size_t(total)+chunk_size-1)/chunk_size)) return false;
    size_t length=std::min(chunk_size,size_t(total)-size_t(index)*chunk_size);
    if(size!=header_size+length || u32(p+28)!=crc32(p+header_size,length)) return false;
    auto key=std::make_tuple(from.sin_addr.s_addr,from.sin_port,p[5],id);
    auto it=pending_.find(key);
    if(it==pending_.end() || it->second.total!=total || it->second.stamp!=u64(p+20)) {
      pending_.erase(key);
      it=pending_.emplace(key,Pending{total,u64(p+20),std::vector<std::vector<uint8_t>>(count)}).first;
    }
    auto& item=it->second;
    if(item.parts[index].empty()) { item.parts[index].assign(p+header_size,p+size);++item.received; }
    if(item.received!=count) return false;
    out.kind=p[5];out.id=id;out.stamp=item.stamp;out.payload.clear();out.payload.reserve(total);
    for(const auto& part:item.parts) out.payload.insert(out.payload.end(),part.begin(),part.end());
    pending_.erase(it);return out.payload.size()==total;
  }
  void expire() {
    auto now=std::chrono::steady_clock::now();
    for(auto it=pending_.begin();it!=pending_.end();) {
      if(now-it->second.since>std::chrono::seconds(3)) it=pending_.erase(it);else ++it;
    }
  }
};
inline void be32(std::vector<uint8_t>& out,uint32_t v) {
  out.push_back(v>>24);out.push_back(v>>16);out.push_back(v>>8);out.push_back(v);
}
inline void png_chunk(std::vector<uint8_t>& out,const char* type,const std::vector<uint8_t>& data) {
  be32(out,data.size());size_t start=out.size();
  out.insert(out.end(),type,type+4);out.insert(out.end(),data.begin(),data.end());
  be32(out,crc32(out.data()+start,out.size()-start));
}
class Bits {
  std::vector<uint8_t> bytes_;
  uint32_t bits_=0;int count_=0;
 public:
  void put(uint32_t value,int count) {
    bits_|=value<<count_;count_+=count;
    while(count_>=8){bytes_.push_back(bits_&255);bits_>>=8;count_-=8;}
  }
  std::vector<uint8_t> finish(){if(count_)bytes_.push_back(bits_&255);return std::move(bytes_);}
};
inline uint32_t reverse(uint32_t code,int count) {
  uint32_t out=0;for(int i=0;i<count;++i){out=(out<<1)|(code&1);code>>=1;}return out;
}
inline void fixed_symbol(Bits& out,uint32_t symbol) {
  uint32_t code;int count;
  if(symbol<=143){code=0x30+symbol;count=8;}
  else if(symbol<=255){code=0x190+symbol-144;count=9;}
  else if(symbol<=279){code=symbol-256;count=7;}
  else {code=0xc0+symbol-280;count=8;}
  out.put(reverse(code,count),count);
}
inline void length_distance_one(Bits& out,size_t length) {
  static const int bases[]={3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
  static const int extras[]={0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
  for(int i=0;i<29;++i)if(length>=size_t(bases[i]) && length<size_t(bases[i]+(1<<extras[i]))) {
    fixed_symbol(out,257+i);out.put(length-bases[i],extras[i]);out.put(0,5);return;
  }
  throw std::runtime_error("invalid DEFLATE run length");
}
// PNG RGB8 with a small RFC 1951 fixed-Huffman DEFLATE encoder. It only
// recognizes repeated-byte runs, which efficiently compress black backgrounds.
// No libpng/zlib dependency; the receiver still sees an ordinary PNG.
inline std::vector<uint8_t> png_rgb(const std::vector<uint8_t>& rgb,uint32_t width,uint32_t height) {
  if(!width || !height || rgb.size()!=size_t(width)*height*3) throw std::runtime_error("invalid RGB image");
  std::vector<uint8_t> raw;raw.reserve(size_t(height)*(size_t(width)*3+1));
  for(uint32_t y=0;y<height;++y) {
    raw.push_back(0);auto begin=rgb.begin()+size_t(y)*width*3;
    raw.insert(raw.end(),begin,begin+size_t(width)*3);
  }
  std::vector<uint8_t> deflate{0x78,0x01};
  Bits bits;bits.put(3,3); // final block, fixed-Huffman coding
  for(size_t i=0;i<raw.size();) {
    size_t run=0;
    if(i>0 && raw[i]==raw[i-1])
      while(i+run<raw.size() && run<258 && raw[i+run]==raw[i-1])++run;
    if(run>=3){length_distance_one(bits,run);i+=run;}
    else {fixed_symbol(bits,raw[i]);++i;}
  }
  fixed_symbol(bits,256);auto coded=bits.finish();
  deflate.insert(deflate.end(),coded.begin(),coded.end());
  uint32_t a=1,b=0;
  for(uint8_t c:raw) {a=(a+c)%65521;b=(b+a)%65521;}
  be32(deflate,(b<<16)|a);
  std::vector<uint8_t> png{137,80,78,71,13,10,26,10};
  std::vector<uint8_t> ihdr;be32(ihdr,width);be32(ihdr,height);
  ihdr.insert(ihdr.end(),{8,2,0,0,0});png_chunk(png,"IHDR",ihdr);
  png_chunk(png,"IDAT",deflate);png_chunk(png,"IEND",{});return png;
}
} // namespace wire
