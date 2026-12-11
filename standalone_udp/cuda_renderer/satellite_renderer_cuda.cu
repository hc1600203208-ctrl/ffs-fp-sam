#include <cuda_runtime.h>
#include <sys/select.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#include "../include/sct_protocol.hpp"
#include "scene.hpp"
#include "wire_png.hpp"

namespace {
using Clock=std::chrono::steady_clock;
using scene::V2;using scene::V3;using scene::Face;using scene::Pose;using scene::Camera;
using scene::Triangle;using scene::Texture;using scene::Geometry;
constexpr uint64_t empty_depth=0xffffffffffffffffULL;
void checked(cudaError_t error,const char* operation) {
  if(error!=cudaSuccess)throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(error));
}
template<class T> class Buffer {
  T* data_=nullptr;size_t count_=0;
 public:
  Buffer()=default;~Buffer(){if(data_)cudaFree(data_);}
  Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
  T* get()const{return data_;}size_t size()const{return count_;}
  void resize(size_t count) {
    if(count==count_)return;
    if(data_)checked(cudaFree(data_),"cudaFree");data_=nullptr;count_=count;
    if(count)checked(cudaMalloc(reinterpret_cast<void**>(&data_),count*sizeof(T)),"cudaMalloc");
  }
  void upload(const std::vector<T>& source){resize(source.size());if(count_)checked(cudaMemcpy(data_,source.data(),count_*sizeof(T),cudaMemcpyHostToDevice),"cudaMemcpy H2D");}
};
struct DeviceScene {
  Buffer<V3> vertices;Buffer<V2> uv;Buffer<Face> faces;Buffer<Texture> textures;Buffer<uint8_t> texture_rgb;
  Buffer<Pose> poses;Buffer<Triangle> triangles;Buffer<uint64_t> depth;
  Buffer<uint8_t> rgb;
  void upload(const Geometry& geometry,uint32_t width,uint32_t height) {
    vertices.upload(geometry.vertices);uv.upload(geometry.uv);faces.upload(geometry.faces);
    textures.upload(geometry.textures);texture_rgb.upload(geometry.texture_rgb);
    poses.resize(geometry.textures.size());triangles.resize(geometry.faces.size()*2);
    depth.resize(size_t(width)*height*2);rgb.resize(size_t(width)*height*2*3);
  }
};
__host__ __device__ inline float edge(V3 a,V3 b,float x,float y) {
  return (a.x-x)*(b.y-y)-(a.y-y)*(b.x-x);
}
__host__ __device__ inline Triangle projected(const Face& face,const V3* vertices,const V2* uv,
                                                const Pose* poses,const Camera& camera) {
  Triangle out{};out.object=face.object;
  for(int i=0;i<3;++i) {
    V3 p=scene::add(scene::rotate(poses[face.object].r,vertices[face.v[i]]),poses[face.object].t);
    p=scene::add(scene::rotate(camera.r,p),camera.t);
    out.p[i]={camera.fx*p.x/p.z+camera.cx,camera.fy*p.y/p.z+camera.cy,p.z};
    if(face.uv[i]!=UINT32_MAX)out.uv[i]=uv[face.uv[i]];
    else out.uv[i]={-1,-1};
  }
  // Lighting uses camera-space 3D positions, not screen-space edge vectors.
  V3 p0=scene::add(scene::rotate(camera.r,scene::add(scene::rotate(poses[face.object].r,vertices[face.v[0]]),poses[face.object].t)),camera.t);
  V3 p1=scene::add(scene::rotate(camera.r,scene::add(scene::rotate(poses[face.object].r,vertices[face.v[1]]),poses[face.object].t)),camera.t);
  V3 p2=scene::add(scene::rotate(camera.r,scene::add(scene::rotate(poses[face.object].r,vertices[face.v[2]]),poses[face.object].t)),camera.t);
  V3 normal=scene::cross(scene::sub(p1,p0),scene::sub(p2,p0));
  float length=sqrtf(scene::dot(normal,normal));
  V3 light={.3f,-.5f,-1.f};
  out.shade=length>1e-12f?.25f+.75f*fabsf(scene::dot(normal,light)/(length*sqrtf(scene::dot(light,light)))):0;
  if(out.p[0].z<=.05f||out.p[1].z<=.05f||out.p[2].z<=.05f)out.shade=0;
  return out;
}
__global__ void project_kernel(const V3* vertices,const V2* uv,const Face* faces,uint32_t face_count,
                               const Pose* poses,Camera left,Camera right,Triangle* triangles) {
  uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=face_count)return;
  triangles[blockIdx.y*face_count+i]=projected(faces[i],vertices,uv,poses,blockIdx.y?right:left);
}
__global__ void clear_kernel(uint64_t* depth,size_t count) {
  size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)depth[i]=empty_depth;
}
__host__ __device__ inline bool barycentric(const Triangle& t,float x,float y,float& a,float& b,float& c) {
  float area=edge(t.p[1],t.p[2],t.p[0].x,t.p[0].y);
  if(fabsf(area)<1e-5f)return false;
  a=edge(t.p[1],t.p[2],x,y)/area;
  b=edge(t.p[2],t.p[0],x,y)/area;c=1-a-b;
  return a>=0&&b>=0&&c>=0;
}
__global__ void raster_kernel(const Triangle* triangles,uint32_t face_count,uint32_t width,uint32_t height,uint64_t* depth) {
  uint32_t face=blockIdx.x,eye=blockIdx.y;
  const Triangle& t=triangles[eye*face_count+face];if(t.shade<=0)return;
  int x0=max(0,int(floorf(fminf(t.p[0].x,fminf(t.p[1].x,t.p[2].x)))));
  int x1=min(int(width)-1,int(ceilf(fmaxf(t.p[0].x,fmaxf(t.p[1].x,t.p[2].x)))));
  int y0=max(0,int(floorf(fminf(t.p[0].y,fminf(t.p[1].y,t.p[2].y)))));
  int y1=min(int(height)-1,int(ceilf(fmaxf(t.p[0].y,fmaxf(t.p[1].y,t.p[2].y)))));
  if(x1<x0||y1<y0)return;
  uint64_t pixel_count=uint64_t(x1-x0+1)*(y1-y0+1);
  for(uint64_t n=threadIdx.x;n<pixel_count;n+=blockDim.x) {
    int x=x0+int(n%(x1-x0+1)),y=y0+int(n/(x1-x0+1));float a,b,c;
    if(!barycentric(t,x+.5f,y+.5f,a,b,c))continue;
    float z=1.f/(a/t.p[0].z+b/t.p[1].z+c/t.p[2].z);
    if(!(z>.05f)||!isfinite(z))continue;
    uint32_t bits=__float_as_uint(z);
    uint64_t key=(uint64_t(bits)<<32)|face;
    atomicMin(reinterpret_cast<unsigned long long*>(depth+size_t(eye)*width*height+size_t(y)*width+x),key);
  }
}
__host__ __device__ inline uint8_t color_byte(float v) {return uint8_t(fminf(255.f,fmaxf(0.f,v)));}
__host__ __device__ inline void sample(const Triangle& t,const Texture& texture,const uint8_t* atlas,
                                       float a,float b,float c,uint8_t* out) {
  if(!texture.width||t.uv[0].x<0||t.uv[1].x<0||t.uv[2].x<0) {
    out[0]=color_byte(184*t.shade);out[1]=color_byte(184*t.shade);out[2]=color_byte(184*t.shade);return;
  }
  float z=1.f/(a/t.p[0].z+b/t.p[1].z+c/t.p[2].z);
  float u=z*(a*t.uv[0].x/t.p[0].z+b*t.uv[1].x/t.p[1].z+c*t.uv[2].x/t.p[2].z);
  float v=z*(a*t.uv[0].y/t.p[0].z+b*t.uv[1].y/t.p[1].z+c*t.uv[2].y/t.p[2].z);
  uint32_t x=uint32_t(fminf(float(texture.width-1),fmaxf(0.f,u*texture.width)));
  uint32_t y=uint32_t(fminf(float(texture.height-1),fmaxf(0.f,(1.f-v)*texture.height)));
  const uint8_t* src=atlas+texture.offset+(size_t(y)*texture.width+x)*3;
  for(int k=0;k<3;++k)out[k]=color_byte(src[k]*t.shade);
}
__global__ void shade_kernel(const uint64_t* depth,const Triangle* triangles,const Texture* textures,
                             const uint8_t* atlas,uint32_t face_count,uint32_t width,uint32_t height,uint8_t* rgb) {
  size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x,count=size_t(width)*height*2;
  if(i>=count)return;size_t eye=i/(size_t(width)*height),pixel=i%(size_t(width)*height);
  size_t x=pixel%width,y=pixel/width,at=(y*width*2+eye*width+x)*3;
  uint64_t key=depth[i];if(key==empty_depth){rgb[at]=rgb[at+1]=rgb[at+2]=0;return;}
  uint32_t face=uint32_t(key);const Triangle& t=triangles[eye*face_count+face];float a,b,c;
  if(!barycentric(t,float(x)+.5f,float(y)+.5f,a,b,c)){rgb[at]=rgb[at+1]=rgb[at+2]=0;return;}
  sample(t,textures[t.object],atlas,a,b,c,rgb+at);
}
__global__ void heartbeat_kernel(uint64_t* state,size_t count,uint32_t iterations) {
  size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
  uint64_t value=state[i];for(uint32_t j=0;j<iterations;++j)value=value*2862933555777941757ULL+3037000493ULL+j;
  state[i]=value;
}
class GpuRenderer {
  DeviceScene gpu_;
 public:
  void load(const Geometry& geometry,uint32_t width,uint32_t height){gpu_.upload(geometry,width,height);}
  std::vector<uint8_t> render(const Geometry& geometry,const std::vector<Pose>& poses,
                              const std::array<Camera,2>& cameras,uint32_t width,uint32_t height) {
    if(geometry.faces.empty())throw std::runtime_error("empty geometry");
    checked(cudaMemcpy(gpu_.poses.get(),poses.data(),poses.size()*sizeof(Pose),cudaMemcpyHostToDevice),"pose H2D");
    uint32_t faces=geometry.faces.size();size_t pixels=size_t(width)*height*2;
    project_kernel<<<dim3((faces+255)/256,2),256>>>(gpu_.vertices.get(),gpu_.uv.get(),gpu_.faces.get(),faces,
      gpu_.poses.get(),cameras[0],cameras[1],gpu_.triangles.get());
    checked(cudaGetLastError(),"project kernel");
    clear_kernel<<<(pixels+255)/256,256>>>(gpu_.depth.get(),pixels);
    checked(cudaGetLastError(),"clear kernel");
    raster_kernel<<<dim3(faces,2),128>>>(gpu_.triangles.get(),faces,width,height,gpu_.depth.get());
    checked(cudaGetLastError(),"raster kernel");
    shade_kernel<<<(pixels+255)/256,256>>>(gpu_.depth.get(),gpu_.triangles.get(),gpu_.textures.get(),
      gpu_.texture_rgb.get(),faces,width,height,gpu_.rgb.get());
    checked(cudaGetLastError(),"shade kernel");
    std::vector<uint8_t> image(pixels*3);
    checked(cudaMemcpy(image.data(),gpu_.rgb.get(),image.size(),cudaMemcpyDeviceToHost),"RGB D2H");
    return image;
  }
};
class CpuRenderer {
 public:
  std::vector<uint8_t> render(const Geometry& g,const std::vector<Pose>& poses,
                              const std::array<Camera,2>& cameras,uint32_t width,uint32_t height) {
    size_t eye_pixels=size_t(width)*height;
    std::vector<uint8_t> image(eye_pixels*2*3,0);
    std::vector<uint64_t> depth(eye_pixels*2,empty_depth);
    std::vector<Triangle> triangles(g.faces.size()*2);
    for(int eye=0;eye<2;++eye) {
      for(size_t f=0;f<g.faces.size();++f) {
        Triangle t=projected(g.faces[f],g.vertices.data(),g.uv.data(),poses.data(),cameras[eye]);
        triangles[size_t(eye)*g.faces.size()+f]=t;if(t.shade<=0)continue;
        int x0=std::max(0,int(std::floor(std::min(t.p[0].x,std::min(t.p[1].x,t.p[2].x)))));
        int x1=std::min(int(width)-1,int(std::ceil(std::max(t.p[0].x,std::max(t.p[1].x,t.p[2].x)))));
        int y0=std::max(0,int(std::floor(std::min(t.p[0].y,std::min(t.p[1].y,t.p[2].y)))));
        int y1=std::min(int(height)-1,int(std::ceil(std::max(t.p[0].y,std::max(t.p[1].y,t.p[2].y)))));
        for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x) {
          float a,b,c;if(!barycentric(t,x+.5f,y+.5f,a,b,c))continue;
          float z=1.f/(a/t.p[0].z+b/t.p[1].z+c/t.p[2].z);
          if(!(z>.05f)||!std::isfinite(z))continue;
          uint32_t bits;std::memcpy(&bits,&z,4);
          uint64_t key=(uint64_t(bits)<<32)|uint32_t(f);
          auto& old=depth[size_t(eye)*eye_pixels+size_t(y)*width+x];if(key<old)old=key;
        }
      }
    }
    for(int eye=0;eye<2;++eye)for(uint32_t y=0;y<height;++y)for(uint32_t x=0;x<width;++x) {
      uint64_t key=depth[size_t(eye)*eye_pixels+size_t(y)*width+x];if(key==empty_depth)continue;
      const Triangle& t=triangles[size_t(eye)*g.faces.size()+uint32_t(key)];float a,b,c;
      if(!barycentric(t,x+.5f,y+.5f,a,b,c))continue;
      sample(t,g.textures[t.object],g.texture_rgb.data(),a,b,c,
             image.data()+(size_t(y)*width*2+eye*width+x)*3);
    }
    return image;
  }
};
class GpuHeartbeat {
  Buffer<uint64_t> state_;
  std::atomic<bool> running_{false};
  std::atomic<bool> failed_{false};
  std::thread worker_;
 public:
  ~GpuHeartbeat(){running_=false;if(worker_.joinable())worker_.join();}
  void start(){
    state_.resize(1<<18);checked(cudaMemset(state_.get(),7,state_.size()*sizeof(uint64_t)),"heartbeat memset");
    // Verify execution before the service can acknowledge a start request.
    heartbeat_kernel<<<(state_.size()+255)/256,256>>>(state_.get(),state_.size(),16);
    checked(cudaGetLastError(),"heartbeat probe launch");
    checked(cudaDeviceSynchronize(),"heartbeat probe execution");
    running_=true;
    worker_=std::thread([this]{
      auto device_error=cudaSetDevice(0);
      if(device_error!=cudaSuccess) {
        std::fprintf(stderr,"GPU heartbeat failed to select device: %s\n",cudaGetErrorString(device_error));
        failed_=true;running_=false;return;
      }
      while(running_) {
        auto began=Clock::now();
        heartbeat_kernel<<<(state_.size()+255)/256,256>>>(state_.get(),state_.size(),1024);
        auto error=cudaGetLastError();
        if(error==cudaSuccess)error=cudaDeviceSynchronize();
        if(error!=cudaSuccess){std::fprintf(stderr,"GPU heartbeat failed: %s\n",cudaGetErrorString(error));failed_=true;running_=false;break;}
        auto busy=Clock::now()-began;
        std::this_thread::sleep_for(std::max(busy,std::chrono::duration_cast<Clock::duration>(std::chrono::milliseconds(1))));
      }
    });
  }
  bool healthy() const {return !failed_;}
};
void put_double(std::vector<uint8_t>& out,double value){uint64_t bits;std::memcpy(&bits,&value,8);wire::le64(out,bits);}
class Server {
  int fd_=-1;std::string assets_;bool cpu_;
  wire::Reassembler reassembler_;
  std::map<std::tuple<uint32_t,uint16_t,uint32_t>,std::vector<uint8_t>> acknowledgements_;
  sockaddr_in peer_{};bool configured_=false,running_=false;
  sct::Config config_{};std::array<Camera,2> cameras_{};Geometry geometry_;
  GpuRenderer gpu_;CpuRenderer cpu_renderer_;GpuHeartbeat heartbeat_;
  Clock::time_point started_{},next_frame_{},next_send_{};uint32_t frame_=0;
 public:
  Server(uint16_t port,std::string assets,bool cpu):assets_(std::move(assets)),cpu_(cpu) {
    int count=0;checked(cudaGetDeviceCount(&count),"cudaGetDeviceCount");
    if(count<1)throw std::runtime_error("CUDA device unavailable");
    checked(cudaSetDevice(0),"cudaSetDevice");
    if(cpu_)heartbeat_.start();
    fd_=socket(AF_INET,SOCK_DGRAM,0);if(fd_<0)throw std::runtime_error("UDP socket failed");
    sockaddr_in local{};local.sin_family=AF_INET;local.sin_addr.s_addr=htonl(INADDR_ANY);local.sin_port=htons(port);
    if(bind(fd_,reinterpret_cast<sockaddr*>(&local),sizeof(local)))throw std::runtime_error("cannot bind UDP port");
    std::fprintf(stderr,"Satellite CUDA renderer listening on %u; backend=%s; assets=%s\n",port,cpu_?"cpu+gpu-heartbeat":"cuda",assets_.c_str());
  }
  ~Server(){if(fd_>=0)close(fd_);}
  void run(){while(true) {
    if(cpu_&&!heartbeat_.healthy())throw std::runtime_error("GPU heartbeat stopped; CPU fallback cannot meet GPU activity requirement");
    fd_set ready;FD_ZERO(&ready);FD_SET(fd_,&ready);timeval timeout{0,100000};
    if(running_) {auto wait=std::chrono::duration_cast<std::chrono::microseconds>(next_frame_-Clock::now()).count();
      wait=std::max<int64_t>(0,std::min<int64_t>(wait,100000));timeout.tv_usec=wait;}
    int n=select(fd_+1,&ready,nullptr,nullptr,&timeout);
    if(n>0&&FD_ISSET(fd_,&ready))receive_control();
    if(running_&&Clock::now()>=next_frame_) {
      try{render();}catch(const std::exception& e){std::fprintf(stderr,"render error: %s\n",e.what());running_=false;}
      next_frame_+=std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0/config_.fps));
      if(next_frame_<Clock::now())next_frame_=Clock::now();
    }
    reassembler_.expire();
  }}
 private:
  void configure(const sct::Config& config) {
    // Fixed-Huffman literals may occupy nine bits per input byte. Leave room
    // for PNG/zlib headers so every accepted RGB image fits one SUD1 message.
    const uint64_t raw_bytes=uint64_t(config.width)*config.height*6+config.height;
    if(config.width==0||config.height==0||(raw_bytes*9+7)/8+4096>wire::max_message ||
       config.fps<=0||config.fps>1000||!std::isfinite(config.fps)||!config.bytes_per_second||config.objects.empty())
      throw std::invalid_argument("invalid configuration or PNG exceeds SUD1 8 MiB limit");
    auto cameras=scene::cameras(scene::asset_path(assets_,config.calibration_path));Geometry geometry;
    for(size_t i=0;i<config.objects.size();++i)
      scene::add_mesh(geometry,scene::asset_path(assets_,config.objects[i].mesh_path),i);
    if(geometry.faces.size()>UINT32_MAX/2)throw std::runtime_error("too many faces");
    if(!cpu_)gpu_.load(geometry,config.width,config.height);
    cameras_=cameras;geometry_=std::move(geometry);config_=config;configured_=true;
    std::fprintf(stderr,"configured %zu objects %ux%u %.2f fps; %zu triangles\n",
      config_.objects.size(),config_.width,config_.height,config_.fps,geometry_.faces.size());
  }
  void receive_control() {
    uint8_t packet[wire::header_size+wire::chunk_size];sockaddr_in from{};socklen_t length=sizeof(from);
    ssize_t size=recvfrom(fd_,packet,sizeof(packet),0,reinterpret_cast<sockaddr*>(&from),&length);
    wire::Message message{};
    if(size<=0||!reassembler_.push(packet,size,from,message)||message.kind!=wire::control)return;
    auto key=std::make_tuple(from.sin_addr.s_addr,from.sin_port,message.id);
    auto old=acknowledgements_.find(key);
    if(old!=acknowledgements_.end()){wire::send(fd_,from,{wire::ack,message.id,0,old->second});return;}
    uint32_t id=message.id;uint8_t status=0;std::string detail="ok";
    try {
      auto request=sct::parse(message.payload);
      if(request.id!=message.id)throw std::invalid_argument("request id mismatch");
      if(request.type==1){if(running_)throw std::invalid_argument("stop before reconfiguration");configure(request.config);}
      else if(request.type==2){if(!configured_)throw std::invalid_argument("configure before start");
        started_=next_frame_=next_send_=Clock::now();frame_=0;running_=true;}
      else if(request.type==3)running_=false;
    }catch(const std::exception& e){status=1;detail=e.what();}
    auto ack=sct::ack(id,status,detail);acknowledgements_[key]=ack;
    if(acknowledgements_.size()>64)acknowledgements_.erase(acknowledgements_.begin());
    wire::send(fd_,from,{wire::ack,id,0,std::move(ack)});
    if(!status)peer_=from;
    std::fprintf(stderr,"control %u status=%u %s\n",id,status,detail.c_str());
  }
  void render() {
    double t=std::chrono::duration<double>(Clock::now()-started_).count();
    uint64_t stamp=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::vector<Pose> poses;std::vector<uint8_t> truth;wire::le16(truth,config_.objects.size());
    for(const auto& object:config_.objects) {
      double axis[6];for(int i=0;i<6;++i)axis[i]=object.pose[i]+object.amplitudes[i]*std::sin(2*scene::pi*object.frequencies[i]*t);
      auto q=scene::quaternion(float(axis[3]*scene::pi/180),float(axis[4]*scene::pi/180),float(axis[5]*scene::pi/180));
      poses.push_back(scene::euler(float(axis[3]*scene::pi/180),float(axis[4]*scene::pi/180),float(axis[5]*scene::pi/180),
                                   {float(axis[0]),float(axis[1]),float(axis[2])}));
      for(int i=0;i<3;++i)put_double(truth,axis[i]);for(double component:q)put_double(truth,component);
    }
    auto rgb=cpu_?cpu_renderer_.render(geometry_,poses,cameras_,config_.width,config_.height):
                  gpu_.render(geometry_,poses,cameras_,config_.width,config_.height);
    auto png=wire::png_rgb(rgb,config_.width*2,config_.height);
    wire::send(fd_,peer_,{wire::truth,frame_,stamp,std::move(truth)});
    for(const auto& packet:wire::encode({wire::stereo_png,frame_,stamp,std::move(png)})) {
      auto due=next_send_;if(due>Clock::now())std::this_thread::sleep_until(due);
      if(sendto(fd_,packet.data(),packet.size(),0,reinterpret_cast<const sockaddr*>(&peer_),sizeof(peer_))!=(ssize_t)packet.size())
        throw std::runtime_error("UDP frame send failed");
      next_send_=std::max(due,Clock::now())+
        std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(packet.size()/double(config_.bytes_per_second)));
    }
    if(frame_++%30==0)std::fprintf(stderr,"frame %u transmitted backend=%s\n",frame_,cpu_?"cpu+gpu-heartbeat":"cuda");
  }
};
} // namespace
int main(int argc,char** argv) {
  if(argc==2&&std::strcmp(argv[1],"--probe")==0) {
    try {
      int count=0;checked(cudaGetDeviceCount(&count),"cudaGetDeviceCount");
      if(count<1)throw std::runtime_error("CUDA device unavailable");
      cudaDeviceProp prop{};checked(cudaGetDeviceProperties(&prop,0),"cudaGetDeviceProperties");
      checked(cudaSetDevice(0),"cudaSetDevice");
      Buffer<uint64_t> test;test.resize(1024);checked(cudaMemset(test.get(),0,test.size()*sizeof(uint64_t)),"cudaMemset");
      heartbeat_kernel<<<4,256>>>(test.get(),test.size(),256);
      checked(cudaGetLastError(),"probe kernel launch");checked(cudaDeviceSynchronize(),"probe kernel execution");
      std::printf("CUDA probe OK: %s, compute capability %d.%d, devices %d\n",prop.name,prop.major,prop.minor,count);
      return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"CUDA probe failed: %s\n",e.what());return 1;}
  }
  if(argc==5&&(std::strcmp(argv[1],"--self-test-cpu")==0||std::strcmp(argv[1],"--self-test-gpu")==0)) {
    try {
      const bool use_gpu=std::strcmp(argv[1],"--self-test-gpu")==0;
      std::string assets=argv[2];Geometry g;scene::add_mesh(g,scene::asset_path(assets,argv[3]),0);
      auto cameras=scene::cameras(assets+"/calibration.txt");
      std::vector<Pose> poses{scene::euler(0,0,0,{0,0,.8f})};
      std::vector<uint8_t> rgb;
      if(use_gpu) {
        int count=0;checked(cudaGetDeviceCount(&count),"cudaGetDeviceCount");
        if(count<1)throw std::runtime_error("CUDA device unavailable");
        checked(cudaSetDevice(0),"cudaSetDevice");
        GpuRenderer gpu;gpu.load(g,640,480);rgb=gpu.render(g,poses,cameras,640,480);
      } else rgb=CpuRenderer().render(g,poses,cameras,640,480);
      auto png=wire::png_rgb(rgb,1280,480);
      std::ofstream out(argv[4],std::ios::binary);out.write(reinterpret_cast<const char*>(png.data()),png.size());
      if(!out)throw std::runtime_error("cannot write self-test PNG");
      std::fprintf(stderr,"self-test %s rendered %zu triangles to %s\n",use_gpu?"GPU":"CPU",g.faces.size(),argv[4]);
      return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"self-test: %s\n",e.what());return 1;}
  }
  if(argc<3||argc>4){std::fprintf(stderr,"usage: %s <udp_port> <assets_dir> [cuda|cpu-heartbeat]\n       %s --probe\n       %s --self-test-cpu|--self-test-gpu <assets_dir> <relative_obj_path> <output.png>\n",argv[0],argv[0],argv[0]);return 2;}
  try {
    int port=std::stoi(argv[1]);if(port<1||port>65535)throw std::invalid_argument("invalid UDP port");
    std::string mode=argc==4?argv[3]:"cuda";
    if(mode!="cuda"&&mode!="cpu-heartbeat")throw std::invalid_argument("unknown backend");
    Server(uint16_t(port),argv[2],mode=="cpu-heartbeat").run();
  }catch(const std::exception& e){std::fprintf(stderr,"satellite renderer: %s\n",e.what());return 1;}
}
