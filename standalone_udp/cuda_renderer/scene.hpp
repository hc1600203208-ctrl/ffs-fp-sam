#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

namespace scene {
constexpr float pi=3.14159265358979323846f;
struct V2 { float x,y; };
struct V3 { float x,y,z; };
HD inline V3 add(V3 a,V3 b) {return {a.x+b.x,a.y+b.y,a.z+b.z};}
HD inline V3 sub(V3 a,V3 b) {return {a.x-b.x,a.y-b.y,a.z-b.z};}
HD inline V3 mul(V3 a,float s) {return {a.x*s,a.y*s,a.z*s};}
HD inline float dot(V3 a,V3 b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
HD inline V3 cross(V3 a,V3 b) {return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
HD inline V3 rotate(const float* r,V3 p) {
  return {r[0]*p.x+r[1]*p.y+r[2]*p.z,r[3]*p.x+r[4]*p.y+r[5]*p.z,r[6]*p.x+r[7]*p.y+r[8]*p.z};
}
struct Pose { float r[9];V3 t; };
struct Camera {float fx,fy,cx,cy;float r[9];V3 t;};
struct Face {uint32_t v[3],uv[3],object;};
struct Texture {uint32_t offset,width,height;};
struct Triangle {V3 p[3];V2 uv[3];float shade;uint32_t object;};
struct Geometry {std::vector<V3> vertices;std::vector<V2> uv;std::vector<Face> faces;
  std::vector<uint8_t> texture_rgb;std::vector<Texture> textures;};

inline std::string directory(const std::string& name) {
  size_t at=name.find_last_of('/');return at==std::string::npos?"":name.substr(0,at+1);
}
inline std::string asset_path(const std::string& root,const std::string& name) {
  if(name.empty()||name[0]=='/'||name.find("\\")!=std::string::npos)throw std::invalid_argument("asset path must be relative");
  std::istringstream parts(name);std::string item;
  while(std::getline(parts,item,'/'))if(item=="..")throw std::invalid_argument("asset path cannot leave bundle");
  return root+"/"+name;
}
inline std::vector<double> numbers(const std::string& file) {
  std::ifstream in(file);if(!in) throw std::runtime_error("cannot open calibration: "+file);
  std::vector<double> out;std::string line;
  while(std::getline(in,line)) {if(line.empty()||line[0]=='#')continue;
    std::istringstream stream(line);double value;while(stream>>value)out.push_back(value);}
  if(out.size()<41) throw std::runtime_error("incomplete stereo calibration");return out;
}
inline std::array<Camera,2> cameras(const std::string& file) {
  auto n=numbers(file);std::array<Camera,2> c{};
  c[0].fx=n[0];c[0].fy=n[4];c[0].cx=n[2];c[0].cy=n[5];
  c[1].fx=n[15];c[1].fy=n[19];c[1].cx=n[17];c[1].cy=n[20];
  for(int i=0;i<3;++i)c[0].r[i*3+i]=1;
  for(int i=0;i<9;++i)c[1].r[i]=n[29+i];
  c[1].t={float(n[38]),float(n[39]),float(n[40])};return c;
}
inline uint32_t obj_index(const std::string& text,size_t count) {
  int n=std::stoi(text);int at=n>0?n-1:int(count)+n;
  if(at<0||at>=int(count))throw std::runtime_error("OBJ index out of range");return at;
}
inline Texture load_ppm(const std::string& path,std::vector<uint8_t>& rgb) {
  std::ifstream in(path,std::ios::binary);if(!in) throw std::runtime_error("cannot open RGB PPM: "+path+"; run prepare_assets.py");
  std::string tag;uint32_t w,h,maxval;in>>tag>>w>>h>>maxval;
  if(tag!="P6"||!w||!h||maxval!=255||uint64_t(w)*h>100000000)throw std::runtime_error("invalid P6 texture");
  in.get();Texture t{uint32_t(rgb.size()),w,h};
  size_t bytes=size_t(w)*h*3;rgb.resize(rgb.size()+bytes);
  in.read(reinterpret_cast<char*>(rgb.data()+t.offset),bytes);
  if(!in)throw std::runtime_error("truncated PPM texture");return t;
}
inline void add_mesh(Geometry& g,const std::string& path,uint32_t object) {
  std::ifstream in(path);if(!in)throw std::runtime_error("cannot open OBJ: "+path);
  const uint32_t vertex_base=g.vertices.size(),uv_base=g.uv.size();
  const size_t face_base=g.faces.size();
  uint32_t local_vertices=0,local_uv=0;std::string line,texture_name;
  while(std::getline(in,line)) {
    std::istringstream s(line);std::string key;s>>key;
    if(key=="v") {V3 v{};if(s>>v.x>>v.y>>v.z){g.vertices.push_back(v);++local_vertices;}}
    else if(key=="vt") {V2 v{};if(s>>v.x>>v.y){g.uv.push_back(v);++local_uv;}}
    else if(key=="mtllib") {
      std::string name;s>>name;std::ifstream mtl(directory(path)+name);std::string mline;
      while(std::getline(mtl,mline)) {std::istringstream ms(mline);std::string tag;ms>>tag;
        if(tag=="map_Kd")ms>>texture_name;}
    } else if(key=="f") {
      std::vector<uint32_t> vertices,uvs;std::string token;
      while(s>>token) {
        auto slash=token.find('/');vertices.push_back(vertex_base+obj_index(token.substr(0,slash),local_vertices));
        if(slash!=std::string::npos && slash+1<token.size() && token[slash+1]!='/') {
          auto end=token.find('/',slash+1);uvs.push_back(uv_base+obj_index(token.substr(slash+1,end-slash-1),local_uv));
        } else uvs.push_back(UINT32_MAX);
      }
      for(size_t i=1;i+1<vertices.size();++i)g.faces.push_back({{vertices[0],vertices[i],vertices[i+1]},
        {uvs[0],uvs[i],uvs[i+1]},object});
    }
  }
  if(local_vertices==0||g.faces.size()==face_base)throw std::runtime_error("OBJ contains no triangles: "+path);
  Texture t{};
  if(!texture_name.empty())t=load_ppm(directory(path)+texture_name+".ppm",g.texture_rgb);
  g.textures.push_back(t);
}
HD inline Pose euler(float roll,float pitch,float yaw,V3 position) {
  float cr=cosf(roll),sr=sinf(roll),cp=cosf(pitch),sp=sinf(pitch),cy=cosf(yaw),sy=sinf(yaw);
  Pose p{};p.r[0]=cy*cp;p.r[1]=cy*sp*sr-sy*cr;p.r[2]=cy*sp*cr+sy*sr;
  p.r[3]=sy*cp;p.r[4]=sy*sp*sr+cy*cr;p.r[5]=sy*sp*cr-cy*sr;
  p.r[6]=-sp;p.r[7]=cp*sr;p.r[8]=cp*cr;p.t=position;return p;
}
inline std::array<double,4> quaternion(float roll,float pitch,float yaw) {
  double cr=std::cos(roll*.5),sr=std::sin(roll*.5),cp=std::cos(pitch*.5),sp=std::sin(pitch*.5),cy=std::cos(yaw*.5),sy=std::sin(yaw*.5);
  return {sr*cp*cy-cr*sp*sy,cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy,cr*cp*cy+sr*sp*sy};
}
} // namespace scene
