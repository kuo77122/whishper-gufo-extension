#include "cpu_projection.hpp"
#include "q8_weights.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>

void hip_project(int cols, int rows, const std::int8_t* codes, const float* scales,
                 const float* activation, float* output, bool dot4,
                 std::span<float> device_ms, std::span<float> wall_ms);

namespace {
struct Weights {
  std::vector<std::int8_t> codes;
  std::vector<float> scales;
  int Upload(int,int,std::span<const std::int8_t> c,std::span<const float> s) {
    codes.assign(c.begin(),c.end()); scales.assign(s.begin(),s.end()); return 0;
  }
};
void stats(std::string_view label, std::vector<float> ms) {
  std::ranges::sort(ms);
  std::cout<<label<<" p50="<<(ms[ms.size()/2-1]+ms[ms.size()/2])*0.5
       <<" p95="<<ms[(95*ms.size()+99)/100-1]<<" ms\n";
}
}

int main(int argc,char** argv) try {
  if(argc!=2) return 1;
  const std::filesystem::path root(argv[1]);
  auto read=[&](const char* file, std::size_t n) {
    std::vector<float> v(n);
    if(!std::ifstream(root/file,std::ios::binary).read(reinterpret_cast<char*>(v.data()),n*sizeof(float)))
      throw std::runtime_error(file);
    return v;
  };
  constexpr int width=1280;
  for (const auto& [name,rows] : {std::pair{"up_w.f32",5120},std::pair{"token_w.f32",51866}}) {
    std::cout<<name<<" rows="<<rows<<" cols="<<width<<'\n';
    const auto hidden=read(rows==51866?"ref_y.f32":"x.f32",width);
    const auto gain=read(rows==51866?"final_norm_w.f32":"ffn_norm_w.f32",width);
    const auto bias=read(rows==51866?"final_norm_b.f32":"ffn_norm_b.f32",width);
    std::vector<float> x(width),expected(rows),got(rows),ms(60),wall(60);
    gufo::npu::host::LayerNormRows(hidden.data(),x.data(),1,width,gain.data(),bias.data(),1e-5f);
    Weights packed;
    whisper_bench::UploadQ8(packed,rows,width,read(name,std::size_t(rows)*width));
    whisper_turbo::CpuProjection cpu;
    const auto id=cpu.Upload(rows,width,packed.codes,packed.scales);
    for(int i=0;i<8;++i)cpu.Run(id,x.data(),1,expected.data());
    for(auto& v:ms) {
      const auto t=std::chrono::steady_clock::now();
      cpu.Run(id,x.data(),1,expected.data());
      v=std::chrono::duration<float,std::milli>(std::chrono::steady_clock::now()-t).count();
    }
    stats("CPU VNNI",ms);
    for(bool dot4 : {false,true}) {
      hip_project(width, rows, packed.codes.data(), packed.scales.data(), x.data(),
                  got.data(), dot4, ms, wall);
      float max_abs=0; double err=0, denom=0;
      for(int i=0;i<rows;++i) {
        if(!std::isfinite(got[i]))return 2;
        const auto delta=got[i]-expected[i]; max_abs=std::max(max_abs,std::abs(delta));
        err+=double(delta)*delta; denom+=double(expected[i])*expected[i];
      }
      const double rel=std::sqrt(err/denom);
      const bool top1=std::ranges::max_element(got)-got.begin()==std::ranges::max_element(expected)-expected.begin();
      std::cout<<"relative L2="<<rel<<" max abs="<<max_abs<<" top1 equal="<<top1<<'\n';
      if(rel>2e-5||!top1)return 3;
      stats(dot4 ? "HIP dot4 device" : "HIP VALU device", ms);
      stats(dot4 ? "HIP dot4 synchronized wall" : "HIP VALU synchronized wall", wall);
    }
  }
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 4;}
