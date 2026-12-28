#include <hip/hip_runtime.h>
#include <chrono>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include "hip_decode_core.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace whisper_turbo::hip_decode;
std::vector<float> read(const fs::path& path, std::size_t count) {
  if (fs::file_size(path) != count * sizeof(float))
    throw std::runtime_error("unexpected tensor size: " + path.string());
  std::vector<float> data(count);
  if (!std::ifstream(path,std::ios::binary).read(reinterpret_cast<char*>(data.data()),count*sizeof(float)))
    throw std::runtime_error(path.string());
  return data;
}
}

int main(int argc,char** argv) try {
  if (argc != 3) {
    std::cerr << "usage: hip_decoder_fixture FIXTURE_DIR TOKENS\n";
    return 1;
  }
  const fs::path root(argv[1]);
  const std::string_view token_count(argv[2]);
  int tokens = 0;
  const auto end = token_count.data() + token_count.size();
  const auto [ptr, ec] = std::from_chars(token_count.data(), end, tokens);
  if (ec != std::errc{} || ptr != end || tokens < 1 || tokens > MAX_POS) {
    std::cerr << "token count must be an integer in [1, " << MAX_POS << "]\n";
    return 1;
  }
  const auto fixture = [](const fs::path& dir) {
    return [dir](const std::string& name, int rows, int cols) {
      return read(dir / (name + ".f32"), std::size_t(rows) * std::max(cols, 1));
    };
  };
  ResidentDecoder decoder(fixture(root));
  for (int i = 0; i < 4; ++i) {
    const auto dir = i ? root / ("layer_" + std::to_string(i)) : root;
    decoder.LoadLayer(i, fixture(dir));
    decoder.SetCross(i, read(dir / "cross_cache.f32", CROSS * 2 * W));
  }
  Device<float> prompt(tokens*W);
  prompt.load(read(root/"prompt_x.f32",tokens*W).data(),tokens*W);
  std::vector<float> output(VOCAB),samples;
  const auto gold=read(root/"ref_logits.f32",VOCAB);
  for(int r=0;r<8;++r) {
    for(int pos=0;pos<tokens;++pos) {
      const auto t=std::chrono::steady_clock::now();
      decoder.Step(prompt.ptr + pos*W, hipMemcpyDeviceToDevice, pos, output.data());
      if(r>0)samples.push_back(std::chrono::duration<float,std::milli>(std::chrono::steady_clock::now()-t).count());
    }
  }
  double error=0,total=0,dot=0,energy=0;
  for(int i=0;i<VOCAB;++i) {
    if(!std::isfinite(output[i]))return 2;
    const double d=output[i]-gold[i];error+=d*d;total+=double(gold[i])*gold[i];
    dot+=double(gold[i])*output[i];energy+=double(output[i])*output[i];
  }
  const auto rel=std::sqrt(error/total), cosine=dot/std::sqrt(total*energy);
  const bool top1=std::ranges::max_element(output)-output.begin()==std::ranges::max_element(gold)-gold.begin();
  std::sort(samples.begin(),samples.end());
  std::cout<<"four layers, tokens="<<tokens<<" L2="<<rel<<" cosine="<<cosine<<" top1="<<top1
           <<" P50="<<samples[samples.size()/2]<<" P95="<<samples[(95*samples.size()+99)/100-1]<<" ms\n";
  return rel>0.03||cosine<0.999||!top1?3:0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 4;}
