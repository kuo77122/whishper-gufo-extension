#include <hip/hip_runtime.h>
#include <chrono>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include "q8_weights.hpp"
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
void check(hipError_t err) {
  if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}

template<class T> struct Device {
  T* ptr = nullptr;
  explicit Device(std::size_t n) { check(hipMalloc(&ptr, n*sizeof(T))); }
  ~Device() { (void)hipFree(ptr); }
  void load(const T* src, std::size_t n) { check(hipMemcpy(ptr,src,n*sizeof(T),hipMemcpyHostToDevice)); }
};
struct Stream {
  hipStream_t stream{};
  Stream() { check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking)); }
  ~Stream() { (void)hipStreamDestroy(stream); }
};
namespace fs = std::filesystem;
constexpr int W=1280, F=5120, HEADS=20, D=64, CROSS=1500, VOCAB=51866, MAX_POS=448;
std::vector<float> read(const fs::path& path, std::size_t count) {
  if (fs::file_size(path) != count * sizeof(float))
    throw std::runtime_error("unexpected tensor size: " + path.string());
  std::vector<float> data(count);
  if (!std::ifstream(path,std::ios::binary).read(reinterpret_cast<char*>(data.data()),count*sizeof(float)))
    throw std::runtime_error(path.string());
  return data;
}

__global__ void layer_norm(const float* x,const float* scale,const float* bias,float* y) {
  const int lane=threadIdx.x;
  float mean=0;
  for(int i=lane;i<W;i+=32)mean+=x[i];
  for(int step=16;step;step/=2) mean+=__shfl_xor(mean,step,32);
  mean/=W;
  float var=0;
  for(int i=lane;i<W;i+=32) {const float d=x[i]-mean;var=fmaf(d,d,var);}
  for(int step=16;step;step/=2) var+=__shfl_xor(var,step,32);
  const float inv=rsqrtf(var/W+1e-5f);
  for(int i=lane;i<W;i+=32)y[i]=(x[i]-mean)*inv*scale[i]+bias[i];
}

__global__ void update_self(float* qkv,const float* bias,float* cache,int pos) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=2*W) return;
  if(i<W) qkv[i]+=bias[i];
  cache[pos*2*W+i]=qkv[W+i]+bias[W+i];
}

__global__ void bias_gelu(float* x,const float* bias) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<F) {const float v=x[i]+bias[i]; x[i]=0.5f*v*(1.0f+erff(v*0.7071067811865476f));}
}

__global__ void add_bias(float* x,const float* a,const float* bias) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<W)x[i]+=bias[i]+(a?a[i]:0.0f);
}

__global__ void attention(const float* q,const float* cache,int keys,float* output) {
  constexpr int block=256;
  __shared__ float tmp[block];
  __shared__ float scores[CROSS];
  const int t=threadIdx.x, lane=t%32, wave=t/32, head=blockIdx.x*D;
  for(int k=wave;k<keys;k+=block/32) {
    const auto* key=cache+k*2*W+head;
    float dot=fmaf(q[head+lane],key[lane],q[head+lane+32]*key[lane+32]);
    for(int step=16;step;step/=2) dot+=__shfl_down(dot,step,32);
    if(lane==0)scores[k]=dot*0.125f;
  }
  __syncthreads();
  float maximum=-INFINITY;
  for(int k=t;k<keys;k+=block)maximum=fmaxf(maximum,scores[k]);
  tmp[t]=maximum;
  __syncthreads();
  for(int step=block/2;step;step/=2) {
    if(t<step)tmp[t]=fmaxf(tmp[t],tmp[t+step]);
    __syncthreads();
  }
  maximum=tmp[0];
  __syncthreads();
  float sum=0;
  for(int k=t;k<keys;k+=block) {const float value=expf(scores[k]-maximum);scores[k]=value;sum+=value;}
  tmp[t]=sum;
  __syncthreads();
  for(int step=block/2;step;step/=2) {
    if(t<step)tmp[t]+=tmp[t+step];
    __syncthreads();
  }
  if(t<D) {
    float out=0;
    for(int k=0;k<keys;++k)out=fmaf(scores[k],cache[k*2*W+W+head+t],out);
    output[head+t]=out/tmp[0];
  }
}

struct Norm {
  Device<float> scale{W},bias{W};
  Norm(const fs::path& root, const std::string& name) {
    scale.load(read(root/(name+"_w.f32"),W).data(),W);
    bias.load(read(root/(name+"_b.f32"),W).data(),W);
  }
  void run(hipStream_t s,const float* x,float* y) const {
    layer_norm<<<1,32,0,s>>>(x,scale.ptr,bias.ptr,y);
  }
};

__global__ void project_w8a32(const std::int8_t* w,const float* ws,const float* x,float* y,int rows,int cols) {
  const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  if(row>=rows)return;
  const int lane=threadIdx.x%32, blocks=cols/32;
  const auto* codes=w+static_cast<std::size_t>(row)*cols;
  float sum=0;
  for(int i=4*lane;i<cols;i+=128) {
    float dot=0;
    for(int j=0;j<4;++j)dot=fmaf(float(codes[i+j]),x[i+j],dot);
    sum=fmaf(dot,ws[row*blocks+i/32],sum);
  }
  for(int step=16;step;step/=2)sum+=__shfl_down(sum,step,32);
  if(!lane)y[row]=sum;
}

struct Matrix {
  const int rows,cols;
  Device<std::int8_t> w;
  Device<float> scale;
  Matrix(const fs::path& path,int r,int c): rows(r),cols(c),w(std::size_t(r)*c),scale(std::size_t(r)*c/32) {
    whisper_bench::UploadQ8(*this,r,c,read(path,std::size_t(r)*c));
  }
  int Upload(int,int,std::span<const std::int8_t> codes,std::span<const float> scales) {
    w.load(codes.data(),codes.size());scale.load(scales.data(),scales.size()); return 0;
  }
  void run(hipStream_t s, const float* x, float* y) const {
    project_w8a32<<<(rows+7)/8,256,0,s>>>(w.ptr,scale.ptr,x,y,rows,cols);
  }
};

struct Layer {
  Norm self_norm,cross_norm,ffn_norm;
  Matrix qkv,self_out,cross_q,cross_out,up,down;
  Device<float> qkv_bias{3*W},self_bias{W},query_bias{W},cross_bias{W},up_bias{F},down_bias{W};
  Device<float> self{MAX_POS*2*W},cross{CROSS*2*W};
  explicit Layer(const fs::path& r)
    :self_norm(r,"self_norm"),cross_norm(r,"cross_norm"),ffn_norm(r,"ffn_norm"),
     qkv(r/"self_qkv_w.f32",3*W,W),self_out(r/"self_out_w.f32",W,W),
     cross_q(r/"cross_q_w.f32",W,W),cross_out(r/"cross_out_w.f32",W,W),
     up(r/"up_w.f32",F,W),down(r/"down_w.f32",W,F) {
    qkv_bias.load(read(r/"self_qkv_b.f32",3*W).data(),3*W);
    self_bias.load(read(r/"self_out_b.f32",W).data(),W);
    query_bias.load(read(r/"cross_q_b.f32",W).data(),W);
    cross_bias.load(read(r/"cross_out_b.f32",W).data(),W);
    up_bias.load(read(r/"up_b.f32",F).data(),F);
    down_bias.load(read(r/"down_b.f32",W).data(),W);
    cross.load(read(r/"cross_cache.f32",CROSS*2*W).data(),CROSS*2*W);
  }
};

struct Decoder {
  Stream queue;
  std::vector<std::unique_ptr<Layer>> layers;
  Norm final_norm;
  Matrix vocab;
  Device<float> prompt,x{W},tmp{W},norm{W},qkv{3*W},attn{W},hidden{F},logits{VOCAB};
  explicit Decoder(const fs::path& r,int tokens)
    :final_norm(r,"final_norm"),vocab(r/"token_w.f32",VOCAB,W),prompt(tokens*W) {
    prompt.load(read(r/"prompt_x.f32",tokens*W).data(),tokens*W);
    for(int i=0;i<4;++i) layers.push_back(std::make_unique<Layer>(i?r/("layer_"+std::to_string(i)):r));
  }
  void step(int pos) {
    const auto s=queue.stream;
    check(hipMemcpyAsync(x.ptr,prompt.ptr+pos*W,W*sizeof(float),hipMemcpyDeviceToDevice,s));
    for(const auto& layer:layers) {
      const auto& l=*layer;
      l.self_norm.run(s,x.ptr,norm.ptr);
      l.qkv.run(s,norm.ptr,qkv.ptr);
      update_self<<<10,256,0,s>>>(qkv.ptr,l.qkv_bias.ptr,l.self.ptr,pos);
      attention<<<HEADS,256,0,s>>>(qkv.ptr,l.self.ptr,pos+1,attn.ptr);
      l.self_out.run(s,attn.ptr,tmp.ptr);
      add_bias<<<5,256,0,s>>>(x.ptr,tmp.ptr,l.self_bias.ptr);
      l.cross_norm.run(s,x.ptr,norm.ptr);
      l.cross_q.run(s,norm.ptr,qkv.ptr);
      add_bias<<<5,256,0,s>>>(qkv.ptr,nullptr,l.query_bias.ptr);
      attention<<<HEADS,256,0,s>>>(qkv.ptr,l.cross.ptr,CROSS,attn.ptr);
      l.cross_out.run(s,attn.ptr,tmp.ptr);
      add_bias<<<5,256,0,s>>>(x.ptr,tmp.ptr,l.cross_bias.ptr);
      l.ffn_norm.run(s,x.ptr,norm.ptr);
      l.up.run(s,norm.ptr,hidden.ptr);
      bias_gelu<<<20,256,0,s>>>(hidden.ptr,l.up_bias.ptr);
      l.down.run(s,hidden.ptr,tmp.ptr);
      add_bias<<<5,256,0,s>>>(x.ptr,tmp.ptr,l.down_bias.ptr);
    }
    final_norm.run(s,x.ptr,norm.ptr);
    vocab.run(s,norm.ptr,logits.ptr);
    check(hipGetLastError());
  }
};
}

int main(int argc,char** argv) try {
  if (argc != 3) {
    std::cerr << "usage: hip_decoder_fixture FIXTURE_DIR TOKENS\n";
    return 1;
  }
  hipDeviceProp_t props{};
  check(hipGetDeviceProperties(&props, 0));
  if (std::strncmp(props.gcnArchName, "gfx1151", 7) != 0 || props.warpSize != 32)
    throw std::runtime_error("decoder fixture requires gfx1151 wave32");
  const fs::path root(argv[1]);
  const std::string_view token_count(argv[2]);
  int tokens = 0;
  const auto end = token_count.data() + token_count.size();
  const auto [ptr, ec] = std::from_chars(token_count.data(), end, tokens);
  if (ec != std::errc{} || ptr != end || tokens < 1 || tokens > MAX_POS) {
    std::cerr << "token count must be an integer in [1, " << MAX_POS << "]\n";
    return 1;
  }
  Decoder decoder(root,tokens);
  std::vector<float> output(VOCAB),samples;
  const auto gold=read(root/"ref_logits.f32",VOCAB);
  for(int r=0;r<8;++r) {
    for(int pos=0;pos<tokens;++pos) {
      const auto t=std::chrono::steady_clock::now();
      decoder.step(pos);
      check(hipMemcpyAsync(output.data(),decoder.logits.ptr,VOCAB*sizeof(float),hipMemcpyDeviceToHost,decoder.queue.stream));
      check(hipStreamSynchronize(decoder.queue.stream));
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
