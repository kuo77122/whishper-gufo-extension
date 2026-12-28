#pragma once

#include <hip/hip_runtime.h>

#include "q8_weights.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace whisper_turbo::hip_decode {
void check(hipError_t err) {
  if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}


inline void RequireDevice() {
  int device;
  check(hipGetDevice(&device));
  hipDeviceProp_t props{};
  check(hipGetDeviceProperties(&props, device));
  if (std::strncmp(props.gcnArchName, "gfx1151", 7) != 0 || props.warpSize != 32)
    throw std::runtime_error("Whisper HIP decoder requires gfx1151 wave32");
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
constexpr int W=1280, F=5120, HEADS=20, D=64, CROSS=1500, VOCAB=51866, MAX_POS=448;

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

inline constexpr int kCrossChunk = 256;
inline constexpr int kCrossSplits = (CROSS + kCrossChunk - 1) / kCrossChunk;
inline constexpr int kPartialStride = D + 2;

template<bool Split> __global__ void attention(const float* q,const float* cache,int keys,float* output) {
  constexpr int block=256;
  __shared__ float tmp[block];
  __shared__ float scores[Split ? kCrossChunk : MAX_POS];
  const int t=threadIdx.x, lane=t%32, wave=t/32, head=blockIdx.x*D;
  if constexpr (Split) {
    const int first = blockIdx.y * kCrossChunk;
    cache += first * 2 * W;
    keys = min(keys - first, kCrossChunk);
  }
  const float q0 = q[head+lane], q1 = q[head+lane+32];
  for(int k=wave;k<keys;k+=block/32) {
    const auto* key=cache+k*2*W+head;
    float dot=fmaf(q0,key[lane],q1*key[lane+32]);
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
    if constexpr (Split) {
      const auto offset = (blockIdx.x * kCrossSplits + blockIdx.y) * kPartialStride;
      output[offset+t] = out;
      if (t == 0) {
        output[offset+D] = maximum;
        output[offset+D+1] = tmp[0];
      }
    } else {
      output[head+t]=out/tmp[0];
    }
  }
}

__global__ void merge_cross(const float* partial, float* output) {
  const int head = blockIdx.x, channel = threadIdx.x;
  partial += head * kCrossSplits * kPartialStride;
  float maximum = -INFINITY;
  for (int i = 0; i < kCrossSplits; ++i)
    maximum = fmaxf(maximum, partial[i*kPartialStride+D]);
  float numerator = 0, mass = 0;
  for (int i = 0; i < kCrossSplits; ++i) {
    const auto* shard = partial + i*kPartialStride;
    const float correction = expf(shard[D]-maximum);
    numerator = fmaf(shard[channel], correction, numerator);
    mass = fmaf(shard[D+1], correction, mass);
  }
  output[head*D+channel] = numerator/mass;
}

struct Norm {
  Device<float> scale{W},bias{W};
  template<class Source>
  Norm(Source& from, const std::string& name) {
    scale.load(from(name+"_w", W, 0).data(), W);
    bias.load(from(name+"_b", W, 0).data(), W);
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
  Matrix(std::span<const float> weights, int r, int c)
      : rows(r), cols(c), w(std::size_t(r)*c), scale(std::size_t(r)*c/32) {
    whisper_bench::UploadQ8(*this, r, c, weights);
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
  template<class Source>
  explicit Layer(Source& from)
      : self_norm(from, "self_norm"), cross_norm(from, "cross_norm"), ffn_norm(from, "ffn_norm"),
        qkv(from("self_qkv_w", 3*W, W), 3*W, W), self_out(from("self_out_w", W, W), W, W),
        cross_q(from("cross_q_w", W, W), W, W), cross_out(from("cross_out_w", W, W), W, W),
        up(from("up_w", F, W), F, W), down(from("down_w", W, F), W, F) {
    qkv_bias.load(from("self_qkv_b", 3*W, 0).data(), 3*W);
    self_bias.load(from("self_out_b", W, 0).data(), W);
    query_bias.load(from("cross_q_b", W, 0).data(), W);
    cross_bias.load(from("cross_out_b", W, 0).data(), W);
    up_bias.load(from("up_b", F, 0).data(), F);
    down_bias.load(from("down_b", W, 0).data(), W);
  }
};

struct ResidentDecoder {
  Stream queue;
  std::array<std::unique_ptr<Layer>, 4> layers;
  Norm final_norm;
  Matrix vocab;
  Device<float> x{W},tmp{W},norm{W},qkv{3*W},attn{W},hidden{F},logits{VOCAB},
                cross_partial{HEADS * kCrossSplits * kPartialStride};
  template<class Source>
  explicit ResidentDecoder(Source from)
      : queue((RequireDevice(), Stream{})), final_norm(from, "final_norm"),
        vocab(from("token_w", VOCAB, W), VOCAB, W) {}
  template<class Source>
  void LoadLayer(int layer, Source from) { layers.at(layer) = std::make_unique<Layer>(from); }
  void SetCross(int layer, std::span<const float> cache) {
    layers.at(layer)->cross.load(cache.data(), cache.size());
  }
  void Step(const float* input, hipMemcpyKind input_kind, int pos, float* output) {
    const auto s=queue.stream;
    check(hipMemcpyAsync(x.ptr,input,W*sizeof(float),input_kind,s));
    for(const auto& layer:layers) {
      const auto& l=*layer;
      l.self_norm.run(s,x.ptr,norm.ptr);
      l.qkv.run(s,norm.ptr,qkv.ptr);
      update_self<<<10,256,0,s>>>(qkv.ptr,l.qkv_bias.ptr,l.self.ptr,pos);
      attention<false><<<HEADS,256,0,s>>>(qkv.ptr,l.self.ptr,pos+1,attn.ptr);
      l.self_out.run(s,attn.ptr,tmp.ptr);
      add_bias<<<5,256,0,s>>>(x.ptr,tmp.ptr,l.self_bias.ptr);
      l.cross_norm.run(s,x.ptr,norm.ptr);
      l.cross_q.run(s,norm.ptr,qkv.ptr);
      add_bias<<<5,256,0,s>>>(qkv.ptr,nullptr,l.query_bias.ptr);
      attention<true><<<dim3(HEADS,kCrossSplits),256,0,s>>>(qkv.ptr,l.cross.ptr,CROSS,cross_partial.ptr);
      merge_cross<<<HEADS,D,0,s>>>(cross_partial.ptr,attn.ptr);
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
    check(hipMemcpyAsync(output,logits.ptr,VOCAB*sizeof(float),hipMemcpyDeviceToHost,s));
    check(hipStreamSynchronize(s));
  }
};
}  // namespace whisper_turbo::hip_decode
