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
#include <vector>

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

struct TokenInput {
  float hidden[W];
  int position;
};

__global__ void update_self(float* qkv,const float* bias,float* cache,const int* pos) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=2*W) return;
  if(i<W) qkv[i]+=bias[i];
  cache[*pos*2*W+i]=qkv[W+i]+bias[W+i];
}

inline constexpr int kCrossChunk = 256;
inline constexpr int kCrossSplits = (CROSS + kCrossChunk - 1) / kCrossChunk;
inline constexpr int kPartialStride = D + 2;

template<bool Max> __device__ float combine(float a,float b) {
  if constexpr(Max) return fmaxf(a,b);
  else return a+b;
}

template<bool Max> __device__ float reduce_attention(float value,float* tmp,float& result) {
  const int t=threadIdx.x;
  tmp[t]=value;
  __syncthreads();
  if(t<32) {
    // Preserve the original stride-128, -64 and -32 tree before the
    // final wave-local reductions, without barriers between those stages.
    const float a=combine<Max>(tmp[t],tmp[t+128]);
    const float b=combine<Max>(tmp[t+64],tmp[t+192]);
    const float c=combine<Max>(tmp[t+32],tmp[t+160]);
    const float d=combine<Max>(tmp[t+96],tmp[t+224]);
    value=combine<Max>(combine<Max>(a,b),combine<Max>(c,d));
    for(int step=16;step;step/=2)
      value=combine<Max>(value,__shfl_down(value,step,32));
    if(t==0) result=value;
  }
  __syncthreads();
  return result;
}

template<bool Split,bool HeadMajor=false>
__global__ void attention(const float* q,const float* cache,const int* pos,float* output) {
  constexpr int block=256, stride=HeadMajor ? D : 2*W;
  __shared__ float tmp[block], peak, mass;
  __shared__ float scores[Split ? kCrossChunk : MAX_POS];
  const int t=threadIdx.x, lane=t%32, wave=t/32, head=blockIdx.x*D;
  int keys, first=0;
  if constexpr(Split) {
    first=blockIdx.y*kCrossChunk;
    keys=min(CROSS-first,kCrossChunk);
  } else {
    keys=*pos+1;
  }
  const auto* kbase=cache+first*stride+(HeadMajor ? 2*CROSS*head : head);
  const auto* vbase=kbase+(HeadMajor ? CROSS*D : W);
  const float q0 = q[head+lane], q1 = q[head+lane+32];
  for(int k=wave;k<keys;k+=block/32) {
    const auto* key=kbase+k*stride;
    float dot=fmaf(q0,key[lane],q1*key[lane+32]);
    for(int step=16;step;step/=2) dot+=__shfl_down(dot,step,32);
    if(lane==0)scores[k]=dot*0.125f;
  }
  __syncthreads();
  float maximum=-INFINITY;
  for(int k=t;k<keys;k+=block)maximum=fmaxf(maximum,scores[k]);
  maximum=reduce_attention<true>(maximum,tmp,peak);
  float sum=0;
  for(int k=t;k<keys;k+=block) {const float value=expf(scores[k]-maximum);scores[k]=value;sum+=value;}
  sum=reduce_attention<false>(sum,tmp,mass);
  if(t<D) {
    float out=0;
    for(int k=0;k<keys;++k)out=fmaf(scores[k],vbase[k*stride+t],out);
    if constexpr (Split) {
      const auto offset = (blockIdx.x * kCrossSplits + blockIdx.y) * kPartialStride;
      output[offset+t] = out;
      if (t == 0) {
        output[offset+D] = maximum;
        output[offset+D+1] = sum;
      }
    } else {
      output[head+t]=out/sum;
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

enum class Epilogue { Plain, Bias, Residual, Gelu };

__device__ __forceinline__ float dot_q8x4(std::uint32_t pack,float4 value) {
  float dot=fmaf(float(static_cast<std::int8_t>(pack)),value.x,0.0f);
  dot=fmaf(float(static_cast<std::int8_t>(pack>>8)),value.y,dot);
  dot=fmaf(float(static_cast<std::int8_t>(pack>>16)),value.z,dot);
  return fmaf(float(static_cast<std::int8_t>(pack>>24)),value.w,dot);
}

template<Epilogue epilogue>
__global__ void project_w8a32(const std::uint32_t* w,const float* ws,const float4* x,float* y,
                              int rows,int cols,const float* bias) {
  const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  if(row>=rows)return;
  const int lane=threadIdx.x%32, packed_cols=cols/4, blocks=cols/32;
  const auto* codes=w+static_cast<std::size_t>(row)*packed_cols;
  float sum=0;
  for(int i=lane;i<packed_cols;i+=32) {
    sum=fmaf(dot_q8x4(codes[i],x[i]),ws[row*blocks+i/8],sum);
  }
  for(int step=16;step;step/=2)sum+=__shfl_down(sum,step,32);
  if(lane)return;
  if constexpr(epilogue==Epilogue::Residual) {
    y[row]+=bias[row]+sum;
  } else if constexpr(epilogue==Epilogue::Gelu) {
    const float v=sum+bias[row];
    y[row]=0.5f*v*(1.0f+erff(v*0.7071067811865476f));
  } else if constexpr(epilogue==Epilogue::Bias) {
    y[row]=sum+(bias[row]+0.0f);
  } else {
    y[row]=sum;
  }
}

constexpr int kDownRowsPerBlock=2, kDownWavesPerRow=4;
constexpr int kDownWaves=kDownRowsPerBlock*kDownWavesPerRow;

// Four waves read contiguous parts of each row. Merge within the workgroup
// and apply the residual once; no global partial-sum buffer or second launch.
__global__ void project_down_split4(const std::uint32_t* weights,const float* scales,
                                    const float4* x,float* y,const float* bias) {
  constexpr int packs_per_split=F/(4*kDownWavesPerRow);
  static_assert(W%kDownRowsPerBlock==0 && packs_per_split%32==0);
  const int wave=threadIdx.x/32, lane=threadIdx.x%32, split=wave%kDownWavesPerRow;
  const int row=blockIdx.x*kDownRowsPerBlock+wave/kDownWavesPerRow;
  const auto* codes=weights+row*(F/4);
  const auto* ws=scales+row*(F/32);
  float sum=0.0f;
  for(int i=split*packs_per_split+lane;i<(split+1)*packs_per_split;i+=32)
    sum=fmaf(dot_q8x4(codes[i],x[i]),ws[i/8],sum);
  for(int step=16;step;step/=2)sum+=__shfl_down(sum,step,32);

  __shared__ float partial[kDownWaves];
  if(!lane) partial[wave]=sum;
  __syncthreads();
  if(lane || split) return;
  float total=partial[wave];
  for(int i=1;i<kDownWavesPerRow;++i)total+=partial[wave+i];
  y[row]+=bias[row]+total;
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
  template<Epilogue epilogue=Epilogue::Plain>
  void run(hipStream_t s, const float* x, float* y, const float* bias=nullptr) const {
    project_w8a32<epilogue><<<(rows+7)/8,256,0,s>>>(
        reinterpret_cast<const std::uint32_t*>(w.ptr),scale.ptr,reinterpret_cast<const float4*>(x),y,rows,cols,bias);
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

class ResidentDecoder {
 public:
  Stream queue;
  std::vector<std::unique_ptr<Layer>> layers;
  Norm final_norm;
  Matrix vocab;
  Device<TokenInput> token{1};
  Device<float> norm{W},qkv{3*W},attn{W},hidden{F},logits,
                cross_partial{HEADS * kCrossSplits * kPartialStride};
  template<class Source>
  explicit ResidentDecoder(Source from, int layer_count, int vocab_size)
      : queue((RequireDevice(), Stream{})), layers(layer_count), final_norm(from, "final_norm"),
        vocab(from("token_w", vocab_size, W), vocab_size, W), logits(vocab_size) {}
  template<class Source>
  void LoadLayer(int layer, Source from) { layers.at(layer) = std::make_unique<Layer>(from); }
  void SetCross(int layer, std::span<const float> cache) {
    layers.at(layer)->cross.load(cache.data(), cache.size());
  }
  ~ResidentDecoder() { if (graph_) (void)hipGraphExecDestroy(graph_); }

  void CaptureGraph() {
    // Layer buffers are stable, and both the embedding and position arrive in
    // device memory before replay. The same graph serves every token/window.
    check(hipStreamBeginCapture(queue.stream, hipStreamCaptureModeThreadLocal));
    // Split the bandwidth-limited large-v2 projection. Keep Turbo's smaller
    // four-layer working set on the original path.
    if (layers.size()==32) LaunchKernels<true,true>();
    else LaunchKernels<true>();
    hipGraph_t graph{};
    const auto end = hipStreamEndCapture(queue.stream, &graph);
    const auto status = end == hipSuccess ? hipGraphInstantiate(&graph_, graph, nullptr, nullptr, 0) : end;
    if (graph) (void)hipGraphDestroy(graph);
    check(status);
  }

  void Step(const TokenInput& input, float* output) {
    const auto s=queue.stream;
    check(hipMemcpyAsync(token.ptr,&input,sizeof(input),hipMemcpyHostToDevice,s));
    if (graph_) check(hipGraphLaunch(graph_,s));
    else LaunchKernels<false>();
    check(hipGetLastError());
    check(hipMemcpyAsync(output,logits.ptr,vocab.rows*sizeof(float),hipMemcpyDeviceToHost,s));
    check(hipStreamSynchronize(s));
  }

 private:
  template<bool HeadMajor,bool SplitDown=false>
  void LaunchKernels() {
    const auto s=queue.stream;
    auto* x=token.ptr->hidden;
    const auto* pos=&token.ptr->position;
    for(const auto& layer:layers) {
      const auto& l=*layer;
      l.self_norm.run(s,x,norm.ptr);
      l.qkv.run(s,norm.ptr,qkv.ptr);
      update_self<<<10,256,0,s>>>(qkv.ptr,l.qkv_bias.ptr,l.self.ptr,pos);
      attention<false><<<HEADS,256,0,s>>>(qkv.ptr,l.self.ptr,pos,attn.ptr);
      l.self_out.run<Epilogue::Residual>(s,attn.ptr,x,l.self_bias.ptr);
      l.cross_norm.run(s,x,norm.ptr);
      l.cross_q.run<Epilogue::Bias>(s,norm.ptr,qkv.ptr,l.query_bias.ptr);
      attention<true,HeadMajor><<<dim3(HEADS,kCrossSplits),256,0,s>>>(
          qkv.ptr,l.cross.ptr,nullptr,cross_partial.ptr);
      merge_cross<<<HEADS,D,0,s>>>(cross_partial.ptr,attn.ptr);
      l.cross_out.run<Epilogue::Residual>(s,attn.ptr,x,l.cross_bias.ptr);
      l.ffn_norm.run(s,x,norm.ptr);
      l.up.run<Epilogue::Gelu>(s,norm.ptr,hidden.ptr,l.up_bias.ptr);
      if constexpr(SplitDown) {
        project_down_split4<<<W/kDownRowsPerBlock,kDownWaves*32,0,s>>>(
            reinterpret_cast<const std::uint32_t*>(l.down.w.ptr),l.down.scale.ptr,
            reinterpret_cast<const float4*>(hidden.ptr),x,l.down_bias.ptr);
      } else {
        l.down.run<Epilogue::Residual>(s,hidden.ptr,x,l.down_bias.ptr);
      }
    }
    final_norm.run(s,x,norm.ptr);
    vocab.run(s,norm.ptr,logits.ptr);
  }

  hipGraphExec_t graph_{};
};
}  // namespace whisper_turbo::hip_decode
