#pragma once

#include "hip_bf16_gemm.hpp"
#include "hip_decode_core.hpp"
#include "whisper_weights.hpp"

#include <algorithm>
#include <type_traits>
#include <vector>

namespace whisper_turbo::hip_decode {
using Fragment = __attribute__((ext_vector_type(16))) short;
using Acc = __attribute__((ext_vector_type(8))) float;
constexpr int Q=64,K=32, THREADS=256;
__device__ Fragment load(const std::uint16_t* p) {
  union { Fragment f; uint4 u[2]; } v;
  v.u[0]=*reinterpret_cast<const uint4*>(p);
  v.u[1]=*reinterpret_cast<const uint4*>(p+8);
  return v.f;
}
__device__ std::uint16_t bf16(float x) {
  auto u=__float_as_uint(x);
  return (u+0x7fff+((u>>16)&1))>>16;
}
template<int W> __global__ void flash64(const std::uint16_t* q,const std::uint16_t* k,const std::uint16_t* v,float* out,int rows) {
  __shared__ float score[Q][K], hi[Q], normal[Q], correction[Q];
  __shared__ alignas(16) std::uint16_t prob[Q][K], vt[D][K];
  const int tid=threadIdx.x, lane=tid%32, group=tid/32;
  const int head=blockIdx.y, query_block=blockIdx.x*Q;
  q+=head*rows*D; k+=head*rows*D; v+=head*rows*D;
  if(tid<Q){ hi[tid]=-INFINITY;normal[tid]=0; }
  __syncthreads();
  Acc sum[2]{};
  for(int base=0;base<rows;base+=K) {
    const int qr=query_block+(group/2)*16+lane%16;
    const int kr=base+(group%2)*16+lane%16;
    Acc dot{};
#pragma unroll
    for(int e=0;e<D;e+=16) {
      Fragment fq{},fk{};
      if(qr<rows)fq=load(q+qr*D+e);
      if(kr<rows)fk=load(k+kr*D+e);
      dot=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fq,fk,dot);
    }
#pragma unroll
    for(int i=0;i<8;++i) {
      const int row=(group/2)*16+2*i+lane/16, col=(group%2)*16+lane%16;
      score[row][col]=kr<rows?dot[i]*0.125f:-INFINITY;
    }
    for(int i=tid;i<K*D;i+=THREADS) {
      const int row=base+i/D,col=i%D;
      vt[col][i/D]=row<rows?v[row*D+col]:0;
    }
    __syncthreads();
    if(tid<Q) {
      float peak=hi[tid];
      for(int i=0;i<K;++i)peak=fmaxf(peak,score[tid][i]);
      const float adj=expf(hi[tid]-peak);
      float den=normal[tid]*adj;
      for(int i=0;i<K;++i) {
        const auto p=expf(score[tid][i]-peak);
        prob[tid][i]=bf16(p);
        den+=p;
      }
      hi[tid]=peak;normal[tid]=den;correction[tid]=adj;
    }
    __syncthreads();
#pragma unroll
    for(int part=0;part<2;++part) {
      const int qoff=(group/4+part*2)*16, voff=(group%4)*16;
#pragma unroll
      for(int i=0;i<8;++i)sum[part][i]*=correction[qoff+2*i+lane/16];
#pragma unroll
      for(int e=0;e<K;e+=16) {
        auto fp=load(prob[qoff+lane%16]+e), fv=load(vt[voff+lane%16]+e);
        sum[part]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fp,fv,sum[part]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for(int part=0;part<2;++part) {
    const int qoff=(group/4+part*2)*16, col=(group%4)*16+lane%16;
#pragma unroll
    for(int i=0;i<8;++i) {
      const int row=qoff+2*i+lane/16;
      if(query_block+row<rows)out[(query_block+row)*W+head*D+col]=sum[part][i]/normal[row];
    }
  }
}
constexpr int R=1500;
template<int W, class T> __global__ void norm_rows(const float* x,const float* scale,const float* bias,T* y) {
  const int row=blockIdx.x,lane=threadIdx.x;
  x+=row*W;y+=row*W;
  float mean=0;
  for(int i=lane;i<W;i+=32)mean+=x[i];
  for(int step=16;step;step/=2)mean+=__shfl_xor(mean,step,32);
  mean/=W;
  float var=0;
  for(int i=lane;i<W;i+=32){const float d=x[i]-mean;var=fmaf(d,d,var);}
  for(int step=16;step;step/=2)var+=__shfl_xor(var,step,32);
  const float inv=rsqrtf(var/W+1e-5f);
  for(int i=lane;i<W;i+=32) {
    const float z=(x[i]-mean)*inv*scale[i]+bias[i];
    if constexpr (std::is_same_v<T,float>) y[i]=z;
    else y[i]=bf16(z);
  }
}
template<int W> __global__ void pack_qkv(const float* x,const float* b,std::uint16_t* q,std::uint16_t* k,std::uint16_t* v) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=R*W)return;
  const int row=i/W, col=i%W;
  const int d=(col/D*R+row)*D+col%D, s=row*3*W+col;
  q[d]=bf16(x[s]+b[col]); k[d]=bf16(x[s+W]+b[col+W]); v[d]=bf16(x[s+2*W]+b[col+2*W]);
}
__global__ void as_bf16(const float* x,std::uint16_t* y,int n) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n)y[i]=bf16(x[i]);
}
template<int W> __global__ void residual(const float* a,const float* b,const float* bias,float* dest) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<R*W)dest[i]=a[i]+(b[i]+bias[i%W]);
}
template<int W> __global__ void gelu_bf16(const float* x,const float* bias,std::uint16_t* y) {
  constexpr int F=4*W;
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<R*F){const float v=x[i]+bias[i%F]; y[i]=bf16(0.5f*v*(1.0f+erff(v*0.7071067811865476f)));}
}
constexpr int frames=3000;
// Convert [frame, K/V, head, channel] to [head, K/V, frame, channel]
// so successive decoder reads of a single head stay contiguous.
template<int Width = W> __global__ void pack_cross(const float* source,const float* bias,float* cache) {
  constexpr int W=Width;
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=R*W)return;
  const int row=i/W, col=i%W;
  const int from=row*2*W+col, to=(col/D*2*R+row)*D+col%D;
  cache[to]=source[from];
  cache[to+R*D]=source[from+W]+bias[col];
}
constexpr auto grid=[](int n){return (n+255)/256;};
__global__ void gather(const float* input,int in_rows,int in_cols,int stride,std::uint16_t* x) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  const int rows=(in_rows+stride-1)/stride, cols=3*in_cols;
  if(i>=rows*cols)return;
  const int row=i/cols*stride+(i%cols)/in_cols-1;
  x[i]=row>=0&&row<in_rows?bf16(input[row*in_cols+i%in_cols]):0;
}
template<int W> __global__ void conv_epilogue(float* x,const float* bias,const float* pos,int n) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n)return;
  const float u=x[i]+bias[i%W];
  x[i]=0.5f*u*(1.0f+erff(u*0.7071067811865476f))+(pos?pos[i]:0.0f);
}
void upload(Device<std::uint16_t>& dst,std::span<const float> weights) {
  std::vector<std::uint16_t> buf(weights.size());
  gufo::npu::host::FloatToBf16(weights.data(),buf.data(),weights.size());
  dst.load(buf.data(),buf.size());
}
template<int W> struct Conv {
  Device<std::uint16_t> matrix;
  Device<float> bias{W};
  Conv(Weights& w,const std::string& prefix,int c):matrix(3*c*W) {
    auto data=w.Read(prefix+".weight",{W,std::uint64_t(c),3});
    std::vector<float> row(3*c);
    for(int o=0;o<W;++o){
      auto* m=data.data()+o*3*c;
      for(int k=0;k<c;++k)for(int t=0;t<3;++t)row[t*c+k]=m[k*3+t];
      std::ranges::copy(row,m);
    }
    upload(matrix,data);
    bias.load(w.Read(prefix+".bias",{W}).data(),W);
  }
};
template<int W> struct NormWeights {
  Device<float> w{W},b{W};
  NormWeights(Weights& src,const std::string& prefix) {
    w.load(src.Read(prefix+".weight",{W}).data(),W);b.load(src.Read(prefix+".bias",{W}).data(),W);
  }
};
template<int W> struct EncoderLayer {
  static constexpr int F=4*W;
  NormWeights<W> ln1,ln2;
  Device<std::uint16_t> qw{3*W*W},ow{W*W},uw{F*W},dw{W*F};
  Device<float> qb{3*W},ob{W},ub{F},db{W};
  EncoderLayer(Weights& w,const std::string& p):ln1(w,p+"self_attn_layer_norm"),ln2(w,p+"final_layer_norm") {
    std::vector<float> qkv; qkv.reserve(3*W*W);
    for(char c:std::string_view("qkv")) {
      const auto src=w.Read(p+"self_attn."+c+"_proj.weight",{W,W});
      qkv.insert(qkv.end(),src.begin(),src.end());
    }
    upload(qw,qkv);
    std::array<float,3*W> bias{};
    for(auto [c,block]:{std::pair{'q',0},std::pair{'v',2}}) {
      const auto src=w.Read(p+"self_attn."+c+"_proj.bias",{W});
      std::ranges::copy(src,bias.begin()+block*W);
    }
    qb.load(bias.data(),bias.size());
    upload(ow,w.Read(p+"self_attn.out_proj.weight",{W,W}));ob.load(w.Read(p+"self_attn.out_proj.bias",{W}).data(),W);
    upload(uw,w.Read(p+"fc1.weight",{F,W}));ub.load(w.Read(p+"fc1.bias",{F}).data(),F);
    upload(dw,w.Read(p+"fc2.weight",{W,F}));db.load(w.Read(p+"fc2.bias",{W}).data(),W);
  }
};

template<int W> class ResidentEncoderFor {
  static constexpr int F=4*W;
 public:
  explicit ResidentEncoderFor(Weights& source, int mel_bins, int layer_count = 32)
      : mel_bins_(mel_bins), conv1_(source, "model.encoder.conv1", mel_bins),
        conv2_(source, "model.encoder.conv2", W),
        final_(source, "model.encoder.layer_norm"), layers_(layer_count), audio_(frames*mel_bins) {
    positions_.load(source.Read("model.encoder.embed_positions.weight", {R, W}).data(), R*W);
    for (std::size_t i = 0; i < layers_.size(); ++i)
      layers_[i] = std::make_unique<EncoderLayer<W>>(source, "model.encoder.layers." + std::to_string(i) + ".");
  }

  void Encode(std::span<const float> window, Bf16Gemm& gemm, hipStream_t stream) {
    if (window.size() != std::size_t(frames)*mel_bins_)
      throw std::invalid_argument("Whisper encoder requires one [3000,mel_bins] log-mel window");
    check(hipMemcpyAsync(audio_.ptr, window.data(), window.size_bytes(), hipMemcpyHostToDevice, stream));
    gather<<<grid(frames*3*mel_bins_),256,0,stream>>>(audio_.ptr,frames,mel_bins_,1,columns_.ptr);
    gemm.Run(conv1_.matrix.ptr,columns_.ptr,conv_.ptr,frames,W,mel_bins_*3,stream);
    conv_epilogue<W><<<grid(frames*W),256,0,stream>>>(conv_.ptr,conv1_.bias.ptr,nullptr,frames*W);
    gather<<<grid(R*3*W),256,0,stream>>>(conv_.ptr,frames,W,2,columns_.ptr);
    auto* x = x_.ptr;
    auto* y = y_.ptr;
    gemm.Run(conv2_.matrix.ptr,columns_.ptr,x,R,W,W*3,stream);
    conv_epilogue<W><<<grid(R*W),256,0,stream>>>(x,conv2_.bias.ptr,positions_.ptr,R*W);
    for (const auto& entry : layers_) {
      const auto& l = *entry;
      norm_rows<W><<<R,32,0,stream>>>(x,l.ln1.w.ptr,l.ln1.b.ptr,input_.ptr);
      gemm.Run(l.qw.ptr,input_.ptr,qkv_.ptr,R,3*W,W,stream);
      pack_qkv<W><<<grid(R*W),256,0,stream>>>(qkv_.ptr,l.qb.ptr,q_.ptr,k_.ptr,v_.ptr);
      flash64<W><<<dim3((R+Q-1)/Q,W/D),THREADS,0,stream>>>(q_.ptr,k_.ptr,v_.ptr,attn_.ptr,R);
      as_bf16<<<grid(R*W),256,0,stream>>>(attn_.ptr,input_.ptr,R*W);
      gemm.Run(l.ow.ptr,input_.ptr,projected_.ptr,R,W,W,stream);
      residual<W><<<grid(R*W),256,0,stream>>>(x,projected_.ptr,l.ob.ptr,state_.ptr);
      norm_rows<W><<<R,32,0,stream>>>(state_.ptr,l.ln2.w.ptr,l.ln2.b.ptr,input_.ptr);
      gemm.Run(l.uw.ptr,input_.ptr,projected_.ptr,R,F,W,stream);
      gelu_bf16<W><<<grid(R*F),256,0,stream>>>(projected_.ptr,l.ub.ptr,hidden_.ptr);
      gemm.Run(l.dw.ptr,hidden_.ptr,projected_.ptr,R,W,F,stream);
      residual<W><<<grid(R*W),256,0,stream>>>(state_.ptr,projected_.ptr,l.db.ptr,y);
      std::swap(x,y);
    }
    norm_rows<W><<<R,32,0,stream>>>(x,final_.w.ptr,final_.b.ptr,output_.ptr);
    check(hipGetLastError());
  }

  const float* Output() const { return output_.ptr; }

 private:
  int mel_bins_;
  Conv<W> conv1_, conv2_;
  NormWeights<W> final_;
  std::vector<std::unique_ptr<EncoderLayer<W>>> layers_;
  Device<float> audio_,conv_{frames*W},positions_{R*W},x_{R*W},y_{R*W},output_{R*W},
                state_{R*W},projected_{R*F},qkv_{R*3*W},attn_{R*W};
  Device<std::uint16_t> columns_{R*3*W},input_{R*W},hidden_{R*F},q_{R*W},k_{R*W},v_{R*W};
};
using ResidentEncoder = ResidentEncoderFor<W>;
}  // namespace whisper_turbo::hip_decode
