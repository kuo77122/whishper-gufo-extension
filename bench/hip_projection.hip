#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <span>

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
struct Event {
  hipEvent_t event{};
  Event() { check(hipEventCreate(&event)); }
  ~Event() { (void)hipEventDestroy(event); }
};

__global__ void quantize(const float* x, std::int8_t* codes, float* scales) {
  const int lane = threadIdx.x;
  const int i = blockIdx.x*32+lane;
  const float v = x[i];
  float peak = fabsf(v);
  for (int delta=16; delta; delta/=2) peak=fmaxf(peak,__shfl_xor(peak,delta,32));
  if (!lane) scales[blockIdx.x]=peak/127.0f;
  const float factor=peak>0?127.0f/peak:0.0f;
  codes[i]=static_cast<std::int8_t>(rintf(v*factor));
}

template<bool Dot4> __global__ void project(const std::int8_t* w,const float* ws,
    const std::int8_t* x,const float* xs,float* y,int outputs,int inputs) {
  const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  if (row>=outputs) return;
  const int lane=threadIdx.x%32;
  const int blocks=inputs/32;
  const auto* weights=w+static_cast<std::size_t>(row)*inputs;
  float sum=0;
  if constexpr(Dot4) {
    const auto* ww=reinterpret_cast<const int*>(weights);
    const auto* xx=reinterpret_cast<const int*>(x);
    for(int i=lane;i<inputs/4;i+=32) {
      const int b=i/8;
      const int d=__builtin_amdgcn_sudot4(true,xx[i],true,ww[i],0,false);
      sum=fmaf(float(d),ws[row*blocks+b]*xs[b],sum);
    }
  } else {
    for(int b=0;b<blocks;++b) {
      const int i=b*32+lane;
      const int d=int(weights[i])*int(x[i]);
      sum=fmaf(float(d),ws[row*blocks+b]*xs[b],sum);
    }
  }
  for(int delta=16;delta;delta/=2) sum+=__shfl_down(sum,delta,32);
  if(!lane) y[row]=sum;
}
}

void hip_project(int cols,int rows,const std::int8_t* codes,const float* scales,
                 const float* activation,float* cpu_comparison,bool dot4,
                 std::span<float> device_ms, std::span<float> wall_ms) {
  hipDeviceProp_t props{};
  check(hipGetDeviceProperties(&props,0));
  if (std::strncmp(props.gcnArchName,"gfx1151",7)!=0 || props.warpSize!=32)
    throw std::runtime_error("projection probe requires gfx1151 wave32");
  std::printf("HIP target=%s wave=%d CU=%d\n",props.gcnArchName,props.warpSize,props.multiProcessorCount);
  std::size_t size=std::size_t(cols)*rows;
  Device<std::int8_t> weights(size), input_q(cols);
  Device<float> weight_scale(size/32), input_float(cols), input_scale(cols/32), out(rows);
  weights.load(codes,size); weight_scale.load(scales,size/32); input_float.load(activation,cols);
  Stream queue;
  Event begin,end;
  auto run=[&] {
    quantize<<<cols/32,32,0,queue.stream>>>(input_float.ptr,input_q.ptr,input_scale.ptr);
    if(dot4) project<true><<<(rows+7)/8,256,0,queue.stream>>>(weights.ptr,weight_scale.ptr,input_q.ptr,input_scale.ptr,out.ptr,rows,cols);
    else project<false><<<(rows+7)/8,256,0,queue.stream>>>(weights.ptr,weight_scale.ptr,input_q.ptr,input_scale.ptr,out.ptr,rows,cols);
    check(hipGetLastError());
  };
  for(int i=0;i<8;++i)run();
  check(hipStreamSynchronize(queue.stream));
  for (std::size_t i = 0; i < device_ms.size(); ++i) {
    const auto start = std::chrono::steady_clock::now();
    check(hipEventRecord(begin.event,queue.stream));
    run();
    check(hipEventRecord(end.event,queue.stream));
    check(hipEventSynchronize(end.event));
    wall_ms[i] = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    check(hipEventElapsedTime(&device_ms[i],begin.event,end.event));
  }
  check(hipMemcpy(cpu_comparison,out.ptr,rows*sizeof(float),hipMemcpyDeviceToHost));
}
