#include "strata/kernels/qwen4_w4a4_g16_expert.hpp"

#if defined(STRATA_HIP_GFX906)
#include <cuda_runtime.h>
#include <climits>
#include "strata/kernels/qwen4_w4a4_coeff16.hpp"
#include <cuda_fp16.h>

namespace strata::kernels {
namespace {
constexpr int Threads=256;
bool aligned(const void* p){return p && !(reinterpret_cast<uintptr_t>(p)&15u);}
bool valid_output(Qwen4AffineGuOutput o,int entries){
    return o.gate && o.up && o.column_stride>0 && o.column_stride<=2 &&
        o.row_stride>=int64_t(511)*o.column_stride+1 &&
        o.row_stride<=INT64_MAX/(int64_t(entries)+1);
}
bool valid_plan(const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
                int groups,int entries){
    return gp && starts && ng && groups>0 && groups<=256 && entries>0 && entries<=65535;
}

// Every logical16-lane group owns16 consecutive original FP32 values. Code
// packing uses disjoint eight-lane subgroups; the exact sum uses all16 lanes.
__device__ __forceinline__ void write_a4(float value,size_t group,int lane,
                                         Qwen4W4A4G16ActivationView out){
#pragma clang fp contract(off)
    float amax=fabsf(value);
#pragma unroll
    for(int delta=8;delta;delta>>=1)
        amax=fmaxf(amax,__shfl_xor_sync(0xffffffffu,amax,delta,16));
    const float d=amax/7.0f;
    int q=d==0.0f?0:__float2int_rn(value/d);
    q=q>7?7:q<-7?-7:q;
    int sum=q;
#pragma unroll
    for(int delta=8;delta;delta>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,delta,16);
    uint32_t word=uint32_t(q&15)<<(4*(lane&7));
#pragma unroll
    for(int delta=1;delta<8;delta<<=1)word|=__shfl_xor_sync(0xffffffffu,word,delta,16);
    if(!(lane&7))out.codes[group*2+lane/8]=word;
    if(!lane){out.scale[group]=d;out.sum[group]=int16_t(sum);}
}
template<int Columns>
__global__ void __launch_bounds__(Threads) prepare_kernel(
        const float* input,int rows,Qwen4W4A4G16ActivationView out){
    const int i=int(blockIdx.x)*Threads+threadIdx.x;
    if(i>=rows*Columns)return; // Columns is a multiple of256: whole warps.
    write_a4(input[i],size_t(i)/16,threadIdx.x&15,out);
}
template<bool Packed>
constexpr size_t gu_bank_bytes(){
    return Packed ? coeff16::kGuBytes : kQwen4W4A4GuBytes;
}
__device__ __forceinline__ int dot8(uint32_t a,uint32_t b,int accumulator){
    asm("v_dot8_i32_i4 %0, %1, %2, %0" : "+v"(accumulator) : "v"(a),"v"(b));
    return accumulator;
}
template<bool Packed>
struct WeightGroup {
    uint4 words;
    float a,b;
    __device__ void load(const uint8_t* base,size_t index,size_t a_offset,size_t b_offset){
        words=*reinterpret_cast<const uint4*>(base+index*16);
        if constexpr(Packed){
            const uint32_t pair=reinterpret_cast<const uint32_t*>(base+a_offset)[index];
            a=__half2float(__ushort_as_half(static_cast<unsigned short>(pair)));
            b=__half2float(__ushort_as_half(static_cast<unsigned short>(pair>>16)));
        }else{
            a=reinterpret_cast<const float*>(base+a_offset)[index];
            b=reinterpret_cast<const float*>(base+b_offset)[index];
        }
    }
    __device__ __forceinline__ float apply_values(uint4 q,float d0,int16_t s0,float d1,int16_t s1)const{
        int dot0=dot8(words.x,q.x,0);dot0=dot8(words.y,q.y,dot0);
        int dot1=dot8(words.z,q.z,0);dot1=dot8(words.w,q.w,dot1);
        const float first=__fmul_rn(d0,__fmaf_rn(a,float(dot0),__fmul_rn(b,float(s0))));
        const float second=__fmul_rn(d1,__fmaf_rn(a,float(dot1),__fmul_rn(b,float(s1))));
        return __fadd_rn(first,second);
    }
    __device__ __forceinline__ float apply(Qwen4W4A4G16ActivationView x,size_t group)const{
        const uint4 q=*reinterpret_cast<const uint4*>(x.codes+group*4);
        return apply_values(q,x.scale[group*2],x.sum[group*2],x.scale[group*2+1],x.sum[group*2+1]);
    }
};

template<bool Packed>
__global__ void __launch_bounds__(Threads) gu_kernel(
        const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* tok,int cap_groups,int cap_entries,
        Qwen4W4A4G16ActivationView x,Qwen4AffineGuOutput out){
    const int group=blockIdx.y,count=*ng;
    if(count<0 || count>cap_groups || group>=count)return;
    const int begin=starts[group],end=starts[group+1];
    if(begin<0 || end<begin || end>cap_entries)return;
    const auto* bank=reinterpret_cast<const uint8_t*>(gp[group]);
    if(!bank || (reinterpret_cast<uintptr_t>(bank)&15u))return;
    const int lane=threadIdx.x&31,row=int(blockIdx.x)*8+(threadIdx.x>>5);
    WeightGroup<Packed> first,second;
    first.load(bank,size_t(row)*64+lane,kQwen4W4A4GuAOffset,kQwen4W4A4GuBOffset);
    second.load(bank,size_t(row)*64+lane+32,kQwen4W4A4GuAOffset,kQwen4W4A4GuBOffset);
    for(int entry=begin;entry<end;++entry){
        const int token=tok?tok[entry]:entry;
        if(token<0 || token>=x.capacity)continue;
        float result=__fadd_rn(first.apply(x,size_t(token)*64+lane),
                             second.apply(x,size_t(token)*64+lane+32));
#pragma unroll
        for(int delta=16;delta;delta>>=1)
            result=__fadd_rn(result,__shfl_xor_sync(0xffffffffu,result,delta,32));
        if(!lane){float* target=row<512?out.gate:out.up;
            target[int64_t(entry)*out.row_stride+int64_t(row&511)*out.column_stride]=result;}
    }
}

__global__ void __launch_bounds__(Threads) swiglu_kernel(
        Qwen4AffineGuOutput gu,const int32_t* starts,const int32_t* ng,
        int capacity,Qwen4W4A4G16ActivationView h){
    const int groups=*ng;
    if(groups<0 || groups>256)return;
    const int begin=starts[0],end=starts[groups];
    if(begin<0 || end<begin || end>capacity)return;
    for(int64_t i=int64_t(begin)*512+int64_t(blockIdx.x)*Threads+threadIdx.x;
        i<int64_t(end)*512;i+=int64_t(gridDim.x)*Threads){
        const int64_t offset=(i/512)*gu.row_stride+(i%512)*gu.column_stride;
        const float gate=gu.gate[offset];
        const float value=__fmul_rn(gate/__fadd_rn(1.0f,__expf(-gate)),gu.up[offset]);
        write_a4(value,size_t(i)/16,threadIdx.x&15,h);
    }
}

template<bool Packed>
__global__ void __launch_bounds__(Threads) down_kernel(
        const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* dst,int cap_groups,int cap_entries,
        Qwen4W4A4G16ActivationView h,float* out,int64_t row_stride){
    const int group=blockIdx.y,count=*ng;
    if(count<0 || count>cap_groups || group>=count)return;
    const int begin=starts[group],end=starts[group+1];
    if(begin<0 || end<begin || end>cap_entries)return;
    const auto* expert=reinterpret_cast<const uint8_t*>(gp[group]);
    if(!expert || (reinterpret_cast<uintptr_t>(expert)&15u))return;
    const auto* bank=expert+gu_bank_bytes<Packed>();
    const int lane=threadIdx.x&15,row=int(blockIdx.x)*16+(threadIdx.x>>4);
    WeightGroup<Packed> weight;
    weight.load(bank,size_t(row)*16+lane,kQwen4W4A4DownAOffset,kQwen4W4A4DownBOffset);
    for(int entry=begin;entry<end;++entry){
        const int output=dst?dst[entry]:entry;
        if(output<0 || output>=cap_entries)continue;
        float result=weight.apply(h,size_t(entry)*16+lane);
#pragma unroll
        for(int delta=8;delta;delta>>=1)
            result=__fadd_rn(result,__shfl_xor_sync(0xffffffffu,result,delta,16));
        if(!lane)out[int64_t(output)*row_stride+row]=result;
    }
}

// Reuse a four-row A4 tile across the CTA's output-row warps. Weights remain
// in registers; each row retains its own original XOR reduction.
template<bool Down,bool Packed>
__global__ void __launch_bounds__(Threads) bulk4_kernel(
        const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* map,int cap_groups,int cap_entries,
        Qwen4W4A4G16ActivationView x,Qwen4AffineGuOutput gu,float* parts,int64_t stride){
    constexpr int Groups=Down?16:64,Lanes=Down?16:32,Rows=Threads/Lanes;
    __shared__ uint4 codes[4*Groups];
    __shared__ float scales[8*Groups];
    __shared__ int16_t sums[8*Groups];
    const int group=blockIdx.y,count=*ng;
    if(count<0 || count>cap_groups || group>=count)return;
    const int begin=starts[group],end=starts[group+1];
    if(begin<0 || end<begin || end>cap_entries)return;
    const auto* expert=reinterpret_cast<const uint8_t*>(gp[group]);
    if(!expert || (reinterpret_cast<uintptr_t>(expert)&15u))return;
    const auto* bank=expert+(Down?gu_bank_bytes<Packed>():0);
    const int lane=threadIdx.x&(Lanes-1),row=int(blockIdx.x)*Rows+(threadIdx.x/Lanes);
    constexpr size_t A=Down?kQwen4W4A4DownAOffset:kQwen4W4A4GuAOffset;
    constexpr size_t B=Down?kQwen4W4A4DownBOffset:kQwen4W4A4GuBOffset;
    WeightGroup<Packed> first,second;
    first.load(bank,size_t(row)*Groups+lane,A,B);
    if constexpr(!Down)second.load(bank,size_t(row)*Groups+lane+32,A,B);
    for(int base=begin;base<end;base+=4){
        for(int i=threadIdx.x;i<4*Groups;i+=Threads){
            const int entry=base+i/Groups,g=i%Groups;
            int input=-1;
            if(entry<end)input=Down?entry:(map?map[entry]:entry);
            if(input>=0 && input<x.capacity){
                const size_t j=size_t(input)*Groups+g;
                codes[i]=*reinterpret_cast<const uint4*>(x.codes+j*4);
                scales[2*i]=x.scale[2*j];scales[2*i+1]=x.scale[2*j+1];
                sums[2*i]=x.sum[2*j];sums[2*i+1]=x.sum[2*j+1];
            }else{codes[i]=make_uint4(0,0,0,0);scales[2*i]=scales[2*i+1]=0;sums[2*i]=sums[2*i+1]=0;}
        }
        __syncthreads();
        float values[4];int targets[4];bool valid[4];
#pragma unroll
        for(int t=0;t<4;++t){
            const int entry=base+t;
            const int mapped=entry<end?(map?map[entry]:entry):-1;
            targets[t]=Down?mapped:entry;
            valid[t]=entry<end && mapped>=0 && mapped<(Down?cap_entries:x.capacity);
            const int j=t*Groups+lane;
            const uint4 q=codes[j];
            float value=first.apply_values(q,scales[2*j],sums[2*j],scales[2*j+1],sums[2*j+1]);
            if constexpr(!Down){
                const int next=j+32;const uint4 q2=codes[next];
                value=__fadd_rn(value,second.apply_values(q2,scales[2*next],sums[2*next],scales[2*next+1],sums[2*next+1]));
            }
            values[t]=value;
        }
#pragma unroll
        for(int delta=Lanes/2;delta;delta>>=1){
#pragma unroll
            for(int t=0;t<4;++t)values[t]=__fadd_rn(values[t],__shfl_xor_sync(0xffffffffu,values[t],delta,Lanes));
        }
        if(!lane){
#pragma unroll
            for(int t=0;t<4;++t)if(valid[t]){
                if constexpr(Down)parts[int64_t(targets[t])*stride+row]=values[t];
                else{float* output=row<512?gu.gate:gu.up;
                    output[int64_t(targets[t])*gu.row_stride+int64_t(row&511)*gu.column_stride]=values[t];}
            }
        }
        __syncthreads();
    }
}
} // namespace

bool qwen4_w4a4_g16_prepare_f32(const float* x,int rows,int columns,void* out,int capacity,void* stream){
    if(!x || !aligned(out) || rows<1 || rows>capacity || !qwen4_w4a4_g16_activation_bytes(capacity,columns))return false;
    const auto view=qwen4_w4a4_g16_activation_view(out,capacity,columns);
    const unsigned blocks=unsigned(rows)*(columns/Threads);
    if(columns==2048)prepare_kernel<2048><<<blocks,Threads,0,static_cast<cudaStream_t>(stream)>>>(x,rows,view);
    else prepare_kernel<512><<<blocks,Threads,0,static_cast<cudaStream_t>(stream)>>>(x,rows,view);
    return cudaGetLastError()==cudaSuccess;
}
bool qwen4_w4a4_g16_gu_grouped(const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* tok,int groups,int entries,const void* prepared,int capacity,
        Qwen4AffineGuOutput out,void* stream){
    if(!valid_plan(gp,starts,ng,groups,entries) || !aligned(prepared) ||
       !qwen4_w4a4_g16_activation_bytes(capacity,2048) || !valid_output(out,entries))return false;
    const auto view=qwen4_w4a4_g16_activation_view(const_cast<void*>(prepared),capacity,2048);
    gu_kernel<false><<<dim3(128,groups),Threads,0,static_cast<cudaStream_t>(stream)>>>(gp,starts,ng,tok,groups,entries,view,out);
    return cudaGetLastError()==cudaSuccess;
}
bool qwen4_w4a4_g16_swiglu_grouped(Qwen4AffineGuOutput gu,const int32_t* starts,const int32_t* ng,
        int entries,void* hidden,void* stream){
    if(!starts || !ng || !aligned(hidden) || !qwen4_w4a4_g16_activation_bytes(entries,512) || !valid_output(gu,entries))return false;
    const auto view=qwen4_w4a4_g16_activation_view(hidden,entries,512);
    swiglu_kernel<<<unsigned(entries)*2,Threads,0,static_cast<cudaStream_t>(stream)>>>(gu,starts,ng,entries,view);
    return cudaGetLastError()==cudaSuccess;
}
bool qwen4_w4a4_g16_down_grouped(const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* dst,int groups,int entries,const void* hidden,float* out,int64_t stride,void* stream){
    if(!valid_plan(gp,starts,ng,groups,entries) || !aligned(hidden) || !out ||
       !qwen4_w4a4_g16_activation_bytes(entries,512) || stride<2048 || stride>INT64_MAX/(int64_t(entries)+1))return false;
    const auto view=qwen4_w4a4_g16_activation_view(const_cast<void*>(hidden),entries,512);
    down_kernel<false><<<dim3(128,groups),Threads,0,static_cast<cudaStream_t>(stream)>>>(gp,starts,ng,dst,groups,entries,view,out,stride);
    return cudaGetLastError()==cudaSuccess;
}
bool qwen4_w4a4_g16_gu_grouped_bulk4(const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* tok,int groups,int entries,const void* prepared,int capacity,
        Qwen4AffineGuOutput out,void* stream){
    if(!valid_plan(gp,starts,ng,groups,entries) || !aligned(prepared) ||
       !qwen4_w4a4_g16_activation_bytes(capacity,2048) || !valid_output(out,entries))return false;
    const auto view=qwen4_w4a4_g16_activation_view(const_cast<void*>(prepared),capacity,2048);
    bulk4_kernel<false,false><<<dim3(128,groups),Threads,0,static_cast<cudaStream_t>(stream)>>>(
        gp,starts,ng,tok,groups,entries,view,out,nullptr,0);
    return cudaGetLastError()==cudaSuccess;
}
bool qwen4_w4a4_g16_down_grouped_bulk4(const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* dst,int groups,int entries,const void* hidden,float* out,int64_t stride,void* stream){
    if(!valid_plan(gp,starts,ng,groups,entries) || !aligned(hidden) || !out ||
       !qwen4_w4a4_g16_activation_bytes(entries,512) || stride<2048 || stride>INT64_MAX/(int64_t(entries)+1))return false;
    const auto view=qwen4_w4a4_g16_activation_view(const_cast<void*>(hidden),entries,512);
    bulk4_kernel<true,false><<<dim3(128,groups),Threads,0,static_cast<cudaStream_t>(stream)>>>(
        gp,starts,ng,dst,groups,entries,view,{},out,stride);
    return cudaGetLastError()==cudaSuccess;
}
namespace coeff16 {
bool gu_g16_bulk4(const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* tok,int groups,int entries,const void* prepared,int capacity,
        Qwen4AffineGuOutput out,void* stream){
    if(!valid_plan(gp,starts,ng,groups,entries) || !aligned(prepared) ||
       !qwen4_w4a4_g16_activation_bytes(capacity,2048) || !valid_output(out,entries))return false;
    const auto view=qwen4_w4a4_g16_activation_view(const_cast<void*>(prepared),capacity,2048);
    bulk4_kernel<false,true><<<dim3(128,groups),Threads,0,static_cast<cudaStream_t>(stream)>>>(
        gp,starts,ng,tok,groups,entries,view,out,nullptr,0);
    return cudaGetLastError()==cudaSuccess;
}
bool down_g16_bulk4(const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* dst,int groups,int entries,const void* hidden,float* out,int64_t stride,void* stream){
    if(!valid_plan(gp,starts,ng,groups,entries) || !aligned(hidden) || !out ||
       !qwen4_w4a4_g16_activation_bytes(entries,512) || stride<2048 || stride>INT64_MAX/(int64_t(entries)+1))return false;
    const auto view=qwen4_w4a4_g16_activation_view(const_cast<void*>(hidden),entries,512);
    bulk4_kernel<true,true><<<dim3(128,groups),Threads,0,static_cast<cudaStream_t>(stream)>>>(
        gp,starts,ng,dst,groups,entries,view,{},out,stride);
    return cudaGetLastError()==cudaSuccess;
}

bool gu_g16(const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* tok,int groups,int entries,const void* prepared,int capacity,
        Qwen4AffineGuOutput out,void* stream){
    if(!valid_plan(gp,starts,ng,groups,entries) || !aligned(prepared) ||
       !qwen4_w4a4_g16_activation_bytes(capacity,2048) || !valid_output(out,entries))return false;
    const auto view=qwen4_w4a4_g16_activation_view(const_cast<void*>(prepared),capacity,2048);
    gu_kernel<true><<<dim3(128,groups),Threads,0,static_cast<cudaStream_t>(stream)>>>(gp,starts,ng,tok,groups,entries,view,out);
    return cudaGetLastError()==cudaSuccess;
}
bool down_g16(const unsigned long long* gp,const int32_t* starts,const int32_t* ng,
        const int32_t* dst,int groups,int entries,const void* hidden,float* out,int64_t stride,void* stream){
    if(!valid_plan(gp,starts,ng,groups,entries) || !aligned(hidden) || !out ||
       !qwen4_w4a4_g16_activation_bytes(entries,512) || stride<2048 || stride>INT64_MAX/(int64_t(entries)+1))return false;
    const auto view=qwen4_w4a4_g16_activation_view(const_cast<void*>(hidden),entries,512);
    down_kernel<true><<<dim3(128,groups),Threads,0,static_cast<cudaStream_t>(stream)>>>(gp,starts,ng,dst,groups,entries,view,out,stride);
    return cudaGetLastError()==cudaSuccess;
}
} // namespace coeff16
} // namespace strata::kernels
#else
namespace strata::kernels {
bool qwen4_w4a4_g16_prepare_f32(const float*,int,int,void*,int,void*){return false;}
bool qwen4_w4a4_g16_gu_grouped(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,int,int,const void*,int,Qwen4AffineGuOutput,void*){return false;}
bool qwen4_w4a4_g16_swiglu_grouped(Qwen4AffineGuOutput,const int32_t*,const int32_t*,int,void*,void*){return false;}
bool qwen4_w4a4_g16_down_grouped(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,int,int,const void*,float*,int64_t,void*){return false;}
bool qwen4_w4a4_g16_gu_grouped_bulk4(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,int,int,const void*,int,Qwen4AffineGuOutput,void*){return false;}
bool qwen4_w4a4_g16_down_grouped_bulk4(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,int,int,const void*,float*,int64_t,void*){return false;}
namespace coeff16 {
bool gu_g16(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,int,int,const void*,int,Qwen4AffineGuOutput,void*){return false;}
bool down_g16(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,int,int,const void*,float*,int64_t,void*){return false;}
bool gu_g16_bulk4(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,int,int,const void*,int,Qwen4AffineGuOutput,void*){return false;}
bool down_g16_bulk4(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,int,int,const void*,float*,int64_t,void*){return false;}
}
}
#endif
