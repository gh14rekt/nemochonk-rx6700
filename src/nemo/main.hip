// Mistral 5 Nano, wave64 HIP. One session owns the graph and its canonical prefix.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <sys/mman.h>
#include <dlfcn.h>
#include <map>
#include <sys/socket.h>
#include <linux/if_alg.h>
#include <unistd.h>
#include <algorithm>
#include <functional>
#include <future>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <csignal>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
#include "placement.hpp"
#ifndef NEMO_TARGET_ARCH
#define NEMO_TARGET_ARCH "gfx906"
#endif
#include "wave64.hpp"
#include "sampling.hpp"

#if defined(NEMO_RX_FDOT2)
void rx_down32(const void*,const unsigned*,const int*,const int*,const void*,float*,int,hipStream_t);
bool try_dense_fdot(const void*,const float*,float*,int,int,int,hipStream_t);
bool dense_int8_reserve(hipStream_t);
bool try_dense_int8(const void*,const float*,float*,int,int,int,unsigned,unsigned,hipStream_t);
#endif
namespace nemo {
constexpr int width = 3072, wide = width * 3, vocab = 262144;
void check(hipError_t err, const char* op) {
    if (err != hipSuccess) throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(err));
}
#define HIP_OK(call) check((call), #call)

// State is small, mutable and fully snapshotted. Cache is append-only up to
// the logical token cursor; only the suffix can be overwritten after restore.
struct Span { float* ptr; size_t count; };
const bool planes = !std::getenv("NEMO_RAW_Q8");
void repack_plane(void*, size_t bytes, size_t in, size_t out);
constexpr int default_rows = 128, max_rows = 256;
// Keep the normal allocation footprint, including the independent MoE fork.
const int tile_rows = [] {
    const char* mode = std::getenv("NEMO_MICRO");
    return planes && mode && std::string(mode)=="256" ? max_rows : default_rows;
}();
constexpr size_t scratch_words = 32000000;
#include "q8i.hpp"
// Prefill arithmetic of the dense Q8 matrices. NEMO_PREFILL_BITS=8 or 16 selects integer activations for every listed
// shape, NEMO_FDOT2=1 the FP16 kernels for full tiles. Neither: the FP32 path. Variables only for the lab build.
unsigned prefill_int8=0, prefill_int16=0;
const bool prefill_integer=[] {
    const char* bits=std::getenv("NEMO_PREFILL_BITS");
    if (!bits) return false;
    const std::string value(bits);
    if (value=="8") prefill_int8=~0u;
    if (value=="16") prefill_int16=~0u;
    return true; // main() rejects any other value
}();
bool prefill_fdot=[] {
    const char* mode=std::getenv("NEMO_FDOT2");
    return mode && mode[0]=='1' && !mode[1];
}();
void prefill_buffers(hipStream_t s) {
#if defined(NEMO_RX_FDOT2)
#ifndef NEMO_RX_LAB
    if (!prefill_integer) return;
#endif
    if (!dense_int8_reserve(s)) throw std::runtime_error("no VRAM for the integer prefill buffer");
#else
    if (prefill_integer) throw std::runtime_error("NEMO_PREFILL_BITS needs a build with NEMO_BUILD_RX_FDOT2");
    (void)s;
#endif
}
struct Layer {
    Model& model;
    std::string prefix;
    int ctx;
    std::vector<void*> owned;
    std::vector<Span> states, caches;
    float* scratch;
    Layer(Model& m, std::string p, int c, float* ptr=nullptr): model(m), prefix(std::move(p)), ctx(c), scratch(ptr) {}
    float* workspace(size_t count) {
        if (!scratch || count>scratch_words) throw std::runtime_error("invalid workspace request");
        return scratch;
    }
    Layer(const Layer&) = delete;
    ~Layer() { for (auto p : owned) (void)hipFree(p); }
    void* reserve(size_t bytes) {
        owned.push_back(nullptr);
        HIP_OK(hipMalloc(&owned.back(), bytes));
        return owned.back();
    }
    const void* get(const std::string& suffix) {
        auto key = prefix + suffix;
        const size_t n = model.bytes(key);
        std::vector<uint8_t> staging;
        const void* src=model.upload(key,staging);
        void* p = reserve(n);
        if (q8i::enabled && model.is_q8(key) && key != "token_embd.weight" && key != "output.weight") {
            const auto& shape = model.shape(key);
            if (shape.size() != 2) throw std::runtime_error("expected Q8 matrix: " + key);
            const auto v = q8i::convert(src, n, shape[0], shape[1]);
            HIP_OK(hipMemcpy(p, v.data(), n, hipMemcpyHostToDevice));
            return p;
        }
        HIP_OK(hipMemcpy(p, src, n, hipMemcpyHostToDevice));
        if (planes && model.is_q8(key) && key != "token_embd.weight") {
            const auto& shape = model.shape(key);
            if (shape.size() != 2) throw std::runtime_error("expected Q8 matrix: " + key);
            repack_plane(p, n, shape[0], shape[1]);
        }
        return p;
    }
    const float* f32(const std::string& suffix) { return static_cast<const float*>(get(suffix)); }
    float* alloc(size_t count) {
        auto* p = static_cast<float*>(reserve(count * sizeof(float)));
        HIP_OK(hipMemset(p, 0, count * sizeof(float)));
        return p;
    }
    float* state(size_t count) {
        states.push_back({alloc(count), count});
        return states.back().ptr;
    }
    float* cache(size_t stride) {
        caches.push_back({alloc(stride * ctx), stride});
        return caches.back().ptr;
    }
};

// Fidelity baseline: preserve FP32 activations, up to cache storage,
// route inputs and LM head. Four lanes cover each 34-byte Q8_0 block.
struct QBlock { __half d; signed char q[32]; };
static_assert(sizeof(QBlock) == 34);
__global__ void q8_rows(const QBlock* __restrict__ w, const float* __restrict__ x,
                        float* __restrict__ out, int blocks, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 64;
    if (row >= rows) return;
    int lane = threadIdx.x % 64, off = (lane % 4) * 8;
    float acc = 0;
    for (int i = lane / 4; i < blocks; i += 16) {
        const QBlock& b = w[row * blocks + i];
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(float(b.q[off+j]), x[32*i+off+j], dot);
        acc = fmaf(__half2float(b.d), dot, acc);
    }
    for (int d = 32; d; d >>= 1) acc += nemo_wave::down(acc, d, 64);
    if (!lane) out[row] = acc;
}
#include "q8_plane.hpp"
#include "q8_batch.hpp"
void q8(const void* w, const float* x, float* y, int in, int out, hipStream_t s) {
    if (q8i::enabled && out != vocab) return q8i::project(w, x, y, in, out, 1, s);
    if (planes) return q8_plane(w,x,y,in,out,s);
    q8_rows<<<(out+3)/4,256,0,s>>>(static_cast<const QBlock*>(w),x,y,in/32,out);
}
__global__ void embedding(const QBlock* table, const int* ids, float* r) {
    const QBlock* row=table+size_t(ids[blockIdx.y])*(width/32);
    r+=blockIdx.y*wide;
    int i = blockIdx.x * 256 + threadIdx.x;
    float v = __half2float(row[i/32].d) * row[i/32].q[i%32];
    r[i] = r[i+width] = r[i+2*width] = v;
}

// Read and normalize in one CTA. Null read is a plain RMSNorm (MTP).
__device__ float logistic(float x) { return 1.f/(1.f+expf(-x)); }
__global__ void norm(const float* r, const float* read, const float* gain, float* y) {
    r+=blockIdx.x*(read?wide:width); y+=blockIdx.x*width;
    __shared__ float sums[4];
    int tid = threadIdx.x;
    float a[12], ss = 0;
#pragma unroll
    for (int j=0; j<12; ++j) {
        int i = j*256+tid;
        a[j] = read ? logistic(read[0])*r[i]+logistic(read[1])*r[i+width]+logistic(read[2])*r[i+2*width] : r[i];
        ss += a[j]*a[j];
    }
    for (int d=32; d; d>>=1) ss += nemo_wave::down(ss,d,64);
    if (!(tid%64)) sums[tid/64]=ss;
    __syncthreads();
    float inv = rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/width + 1e-5f);
#pragma unroll
    for (int j=0; j<12; ++j) y[j*256+tid]=a[j]*inv*gain[j*256+tid];
}
// One residual lane update, shared by update and the fused decode update+norm.
// Explicit contraction (the D4 code generation of the former expression):
// x*(1 - 0.1*logistic(-retain)) fused over u*(2*logistic(write)).
__device__ __forceinline__ float blend_with(float x, float u, float keep, float lw) {
    return fmaf(x, keep, u * (lw + lw));
}
__device__ __forceinline__ float blend(float x, float u, float write, float retain) {
    return blend_with(x, u, fmaf(logistic(-retain), -0.1f, 1.f), logistic(write));
}
__global__ void update(float* r, const float* u, const float* write, const float* retain) {
    int i=blockIdx.x*256+threadIdx.x;
    r+=blockIdx.y*wide; u+=blockIdx.y*width;
    for (int k=0; k<3; ++k) {
        float& x=r[k*width+i];
        x = blend(x,u[i],write[k],retain[k]);
    }
}
#include "wide.hpp"
struct Residual {
    const float *read, *gain, *write, *retain;
    Residual(Layer& l, const std::string& stem):
        read(wide_read(l,stem+"_read.weight")), gain(l.f32(stem+"_norm.weight")),
        write(l.f32(stem+"_write.weight")), retain(l.f32(stem+"_retain.weight")) {}
    void input(const float* r, float* x, hipStream_t s, int n) { wide_input(r,read,gain,x,s,n); }
    void add(float* r, const float* y, hipStream_t s, int n) { update<<<dim3(12,n),256,0,s>>>(r,y,write,retain); }
};

#include "gdp.hpp"
#include "dsa.hpp"
#include "moe.hpp"
#include "mtp.hpp"

// Optional per-position dumps in the format of tools/nemo_oracle.
const char* trace = std::getenv("NEMO_TRACE");
void dump(int pos, const char* tag, int idx, const float* p, int n, hipStream_t s) {
    if (!trace) return;
    char name[80];
    if (idx<0) snprintf(name,sizeof name,"/p%03d_%s.f32",pos,tag);
    else snprintf(name,sizeof name,"/p%03d_%s%02d.f32",pos,tag,idx);
    std::vector<float> v(n);
    HIP_OK(hipStreamSynchronize(s));
    HIP_OK(hipMemcpy(v.data(),p,n*4,hipMemcpyDeviceToHost));
    std::ofstream out(std::string(trace)+name,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.write(reinterpret_cast<char*>(v.data()),n*4);
    out.close();
}

// The shortcut has no dependency on the current mixer. Its source
// must be materialized before the mixer mutates the three residual lanes.
// A stage owns a pair of events because it issues blocks in order and joins
// every branch before beginning the next one.
struct Fork {
    hipStream_t stream{};
    hipEvent_t ready{}, done{};
    Fork() {
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        HIP_OK(hipEventCreateWithFlags(&ready,hipEventDisableTiming | hipEventDisableSystemFence));
        HIP_OK(hipEventCreateWithFlags(&done,hipEventDisableTiming | hipEventDisableSystemFence));
    }
    ~Fork() {
        (void)hipStreamDestroy(stream);
        (void)hipEventDestroy(ready);
        (void)hipEventDestroy(done);
    }
};

struct Block {
    int idx;
    Layer l;
    std::unique_ptr<GDP> gdp;
    std::unique_ptr<DSA> dsa;
    std::unique_ptr<MoE> moe;
    std::unique_ptr<Dense> dense;
    std::unique_ptr<Residual> mixer, ffn;
    const float *sc_read=nullptr, *sc_gain=nullptr;
    float *x, *y, *shortcut;
    Block(Model& m, int i, int ctx, float* scratch, float* buf): idx(i), l(m,"blk."+std::to_string(i)+".",ctx,scratch) {
        x=buf; y=x+tile_rows*width; shortcut=y+tile_rows*width;
        if (i==1 || i==3 || i==41 || i==43) dense=std::make_unique<Dense>(l);
        else {
            mixer=std::make_unique<Residual>(l,"attn");
            if (i==5 || i==9 || i==14 || i==19 || i==24 || i==29 || i==34 || i==38)
                dsa=std::make_unique<DSA>(l);
            else gdp=std::make_unique<GDP>(l);
            if (i>=5 && i<=39 && i!=8 && i!=13 && i!=18 && i!=23 && i!=28 && i!=33 && i!=37) {
                moe=std::make_unique<MoE>(l);
                sc_read=wide_read(l,"moe_sc_read.weight"); sc_gain=l.f32("moe_sc_norm.weight");
            }
        }
        if (dense || moe) ffn=std::make_unique<Residual>(l,"ffn");
    }
    // Single-token path with deferred residual updates: each update is folded
    // into the next norm of the same residual (possibly in the next block).
    void step(float* r, int pos, hipStream_t s, Fork* fork, Pending& p) {
        if (mixer) {
            pending_norm(r,p,mixer->read,mixer->gain,x,moe?sc_read:nullptr,moe?sc_gain:nullptr,shortcut,s);
            if (moe && fork) {
                HIP_OK(hipGetLastError());
                HIP_OK(hipEventRecord(fork->ready,s));
                HIP_OK(hipStreamWaitEvent(fork->stream,fork->ready,0));
                moe->route(shortcut,fork->stream);
                HIP_OK(hipGetLastError());
                HIP_OK(hipEventRecord(fork->done,fork->stream));
            }
            if (gdp) gdp->run(x,y,pos,s);
            else dsa->run(x,y,pos,s);
            HIP_OK(hipGetLastError());
            p={y,nullptr,mixer->write,mixer->retain};
        }
        if (ffn) {
            pending_norm(r,p,ffn->read,ffn->gain,x,nullptr,nullptr,nullptr,s);
            const float* routed=nullptr;
            if (dense) dense->run(x,y,s);
            else if (fork) { moe->finish(x,y,s,fork->done,false); routed=moe->routed; }
            else moe->run(shortcut,x,y,s);
            HIP_OK(hipGetLastError());
            p={y,routed,ffn->write,ffn->retain};
        }
    }
    void run(float* r, int pos, int n, hipStream_t s, Fork* fork, Pending* p=nullptr) {
        if (p && n==1 && use_wide) return step(r,pos,s,fork,*p);
        const bool dual = use_wide && moe;
        if (dual) wide_norm<true><<<n,256,0,s>>>(r,mixer->read,mixer->gain,x,sc_read,sc_gain,shortcut);
        else if (moe) norm<<<n,256,0,s>>>(r,sc_read,sc_gain,shortcut);
        if (moe && fork) {
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventRecord(fork->ready,s));
            HIP_OK(hipStreamWaitEvent(fork->stream,fork->ready,0));
            moe->route(shortcut,fork->stream);
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventRecord(fork->done,fork->stream));
        }
        if (mixer) {
            if (!dual) mixer->input(r,x,s,n);
            if (n==1) {
                if (gdp) gdp->run(x,y,pos,s);
                else dsa->run(x,y,pos,s);
            } else if (gdp) gdp->batch(x,y,pos,n,s);
            else dsa->batch(x,y,pos,n,s);
            HIP_OK(hipGetLastError());
            mixer->add(r,y,s,n);
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"mix",idx,r+t*wide,wide,s);
        }
        if (ffn) {
            ffn->input(r,x,s,n);
            if (n==1) {
                if (dense) dense->run(x,y,s);
                else if (fork) moe->finish(x,y,s,fork->done);
                else moe->run(shortcut,x,y,s);
            } else if (dense) dense->batch(x,y,n,s);
            else moe->batch(shortcut,x,y,n,s);
            HIP_OK(hipGetLastError());
            ffn->add(r,y,s,n);
        }
        if (trace) for (int t=0;t<n;++t) dump(pos+t,"b",idx,r+t*wide,wide,s);
    }
};

const bool use_mtp = std::getenv("NEMO_MTP") != nullptr;
const bool use_branch = [] {
    const char* p = std::getenv("NEMO_BRANCH");
    return p && p[0]=='1' && !p[1];
}();
const bool split_head=planes && !trace && std::getenv("NEMO_SPLIT_HEAD");
// Single-token handoffs through pinned host memory with a kernel instead
// of a copy-engine transfer (SDMA start latency dominates 36 KiB).
__global__ void relay(float4* __restrict__ dst, const float4* __restrict__ src, int count) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<count) dst[i]=src[i];
}
inline void move_rows(float* dst, const float* src, size_t floats, hipMemcpyKind kind, hipStream_t s) {
    if (floats<=size_t(wide) && !(floats%4)) {
        const int count=int(floats/4);
        relay<<<(count+255)/256,256,0,s>>>(reinterpret_cast<float4*>(dst),reinterpret_cast<const float4*>(src),count);
        HIP_OK(hipGetLastError());
    } else HIP_OK(hipMemcpyAsync(dst,src,floats*4,kind,s));
}
struct Stage {
    int device;
    bool tail;
    // Timings are local to a single stream. No cross-GPU timestamp subtraction.
    hipEvent_t marks[4]{};
    hipEvent_t sent{};
    double incoming=0, compute=0, outgoing=0;
    hipStream_t stream{};
    Layer global;
    const bool fork_decode=std::getenv("NEMO_FORK")!=nullptr;
    std::unique_ptr<Fork> fork;
    std::vector<std::unique_ptr<Block>> blocks;
    // Deferred single-token residual update (fused into the next norm).
    const bool fuse=!trace && use_wide;
    Pending pending;
    Pending* fused() { return fuse ? &pending : nullptr; }
    float *r, *hidden=nullptr, *logits=nullptr;
    float *scratch=nullptr;
    std::vector<std::pair<Span,float*>> shadow;
    int* ids=nullptr;
    const QBlock* table=nullptr;
    const float *read=nullptr, *gain=nullptr;
    const void* head=nullptr;
    Stage(Model& m, int d, int ctx,const Placement& plan,int spec_gpus):
        device(d),tail(d+1==int(plan.resident.size())),global(m,"",ctx) {
        const auto& cuts=plan.cuts;
        select();
        hipDeviceProp_t prop{};
        HIP_OK(hipGetDeviceProperties(&prop,d));
        std::string arch(prop.gcnArchName);
        if (arch.substr(0,arch.find(':'))!=NEMO_TARGET_ARCH)
            throw std::runtime_error("GPU "+std::to_string(d)+" reports "+arch+", expected " NEMO_TARGET_ARCH);
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        if (std::getenv("NEMO_STAGE_STATS"))
            for (auto& marker:marks) HIP_OK(hipEventCreate(&marker));
        if (q8i::enabled) q8i::workspace(stream); // allocate before any request
        prefill_buffers(stream);
        if (fork_decode) fork=std::make_unique<Fork>();
        r=global.alloc(tile_rows*wide);
        scratch=global.alloc(scratch_words);
        auto* buf=global.alloc(tile_rows*wide);
        if (!d) ids=static_cast<int*>(global.reserve(tile_rows*sizeof(int)));
        if (!d) table=static_cast<const QBlock*>(global.get("token_embd.weight"));
        for (int i=cuts[d]; i<cuts[d+1]; ++i) blocks.push_back(std::make_unique<Block>(m,i,ctx,scratch,buf));
        if (use_mtp && d<spec_gpus && !tail) {
            for (auto& b:blocks) {
                auto& states=b->l.states;
                if (!use_branch) {
                    for (Span h:states) shadow.push_back({h,global.alloc(h.count)});
                } else if (b->gdp) {
                    // Reuse the two shadow allocations, not a second KV cache.
                    auto& g=*b->gdp;
                    if (states.size()!=2 || states[0].ptr!=g.history || states[1].ptr!=g.matrix)
                        throw std::runtime_error("unexpected GDP branch state");
                    g.next_history=global.alloc(states[0].count);
                    g.next_matrix=global.alloc(states[1].count);
                } else if (!states.empty()) throw std::runtime_error("unsupported branch state");
            }
        }
        if (tail) {
            read=wide_read(global,"output_wide_read.weight"); gain=global.f32("output_norm.weight");
            hidden=global.alloc(tile_rows*width);
            if (!split_head) { head=global.get("output.weight"); logits=global.alloc(vocab); }
        }
        HIP_OK(hipDeviceSynchronize());
        size_t free, total;
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<"gpu="<<d<<" blocks=["<<cuts[d]<<","<<cuts[d+1]<<") free_mib="<<(free>>20)<<'\n';
    }
    void select() { HIP_OK(hipSetDevice(device)); }
    ~Stage() {
        (void)hipSetDevice(device);
        for (auto marker:marks) if (marker) (void)hipEventDestroy(marker);
        if (sent) (void)hipEventDestroy(sent);
        (void)hipStreamDestroy(stream);
    }
    // Chained branch on stage 1: keep the handoff in r, one block short.
    // Only executed GDP blocks have pending banks; discard clears their flags.
    void propose_prefix(int pos, const float* input) {
        select();
        move_rows(r,input,wide,hipMemcpyHostToDevice,stream);
        for (size_t i=0;i+1<blocks.size();++i) {
            auto& b=blocks[i];
            if (b->gdp) b->gdp->speculative=true;
            b->run(r,pos,1,stream,fork.get(),fused());
        }
        flush(r,pending,stream);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(stream));
    }
    void resume_last(int pos, float* output) {
        select();
        blocks.back()->run(r,pos,1,stream,fork.get(),fused());
        flush(r,pending,stream);
        HIP_OK(hipGetLastError());
        move_rows(output,r,wide,hipMemcpyDeviceToHost,stream);
        HIP_OK(hipStreamSynchronize(stream));
    }
    // Proposal streams have joined. Publish only pending GDP branches and
    // their checkpoint views; the deferred block runs on committed state.
    // Each speculative stage has one committed and two spare GDP banks.
    void ring_init() {
        select();
        for (auto& b:blocks) if (b->gdp) {
            auto& g=*b->gdp;
            g.ring=true;
            g.bank_history[0]=g.history; g.bank_matrix[0]=g.matrix;
            g.bank_history[1]=g.next_history; g.bank_matrix[1]=g.next_matrix;
            g.bank_history[2]=global.alloc(b->l.states[0].count);
            g.bank_matrix[2]=global.alloc(b->l.states[1].count);
            g.committed=0;
        }
        slots=global.alloc(3*size_t(wide));
    }
    void speculate() { for (auto& b:blocks) if (b->gdp) b->gdp->ring_speculate(); }
    // Blocks [first,last) of one single-token pass on a slot residual; the
    // split stage is shared by two in-flight tokens, so passes serialize.
    std::mutex busy;
    float* slots=nullptr;
    void range(int token, int pos, const float* input, float* output, int first, int last, bool spec) {
        std::lock_guard<std::mutex> guard(busy);
        select();
        float* rb=slots+size_t(pos%3)*wide;
        if (!first) move_rows(rb,input,wide,hipMemcpyHostToDevice,stream);
        for (int i=first;i<last;++i) {
            auto& b=blocks[i];
            if (spec && b->gdp) b->gdp->ring_speculate();
            else if (b->gdp && !b->gdp->spec.empty()) throw std::runtime_error("verified token over speculative banks");
            b->run(rb,pos,1,stream,fork.get(),fused());
            if (spec && b->gdp) b->gdp->speculative=false;
        }
        flush(rb,pending,stream);
        if (last==int(blocks.size())) move_rows(output,rb,wide,hipMemcpyDeviceToHost,stream);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(stream));
        (void)token;
    }
    void settle() { for (auto& b:blocks) if (b->gdp) b->gdp->speculative=false; }
    void commit_oldest() {
        for (auto& b:blocks) if (b->gdp && !b->gdp->spec.empty()) {
            auto& g=*b->gdp;
            g.ring_commit();
            b->l.states[0].ptr=g.history;
            b->l.states[1].ptr=g.matrix;
        }
    }
    void flush_spec() { for (auto& b:blocks) if (b->gdp) b->gdp->ring_flush(); }
    bool clean() const {
        for (auto& b:blocks) if (b->gdp && !b->gdp->spec.empty()) return false;
        return true;
    }
    void accept_branch() {
        for (auto& b:blocks) if (b->gdp && b->gdp->speculative) {
            auto& g=*b->gdp;
            std::swap(g.history,g.next_history);
            std::swap(g.matrix,g.next_matrix);
            b->l.states[0].ptr=g.history;
            b->l.states[1].ptr=g.matrix;
            g.speculative=false;
        }
    }
    void branch(bool restore) {
        select();
        if (use_branch) {
            for (auto& b:blocks) if (b->gdp) b->gdp->speculative=!restore;
            return;
        }
        for (auto [state,copy]:shadow) {
            auto* p=state.ptr;
            if (restore) std::swap(p,copy);
            HIP_OK(hipMemcpyAsync(copy,p,state.count*4,hipMemcpyDeviceToDevice,stream));
        }
        if (restore) HIP_OK(hipStreamSynchronize(stream));
    }
    // Transfer only three 3072-wide vectors per edge. Pinned bounce buffers
    // avoid depending on P2P access across the host's two PCIe switches.
    void step(const int* tokens, int pos, int n, float* input, float* output, bool last, Stage* consumer=nullptr) {
        auto s=stream;
        const bool time=marks[0] && n>1;
        if (time) HIP_OK(hipEventRecord(marks[0],s));
        if (!device) {
            HIP_OK(hipMemcpyAsync(ids,tokens,n*sizeof(int),hipMemcpyHostToDevice,s));
            embedding<<<dim3(12,n),256,0,s>>>(table,ids,r);
            if (trace) for (int t=0;t<n;++t) dump(pos+t,"embed",-1,r+t*wide,wide,s);
        } else move_rows(r,input,size_t(n)*wide,hipMemcpyHostToDevice,s);
        if (time) HIP_OK(hipEventRecord(marks[1],s));
        for (auto& b : blocks) b->run(r,pos,n,s,n==1 ? fork.get() : nullptr,n==1 ? fused() : nullptr);
        flush(r,pending,s);
        if (time) HIP_OK(hipEventRecord(marks[2],s));
        if (!tail) move_rows(output,r,size_t(n)*wide,hipMemcpyDeviceToHost,s);
        else {
            if (output) {
                wide_input(r,read,gain,hidden,s,n);
                move_rows(output,hidden,size_t(n)*width,hipMemcpyDeviceToHost,s);
            }
            for (int t=trace?0:(last?n-1:n);t<n;++t) {
                float* row=hidden+t*width;
                if (!output) wide_input(r+t*wide,read,gain,row,s,1);
                dump(pos+t,"norm",-1,row,width,s);
                if (split_head) continue;
                q8(head,row,logits,width,vocab,s);
                dump(pos+t,"logits",-1,logits,vocab,s);
            }
        }
        HIP_OK(hipGetLastError());
        if (consumer) {
            // The very next step waits on the consumer stream, then does
            // an ordinary blocking finish before reporting branch completion.
            // No host access to this pinned row occurs between the stages.
            if (!sent) HIP_OK(hipEventCreateWithFlags(&sent,hipEventDisableTiming));
            HIP_OK(hipEventRecord(sent,s));
            consumer->select();
            HIP_OK(hipStreamWaitEvent(consumer->stream,sent,0));
            select();
            return;
        }
        if (time) HIP_OK(hipEventRecord(marks[3],s));
        HIP_OK(hipStreamSynchronize(s));
        if (time) {
            float ms;
            HIP_OK(hipEventElapsedTime(&ms,marks[0],marks[1])); incoming+=ms/1000.;
            HIP_OK(hipEventElapsedTime(&ms,marks[1],marks[2])); compute+=ms/1000.;
            HIP_OK(hipEventElapsedTime(&ms,marks[2],marks[3])); outgoing+=ms/1000.;
        }
    }
};

#include "top1.hpp"
#include "cdf.hpp"
#include "topk.hpp"
#include "head.hpp"
#include "lookahead.hpp"

// A check point stores the whole recurrent state but no duplicate KV rows.
// Snapshots belong to a single lineage. Trim descendants *before* appending.
#include "pinned_alloc.hpp"
struct Checkpoint {
    int pos;
    std::vector<float,PinnedAlloc<float>> state;
    std::vector<float> scores, hidden;
};
using Tokens = std::vector<int>;
// Lab-only, in-process SHA-256 via Linux AF_ALG. No files or raw state IPC.
const bool state_test=[] {
    const char* p=std::getenv("NEMO_STATE_TEST");
    return p && p[0]=='1' && !p[1];
}();
// Reusable worker for the two decode3 side tasks. std::async created two
// threads per token; keeping them alive removes that per-token overhead.
struct Worker {
    std::mutex mutex;
    std::condition_variable cv;
    std::function<void()> job;
    bool has=false, done=true, stop=false;
    std::thread thread; // last, the callback can start immediately
    Worker(): thread([this]{ loop(); }) {}
    ~Worker() {
        { std::lock_guard<std::mutex> g(mutex); stop=true; }
        cv.notify_all();
        if (thread.joinable()) thread.join();
    }
    void loop() {
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> g(mutex);
                cv.wait(g,[&]{return stop || has;});
                if (stop) return;
                f=std::move(job);
                has=false;
            }
            f();
            { std::lock_guard<std::mutex> g(mutex); done=true; }
            cv.notify_all();
        }
    }
    void submit(std::function<void()> f) {
        { std::lock_guard<std::mutex> g(mutex); job=std::move(f); has=true; done=false; }
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> g(mutex);
        cv.wait(g,[&]{return done;});
    }
};

volatile std::sig_atomic_t yield_requested=0;

struct Session {
    int ctx;
    int devices=0, last_gpu=0;
    int stage_limit=0;
    // Number of GPUs processing the next token, independent of chain length.
    int spec_gpus=3;
#ifdef NEMO_RX_LAB
    int spec_capacity=3;
    // Opt-in lab test. The sender writes a 36 KiB row into a slot on
    // the receiver. The consumer reads locally after producer stream sync.
    std::vector<float*> peer_slots;
    bool use_peers=false;
    void prepare_peers() {
        peer_slots.assign(last_gpu,nullptr);
        auto node=[](int d) {
            hipDeviceProp_t prop{};
            HIP_OK(hipGetDeviceProperties(&prop,d));
            char path[128];
            std::snprintf(path,sizeof(path),"/sys/bus/pci/devices/%04x:%02x:%02x.0/numa_node",
                          prop.pciDomainID,prop.pciBusID,prop.pciDeviceID);
            int numa=-1;
            if (!(std::ifstream(path)>>numa)) return -1;
            return numa;
        };
        int ready=0;
        for (int d=0;d<last_gpu;++d) {
            const int a=node(d), b=node(d+1);
            int ok=0;
            if (a>=0 && a==b) HIP_OK(hipDeviceCanAccessPeer(&ok,d,d+1));
            if (ok) {
                stages[d]->select();
                HIP_OK(hipDeviceEnablePeerAccess(d+1,0));
                stages[d+1]->select();
                peer_slots[d]=stages[d+1]->global.alloc(3*size_t(wide));
                ++ready;
            }
            std::cerr<<"relay "<<d<<"->"<<d+1<<" nodes="<<a<<","<<b
                     <<" route="<<(ok?"peer-write":"host")<<'\n';
        }
        if (!ready) throw std::runtime_error("no same-node peer slots");
    }
    // Target per-stage elapsed times, then draft-start / pick / last speculative
    // stage / chain-start / chain-end / projection-end / total. All in ms.
    std::array<double,13> restart_profile{};
    long restart_profile_n=0;
#endif
    std::vector<std::unique_ptr<Stage>> stages;
    Worker b_worker, c_worker;
    int batch = 1024;
    int chunk = 1024, step_limit = 16384;
    int planned=0, planned_tile=0; // rest of the prefill chunk in progress
    int micro = planes ? tile_rows : 1;
    float* pinned=nullptr;
    float* previous=nullptr;
    double* cdf_host=nullptr;
    std::unique_ptr<SplitHead> split;
    std::unique_ptr<DraftHead> draft_head;
    std::unique_ptr<Lookahead> draft;
    top_detail::Best* top_buffer=nullptr;
    int device_winner=-1; // set only while latest scores are device-owned
    // Chain depth stays two even when stage 1 only ran a prefix.
    const bool chain=std::getenv("NEMO_CHAIN")!=nullptr;
    const bool pipe_kv=std::getenv("NEMO_PIPE_KV") && !trace;
    const bool early_head=chain && split_head && std::getenv("NEMO_EARLY_HEAD");
    const bool time_chain=std::getenv("NEMO_CHAIN_TIMES")!=nullptr;
    struct Times {
        double predict=0,front=0,tail=0,head=0,total=0;
        int n=0;
    } times[2];
    int tentative=-1, depth=0;
    // Three tokens in flight (chain + branch + split MTP): tentative = guess at tokens.size()
    // (has passed stages 0..2), tentative2 = guess one later (passed stage 0).
    const bool pipe3=chain && use_branch && split_head && use_mtp && !trace;
    int tentative2=-1;
    // The serve loop replies with a sampled token before decoding it; the
    // draft verdict for that token is recorded first, so counters still
    // describe every verified token in the reply that returns it.
    bool observed=false;
    void observe(int id) {
        if (draft && tentative>=0) { draft->observe(tentative==id); observed=true; }
    }
    long p3n=0; double p3[7]={}; long rsn=0; double rs[6]={};
    Tokens tokens;
    std::vector<float> scores;
    std::deque<Checkpoint> snapshots;
    explicit Session(Model& m, int cap): ctx(cap), scores(vocab) {
        if (std::getenv("NEMO_CHUNK")) chunk=std::stoi(std::getenv("NEMO_CHUNK"));
        if (chunk<1 || chunk>16384) throw std::runtime_error("invalid NEMO_CHUNK");
        if (planes && std::getenv("NEMO_MICRO")) micro=std::stoi(std::getenv("NEMO_MICRO"));
        if (micro<1 || (micro>default_rows && micro!=tile_rows)) throw std::runtime_error("invalid NEMO_MICRO");
        HIP_OK(hipGetDeviceCount(&devices));
        last_gpu=devices-1;
        if (const char* cap=std::getenv("NEMO_STAGE_LIMIT")) {
            size_t end=0;
            stage_limit=std::stoi(cap,&end);
            if (cap[end] || stage_limit<1 || stage_limit>devices)
                throw std::runtime_error("NEMO_STAGE_LIMIT must be 1..number of devices");
        }
        if (const char* value=std::getenv("NEMO_TAIL_PRIORITY")) {
            if (std::string_view(value)!="0" && std::string_view(value)!="1")
                throw std::runtime_error("NEMO_TAIL_PRIORITY expects 0 or 1");
            tail_priority=value[0]=='1';
        }
        Placement plan(m,devices,ctx,use_mtp,split_head,pipe3,std::getenv("NEMO_CUTS"));
        plan.describe(m);
        if (chain && use_mtp && devices<3) throw std::runtime_error("chained draft needs at least 3 GPUs");
        for (int d=0;d<devices;++d) {
            HIP_OK(hipSetDevice(d));
            size_t free,total;
            HIP_OK(hipMemGetInfo(&free,&total));
            if (plan.resident[d]>free)
                throw std::runtime_error("insufficient free VRAM on GPU "+std::to_string(d)+
                                         " (free MiB "+std::to_string(free>>20)+")");
        }
        stages.reserve(devices);
        if (const char* n=std::getenv("NEMO_SPEC_GPUS")) {
            if (!pipe3 || (std::string_view(n)!="3" && std::string_view(n)!="4"))
                throw std::runtime_error("NEMO_SPEC_GPUS requires 3 or 4 in the three-token schedule");
            spec_gpus=n[0]-'0';
            if (spec_gpus>=devices)
                throw std::runtime_error("speculative prefix must leave a target GPU");
        }
#ifdef NEMO_RX_LAB
        spec_capacity=spec_gpus;
#endif
        for (int d=0;d<devices;++d) stages.emplace_back(std::make_unique<Stage>(m,d,ctx,plan,spec_gpus));
        if (split_head) split=std::make_unique<SplitHead>(m,stages);
        // Only the three-token schedule overlaps both projections and needs
        // a second set of head weights. Other paths share the target head.
        if (pipe3) draft_head=std::make_unique<DraftHead>(m,stages);
        if (use_mtp) {
            auto& owner=*stages[0];
            owner.select();
            draft=std::make_unique<Lookahead>(m,ctx,owner,*stages.back(),split.get(),draft_head.get());
            // Unsplit Lookahead construction finishes on the tail device.
            owner.select();
            if (pipe_kv) draft->mtp.work=draft->layer.alloc(tile_rows*3*width);
        }
        if (pipe3) {
            if (!draft || !draft_head) throw std::runtime_error("NEMO_PIPE3 needs NEMO_MTP and the split head");
            const int count=int(stages[spec_gpus-1]->blocks.size());
            pipe_tail=spec_gpus==4 ? 0 : std::min(5,count-1);
            if (const char* value=std::getenv("NEMO_PIPE_TAIL")) {
                const std::string arg(value);
                if (arg.empty() || arg.size()>2 || arg.find_first_not_of("0123456789")!=std::string::npos)
                    throw std::runtime_error("NEMO_PIPE_TAIL expects a nonnegative block count");
                pipe_tail=std::stoi(arg);
                if (pipe_tail>=count)
                    throw std::runtime_error("NEMO_PIPE_TAIL must leave at least one block on the speculative path");
            }
            for (int d=0;d<spec_gpus;++d) stages[d]->ring_init();
            auto flag=[](const char* key) {
                const char* value=std::getenv(key);
                if (value && std::string_view(value)!="0" && std::string_view(value)!="1")
                    throw std::runtime_error(std::string(key)+" expects 0 or 1");
                return value && value[0]=='1';
            };
            event_edges=flag("NEMO_EVENT_EDGES");
            if (event_edges && (devices!=6 || spec_gpus!=4))
                throw std::runtime_error("NEMO_EVENT_EDGES requires six devices and four speculative stages");
            defer_chain=flag("NEMO_DEFER_CHAIN");
            if (defer_chain && devices<5)
                throw std::runtime_error("NEMO_DEFER_CHAIN requires a device after GPU 3");
            draft->backoff=flag("NEMO_MTP_BACKOFF");
            draft_head->force_full=flag("NEMO_MTP_FULL");
#ifdef NEMO_RX_LAB
            if (flag("NEMO_LAB_P2P")) prepare_peers();
#endif
        }
        if (!split && (top_detail::enabled || cdf_detail::enabled || topk_detail::enabled)) {
            stages.back()->select();
            top_buffer=static_cast<top_detail::Best*>(stages.back()->global.reserve(topk_detail::scratch_bytes(vocab)));
        }
        batch=std::max(pipe3?3:2,chunk);
        const size_t words=size_t(last_gpu)*batch*wide+(draft?(batch+1)*width:(state_test?width:0));
        const size_t extra=topk_detail::enabled ? topk_detail::host_bytes :
                           cdf_detail::enabled ? cdf_detail::host_bytes : 0;
        static_assert(topk_detail::host_bytes>=cdf_detail::host_bytes);
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),std::max<size_t>(4,words*4+extra),hipHostMallocPortable));
        if (extra) cdf_host=reinterpret_cast<double*>(pinned+words);
        if (draft || state_test) previous=pinned+size_t(last_gpu)*batch*wide;
    }
    ~Session() {
#ifdef NEMO_RX_LAB
        for (int d=0;d<int(peer_slots.size());++d) if (peer_slots[d]) {
            (void)hipSetDevice(d);
            (void)hipDeviceDisablePeerAccess(d+1);
        }
#endif
        if (pinned) (void)hipHostFree(pinned);
        if (time_chain && rsn) std::cerr<<"pipe3 restart n="<<rsn<<" x: S0 "<<rs[0]/rsn<<" S1 "<<rs[1]/rsn<<" S2 "<<rs[2]/rsn<<" S3 "<<rs[3]/rsn<<" head "<<rs[4]/rsn<<" total "<<rs[5]/rsn<<'\n';
        if (time_chain && p3n) std::cerr<<"pipe3 steady n="<<p3n<<" A: S3 "<<p3[0]/p3n<<" head "<<p3[1]/p3n<<" | B: S1 "<<p3[2]/p3n<<" S2 "<<p3[3]/p3n<<" | C: draft "<<p3[4]/p3n<<" S0 "<<p3[5]/p3n<<" | total "<<p3[6]/p3n<<'\n';
        if (time_chain) for (int h=0; h<2; ++h) {
            auto& t=times[h];
            if (t.n) std::cerr<<"chain_hit="<<h<<" n="<<t.n<<" mean_ms predict="<<t.predict/t.n
                <<" front_done="<<t.front/t.n<<" tail_done="<<t.tail/t.n
                <<" target_head="<<t.head/t.n<<" total="<<t.total/t.n<<'\n';
        }
    }
    template<typename F> void history(F fn) {
        for (auto& stage: stages) {
            stage->select();
            for (auto& b: stage->blocks) for (Span h:b->l.states) fn(h);
        }
    }
    // Commands run after all stage/prediction joins. Do not discard a proposal
    // or materialize device scores: either would change the next decode path.
    std::string state_digest(bool draft_only=false) {
        struct FD { int fd; ~FD() { if (fd>=0) ::close(fd); } };
        sockaddr_alg addr{AF_ALG,"hash",0,0,"sha256"};
        FD alg{::socket(AF_ALG,SOCK_SEQPACKET|SOCK_CLOEXEC,0)};
        if (alg.fd<0 || ::bind(alg.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr)))
            throw std::runtime_error("state test requires AF_ALG sha256");
        FD op{::accept4(alg.fd,nullptr,nullptr,SOCK_CLOEXEC)};
        if (op.fd<0) throw std::runtime_error("state digest open failed");
        auto add=[&](const void* data,size_t bytes) {
            if (::send(op.fd,data,bytes,MSG_MORE)!=ssize_t(bytes))
                throw std::runtime_error("state digest update failed");
        };
        const uint64_t pos=tokens.size();
        std::vector<float> buf(vocab);
        auto device=[&](const float* p,size_t words) {
            while (words) {
                size_t n=std::min(words,buf.size());
                HIP_OK(hipMemcpy(buf.data(),p,n*4,hipMemcpyDeviceToHost));
                add(buf.data(),n*4);
                p+=n; words-=n;
            }
        };
        if (draft_only) {
            // Row t-1 pairs hidden[t-1] with embed[t]. No BOS pair or stale suffix.
            int saved_device;
            HIP_OK(hipGetDevice(&saved_device));
            draft->owner.select();
            for (Span h:draft->layer.caches) device(h.ptr,(pos-1)*h.count);
            HIP_OK(hipSetDevice(saved_device));
        } else {
            add(&pos,sizeof(pos));
            for (auto& stage:stages) {
                stage->select();
                // Branch mode leaves active GDP untouched; copy mode mutates it
                // in place, so only the saved pre-proposal bank is committed.
                if (tentative>=0 && stage->device<depth && !use_branch) {
                    for (auto [h,copy]:stage->shadow) device(copy,h.count);
                } else {
                    for (auto& b:stage->blocks) for (Span h:b->l.states) device(h.ptr,h.count);
                }
            }
            // Hash GDP first, then valid KV in block order. Physical stage
            // boundaries must not change the digest of a logical prefix.
            for (auto& stage:stages) {
                stage->select();
                for (auto& b:stage->blocks) for (Span h:b->l.caches) device(h.ptr,pos*h.count);
            }
            add(previous,width*4);
            if (device_winner<0) add(scores.data(),vocab*4);
            else if (split) { split->gather(buf.data()); add(buf.data(),vocab*4); }
            else device(stages.back()->logits,vocab);
        }
        unsigned char digest[32];
        if (::read(op.fd,digest,sizeof(digest))!=sizeof(digest))
            throw std::runtime_error("state digest final failed");
        std::string hex;
        for (unsigned char c:digest) {
            hex+="0123456789abcdef"[c>>4];
            hex+="0123456789abcdef"[c&15];
        }
        return hex;
    }
    void save(bool parking=false) {
        int pos=int(tokens.size());
        if (!pos || (!snapshots.empty() && snapshots.back().pos==pos)) return;
        if (!parking && snapshots.size()==6) snapshots.pop_front();
        if (device_winner>=0) materialize();
        Checkpoint cp{pos,{},scores,{}};
        if (previous) cp.hidden.assign(previous,previous+width);
        size_t total=0,k=0;
        history([&](Span h) { total+=h.count; });
        cp.state.resize(total);
        history([&](Span h) {
            HIP_OK(hipMemcpy(cp.state.data()+k,h.ptr,h.count*4,hipMemcpyDeviceToHost));
            k+=h.count;
        });
        snapshots.emplace_back(std::move(cp));
    }
    void discard() {
        if (pipe3) {
            for (int d=0;d<spec_gpus;++d) stages[d]->flush_spec();
            tentative=tentative2=-1;
            return;
        }
        if (tentative<0) return;
        for (int d=0;d<depth;++d) stages[d]->branch(true);
        tentative=-1;
    }
    void rewind(int common) {
        discard();
        if (common>0 && common==int(tokens.size())) return;
        while (!snapshots.empty() && snapshots.back().pos>common) snapshots.pop_back();
        Checkpoint* cp=snapshots.empty()?nullptr:&snapshots.back();
        size_t k=0;
        history([&](Span h) {
            if (cp) HIP_OK(hipMemcpy(h.ptr,cp->state.data()+k,h.count*4,hipMemcpyHostToDevice));
            else HIP_OK(hipMemset(h.ptr,0,h.count*4));
            k+=h.count;
        });
        for (auto& stage:stages) { stage->select(); HIP_OK(hipDeviceSynchronize()); }
        device_winner=-1;
        tokens.resize(cp?cp->pos:0);
        // A restored prefix must not inherit the draft vocabulary choice
        // from the discarded suffix. Only the last window can affect it.
        if (draft_head) {
            const int n=std::min(int(tokens.size()),DraftHead::window);
            draft_head->foreign=DraftHead::window;
            if (n) draft_head->note(tokens.data()+(tokens.size()-n),n);
        }
        if (cp) {
            scores=cp->scores;
            if (previous) std::copy(cp->hidden.begin(),cp->hidden.end(),previous);
        }
    }
    const bool balance=std::getenv("NEMO_BALANCE");
    // Diagnostic mode limits concurrent work in the prefill graph. Weights
    // and KV stay resident, but only one stage executes its blocks at a time.
    const bool serial_prefill=std::getenv("NEMO_SERIAL_PREFILL");
    const bool stage_stats=std::getenv("NEMO_STAGE_STATS");
    bool tail_priority=false;
    // Bound pipeline drain on short continuations; keep earlier tiles
    // equal so hidden[row] and the KV consumer agree on the last row.
    int tile_for(int count) const {
        if (!balance || count<32 || count>=8*micro) return micro;
        const int cap=std::min(micro, count<=192 ? 32 : count<1024 ? 64 : 128);
        int tiles=(count+cap-1)/cap;
        return std::min(cap,16*((count+16*tiles-1)/(16*tiles)));
    }
    // Returns the rows done: fewer than count after a yield, always whole tiles.
    int forward(const int* ids, int count, int step=0) {
        if (!step) step=tile_for(count);
        using Clock=std::chrono::steady_clock;
        std::vector<double> busy, wait, fill, queue_seconds;
        if (stage_stats) {
            busy.resize(devices+1); wait.resize(devices+1); fill.resize(devices+1);
            queue_seconds.resize(devices+1);
            for (auto& stage:stages) stage->incoming=stage->compute=stage->outgoing=0;
        }
        auto start=stage_stats ? Clock::now() : Clock::time_point{};
        int base=int(tokens.size());
        // A stage serializes all its own recurrence. Different stages can
        // execute different positions concurrently without shifting history.
        std::mutex lock;
        std::condition_variable changed;
        std::vector<int> done(devices);
        const bool serial=serial_prefill || stage_limit==1;
        const bool overlap=draft && pipe_kv && count>step && !serial;
        // Only ready tiles take a ticket. Never reserve a slot while waiting
        // for data from the preceding GPU. All counters use the handoff lock.
        const bool limit=stage_limit>1 && stage_limit<devices && !serial && count>step;
        // One ready tile per worker. Give the last target first refusal,
        // never reserving capacity before its input is ready. Draft KV uses
        // a normal ticket. Every admission, including the tail, costs a slot.
        int next_ticket=0, active=0;
        std::vector<int> waiting(devices+1,INT_MAX);
        auto can_run=[&](int d) {
            if (active>=stage_limit) return false;
            for (int ticket:waiting) if (ticket<waiting[d]) return false;
            return true;
        };
        // SIGUSR1 ends a long prefill early: no new tile enters stage 0, the
        // tiles in flight finish. Guarded by the handoff lock.
        int end=count;
        auto append=[&](int i, int n) {
            if (!i && !base) { ++i; --n; }
            if (n) draft->append(previous+i*width,ids+i,base+i-1,n);
        };
        std::exception_ptr failure;
        auto worker=[&](int d) {
            try {
                if (d<devices) stages[d]->select();
                for (int i=0;i<count;i+=step) {
                    int n=std::min(count-i,step);
                    if (count>step) {
                        std::unique_lock<std::mutex> g(lock);
                        if (!d && i && yield_requested && end==count) { end=i; changed.notify_all(); }
                        const bool blocked=stage_stats && d && done[d-1]<=i;
                        const auto since=blocked ? Clock::now() : Clock::time_point{};
                        changed.wait(g,[&]{return failure || i>=end || !d || done[d-1]>i;});
                        if (blocked) {
                            const double seconds=std::chrono::duration<double>(Clock::now()-since).count();
                            wait[d]+=seconds;
                            if (!i) fill[d]+=seconds;
                        }
                        if (failure || i>=end) return;
                        if (limit) {
                            const auto ready=stage_stats ? Clock::now() : Clock::time_point{};
                            waiting[d]=(tail_priority && d==last_gpu) ? -1 : next_ticket++;
                            changed.wait(g,[&]{return failure || can_run(d);});
                            if (failure) return;
                            waiting[d]=INT_MAX;
                            ++active;
                            if (active<stage_limit) changed.notify_all();
                            if (stage_stats) queue_seconds[d]+=std::chrono::duration<double>(Clock::now()-ready).count();
                        }
                    }
                    // The hidden[t-1] handoff is already pinned and complete once
                    // the tail publishes done. This consumer runs on the draft GPU.
                    const auto begun=stage_stats ? Clock::now() : Clock::time_point{};
                    if (d==devices) {
                        append(i,n);
                        if (stage_stats) busy[d]+=std::chrono::duration<double>(Clock::now()-begun).count();
                        if (limit) {
                            { std::lock_guard<std::mutex> g(lock); --active; }
                            changed.notify_all();
                        }
                        continue;
                    }
                    auto& stage=*stages[d];
                    auto edge=[&](int j){return pinned+(j*batch+i)*wide;};
                    stage.step(ids+i,base+i,n,d?edge(d-1):nullptr,d==last_gpu?(draft?previous+(i+1)*width:nullptr):edge(d),i+n==count);
                    if (stage_stats) busy[d]+=std::chrono::duration<double>(Clock::now()-begun).count();
                    if (count>step) {
                        { std::lock_guard<std::mutex> g(lock); done[d]=i+n; if (limit) --active; }
                        changed.notify_all();
                    }
                }
            } catch (...) {
                { std::lock_guard<std::mutex> g(lock); failure=std::current_exception(); }
                changed.notify_all();
            }
        };
        if (count<=step || serial) {
            for (int d=0;d<devices && !failure;++d) worker(d);
        } else {
            std::vector<std::thread> workers(devices);
            try {
                for (int d=0;d<last_gpu;++d) workers[d]=std::thread(worker,d);
                if (overlap) workers[last_gpu]=std::thread(worker,devices);
                worker(last_gpu);
            } catch (...) {
                { std::lock_guard<std::mutex> g(lock); failure=std::current_exception(); }
                changed.notify_all();
            }
            for (auto& thread:workers) if (thread.joinable()) thread.join();
        }
        if (failure) std::rethrow_exception(failure);
        count=end;
        if (draft && !overlap) {
            // hidden[t-1] and embed[t] produce MTP cache row t-1; no BOS pair.
            for (int i=base?0:1;i<count;) {
                int n=std::min(count-i,step);
                draft->append(previous+i*width,ids+i,base+i-1,n);
                i+=n;
            }
        }
        commit(ids,count,-1,step);
        if (stage_stats && count>=32) {
            std::cerr<<"tile count="<<count<<" step="<<step<<" seconds="<<std::chrono::duration<double>(Clock::now()-start).count()<<" busy";
            for (double s:busy) std::cerr<<" "<<s;
            std::cerr<<" wait"; for (double s:wait) std::cerr<<" "<<s;
            std::cerr<<" fill"; for (double s:fill) std::cerr<<" "<<s;
            std::cerr<<" in"; for (auto& stage:stages) std::cerr<<" "<<stage->incoming;
            std::cerr<<" blocks"; for (auto& stage:stages) std::cerr<<" "<<stage->compute;
            std::cerr<<" out"; for (auto& stage:stages) std::cerr<<" "<<stage->outgoing;
            std::cerr<<" queue"; for (double s:queue_seconds) std::cerr<<" "<<s;
            std::cerr<<"\n";
        }
        return count;
    }
    void materialize() {
        stages.back()->select();
        if (split) split->gather(scores.data());
        else HIP_OK(hipMemcpy(scores.data(),stages.back()->logits,vocab*4,hipMemcpyDeviceToHost));
        for (float f:scores) if (!std::isfinite(f)) throw std::runtime_error("nonfinite logits");
        device_winner=-1;
    }
    void commit(const int* ids, int count, int projected=-1, int step=1) {
        stages.back()->select();
        if (draft) std::copy_n(previous+count*width,width,previous);
        else if (state_test) HIP_OK(hipMemcpy(previous,stages.back()->hidden+((count-1)%step)*width,
                                               width*4,hipMemcpyDeviceToHost));
        if (projected>=0) device_winner=projected;
        else if (split) device_winner=split->project(stages.back()->hidden+((count-1)%step)*width,stages.back()->stream);
        else if (top_buffer) device_winner=top_detail::argmax(stages.back()->logits,top_buffer,stages.back()->stream);
        else materialize();
        tokens.insert(tokens.end(),ids,ids+count);
        if (draft_head) draft_head->note(ids,count);
    }
    void decode(int id, bool ranked) {
        if (!draft) return void(forward(&id,1));
        if (pipe3) return decode3(id,ranked);
        using Clock=std::chrono::steady_clock;
        const auto begin=time_chain ? Clock::now() : Clock::time_point{};
        auto ms=[&] { return std::chrono::duration<double,std::milli>(Clock::now()-begin).count(); };
        int pos=int(tokens.size());
        bool hit=tentative==id;

        const bool defer_last=chain && use_branch;
        if (tentative>=0 && !std::exchange(observed,false)) draft->observe(hit);
        if (!hit) discard();
        else if (use_branch) for (int d=0;d<depth;++d) stages[d]->accept_branch();
        tentative=-1;
        // A full hit starts at edge(depth-1). A prefix hit owns stage 1's r
        // until resume_last publishes edge(1); done then releases stage 1.
        const bool resume=hit && defer_last;
        const int start=resume ? 1 : (hit ? depth : 0);
        auto edge=[&](int d){return pinned+d*batch*wide;};
        auto target=[&](int d) {
            if (resume && d==1) return stages[1]->resume_last(pos,edge(1));
            stages[d]->select();
            stages[d]->step(&id,pos,1,d?edge(d-1):nullptr,d==last_gpu?previous+width:edge(d),true);
        };
        if ((hit && !chain) || !draft->enabled() || pos+1>=ctx || trace) {
            if (!hit && !trace) return void(forward(&id,1));
            if (trace) draft->predict(previous,id,pos-1);
            else draft->append(previous,&id,pos-1,1);
            for (int d=start;d<devices;++d) target(d);
        } else {
            // The target may take the shared head back once predict() has
            // joined all its projections, before the front finishes.
            // Distinct pinned slots protect the handoffs still in flight.
            std::mutex lock;
            std::condition_variable changed;
            int done=start;
            bool head_free=false, head_failed=false;
            int projected=-1;
            double predicted=0,front=0,tail=0,head=0;
            depth=chain ? 2 : std::min(last_gpu,3);
            auto task=std::async(std::launch::async,[&] {
                int guess;
                try {
                    if (!hit) {
                        // The guess cannot enter stage 0 before the target leaves it:
                        // keep the draft off GPU 0 while the target's stage 0 runs.
                        std::unique_lock<std::mutex> g(lock);
                        changed.wait(g,[&]{return done<0 || done>0;});
                        if (done<0) return -1;
                    }
                    guess=draft->predict(previous,id,pos-1);
                } catch (...) {
                    if (early_head) {
                        { std::lock_guard<std::mutex> g(lock); head_failed=true; }
                        changed.notify_one();
                    }
                    throw;
                }
                if (time_chain) predicted=ms();
                if (early_head) {
                    { std::lock_guard<std::mutex> g(lock); head_free=true; }
                    changed.notify_one();
                }
                for (int d=0;d<depth;++d) {
                    std::unique_lock<std::mutex> g(lock);
                    changed.wait(g,[&]{return done<0 || done>d;});
                    if (done<0) return -1;
                    g.unlock();
                    if (defer_last && d==1) {
                        stages[1]->propose_prefix(pos+1,edge(0)+wide);
                        continue;
                    }
                    stages[d]->branch(false);
                    stages[d]->step(&guess,pos+1,1,d?edge(d-1)+wide:nullptr,edge(d)+wide,false);
                }
                if (time_chain) front=ms();
                return guess;
            });
            try {
                for (int d=start;d<devices;++d) {
                    target(d);
                    { std::lock_guard<std::mutex> g(lock); done=d+1; }
                    changed.notify_one();
                }
            } catch (...) {
                { std::lock_guard<std::mutex> g(lock); done=-1; }
                changed.notify_one();
                throw;
            }
            if (time_chain) tail=ms();
            if (early_head) {
                std::unique_lock<std::mutex> g(lock);
                changed.wait(g,[&]{return head_free || head_failed;});
                g.unlock();
                if (head_failed) { task.get(); throw std::runtime_error("failed prediction"); }
                const double t=time_chain ? ms() : 0;
                // The tail already joined the D2H into this pinned row. The
                // previous draw hints at work only, never the next draw's law.
                auto* host=ranked ? reinterpret_cast<top_detail::Best*>(cdf_host) : nullptr;
                projected=split->project_host(previous+width,host);
                if (time_chain) head=ms()-t;
            }
            tentative=task.get();

            // A prefix never writes the speculative edge slot.
            if (!defer_last) std::copy_n(edge(depth-1)+wide,wide,edge(depth-1));
            const double t=time_chain ? ms() : 0;
            commit(&id,1,projected);

            if (time_chain) {
                const double end=ms();
                auto& stats=times[hit];
                ++stats.n; stats.predict+=predicted; stats.front+=front; stats.tail+=tail;
                stats.head+=early_head ? head : end-t; stats.total+=end;
            }
            return;
        }
        commit(&id,1);
    }
    float* slot_edge(int d, int position) {
#ifdef NEMO_RX_LAB
        if (use_peers && peer_slots[d]) return peer_slots[d]+size_t(position%3)*wide;
#endif
        return pinned+size_t(d)*batch*wide+size_t(position%3)*wide;
    }
    // Optionally leave a suffix of the last speculative stage for the
    // verified pass. The layer cuts and the prefill graph stay fixed.
    int pipe_tail=0;
    bool defer_chain=false;
    bool event_edges=false;
    void decode3(int id, bool ranked) {
        const int pos=int(tokens.size());
        const bool hit=tentative>=0 && tentative==id;
        if (tentative>=0 && !std::exchange(observed,false)) draft->observe(hit);
        const int next=tentative2; // in flight at pos+1 (stage 0 done) when hit
        if (hit) for (int d=0;d<spec_gpus;++d) stages[d]->commit_oldest();
        else for (int d=0;d<spec_gpus;++d) stages[d]->flush_spec();
        tentative=tentative2=-1;
        auto* host=ranked ? reinterpret_cast<top_detail::Best*>(cdf_host) : nullptr;
        int projected=-1;
        auto run=[&](int d, int token, int position, bool spec) {
            stages[d]->select();
            if (spec) stages[d]->speculate();
            else if (!stages[d]->clean()) throw std::runtime_error("verified token over speculative banks");
            // In this schedule consecutive calls on the same host branch
            // own GPU 4 then 5 on the target, and 1 then 2 on a steady guess.
            // Restart B must still publish each completed stage to C.
            const bool edge=event_edges && spec_gpus==4 &&
                ((d==4 && !spec) || (d==1 && spec && hit));
            stages[d]->step(&token,position,1,d?slot_edge(d-1,position):nullptr,
                            d==last_gpu?previous+width:slot_edge(d,position),true,
                            edge ? stages[d+1].get() : nullptr);
            if (spec) stages[d]->settle();
        };
        const int boundary=spec_gpus-1;
        const int end=int(stages[boundary]->blocks.size()), split_at=end-pipe_tail;
        auto propose=[&](int d,int token,int position) {
            if (d==boundary && pipe_tail)
                stages[d]->range(token,position,slot_edge(d-1,position),nullptr,0,split_at,true);
            else run(d,token,position,true);
        };
        // The speculative prefix is committed as a unit. The remaining stages form
        // one logical tail and run in order, including all extra GPUs.
        auto finish_target=[&] {
            if (pipe_tail) stages[boundary]->range(id,pos,nullptr,slot_edge(boundary,pos),split_at,end,false);
            for (int d=spec_gpus;d<devices;++d) run(d,id,pos,false);
        };
        const bool speculate=draft->enabled() && pos+2<ctx;
        if (hit && speculate && next>=0) {
            // Steady: A = id finishes; B = next finishes the prefix; C is drafted
            // from hidden[pos-1], id and B, and enters stage 0.
            using Clock=std::chrono::steady_clock;
            const auto t0=Clock::now();
            auto since=[&]{ return std::chrono::duration<double,std::milli>(Clock::now()-t0).count(); };
            double tb1=0,tb2=0,tc1=0,tc2=0,ta1=0,ta2=0;
            std::exception_ptr b_failure, c_failure;
            int c_guess=-1;
            b_worker.submit([&] {
                try {
                    run(1,next,pos+1,true); tb1=since();
                    for (int d=2;d<spec_gpus;++d) propose(d,next,pos+1);
                    tb2=since();
                } catch (...) { b_failure=std::current_exception(); }
            });
            c_worker.submit([&] {
                try {
                    draft->step(previous,id,pos-1);
                    draft->chain(next,pos);
                    const int g=draft->pick(pos); tc1=since();
                    run(0,g,pos+2,true); tc2=since();
                    c_guess=g;
                } catch (...) { c_failure=std::current_exception(); }
            });
            std::exception_ptr failure;
            try {
                finish_target(); ta1=since();
                projected=split->project_host(previous+width,host); ta2=since();
            } catch (...) { failure=std::current_exception(); }
            b_worker.wait();
            c_worker.wait();
            if (!failure && b_failure) failure=b_failure;
            if (!failure && c_failure) failure=c_failure;
            int g=c_guess;
            if (failure) { discard(); std::rethrow_exception(failure); }
            tentative=next; tentative2=g;
            commit(&id,1,projected);
            if (time_chain) { ++p3n; p3[0]+=ta1; p3[1]+=ta2; p3[2]+=tb1; p3[3]+=tb2; p3[4]+=tc1; p3[5]+=tc2; p3[6]+=since(); }
            return;
        }
        if (hit) {
            // Drafting paused: finish id (prefix done) and drop the one behind.
            // MTP row pos-1 still holds the chained estimate: write the real pair.
            stages[0]->flush_spec();
            draft->append(previous,&id,pos-1,1);
            finish_target();
            commit(&id,1);
            return;
        }
        if (!speculate) return void(forward(&id,1));
        // Restart: id crosses every stage; B (fresh draft) follows it through
        // the speculative prefix; C (chained) follows B into stage 0.
        std::mutex lock;
        std::condition_variable changed;
        int done=0, b_done=0;
#ifdef NEMO_RX_LAB
        const auto prof_start=std::chrono::steady_clock::now();
        std::array<double,13> stamp{};
        auto stamp_at=[&](size_t k) {
            if (time_chain) stamp[k]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-prof_start).count();
        };
#endif
        bool drafted=false, failed=false;
        int b_guess=-1;
        auto wait=[&](auto pred) {
            std::unique_lock<std::mutex> g(lock);
            changed.wait(g,[&]{return failed || pred();});
            return !failed;
        };
        auto mark=[&](auto fn) {
            { std::lock_guard<std::mutex> g(lock); fn(); }
            changed.notify_all();
        };
        std::exception_ptr b_failure, c_failure;
        int c_guess=-1;
        b_worker.submit([&] {
            try {
                // Keep the draft off GPU 0 while the verified token's stage 0 runs.
                if (!wait([&]{return done>0;})) return;
                // Restart picks run on GPUs 0 and 3, off the target token's path.
#ifdef NEMO_RX_LAB
                stamp_at(6);
#endif
                draft_head->restart=true;
                const int g=draft->predict(previous,id,pos-1);
#ifdef NEMO_RX_LAB
                stamp_at(7);
#endif
                mark([&]{ b_guess=g; drafted=true; });
                for (int d=0;d<spec_gpus;++d) {
                    if (!wait([&]{return done>d;})) return;
                    propose(d,g,pos+1);
                    mark([&]{ b_done=d+1; });
                }
#ifdef NEMO_RX_LAB
                stamp_at(8);
#endif
            } catch (...) { b_failure=std::current_exception(); mark([&]{ failed=true; }); }
        });
        c_worker.submit([&] {
            try {
                // Chain after B leaves stage 0: the chained MTP and its projection
                // would otherwise slow B's stage 0 on GPU 0 (restart -0.4 ms).
                // GPU 3 also holds draft output shards. Optionally keep the
                // chained pick off it until the verified token has passed.
                if (!wait([&]{return drafted && b_done>0 && (!defer_chain || done>=4);})) return;
#ifdef NEMO_RX_LAB
                stamp_at(9);
#endif
                draft->chain(b_guess,pos);
                const int g=draft->pick(pos);
                run(0,g,pos+2,true);
                c_guess=g;
#ifdef NEMO_RX_LAB
                stamp_at(10);
#endif
            } catch (...) { c_failure=std::current_exception(); mark([&]{ failed=true; }); }
        });
        std::exception_ptr failure;
        const auto r0=std::chrono::steady_clock::now();
        auto rms=[&]{ return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-r0).count(); };
        double rt[6]={};
        try {
            for (int d=0;d<devices;++d) {
                if (d==boundary && pipe_tail) stages[d]->range(id,pos,slot_edge(d-1,pos),slot_edge(d,pos),0,end,false);
                else run(d,id,pos,false);
#ifdef NEMO_RX_LAB
                if (d<6) stamp_at(size_t(d));
#endif
                rt[std::min(d,3)]=rms();
                mark([&]{ done=d+1; });
            }
            projected=split->project_host(previous+width,host);
            rt[4]=rms();
#ifdef NEMO_RX_LAB
            stamp_at(11);
#endif
        } catch (...) { failure=std::current_exception(); mark([&]{ failed=true; }); }
        b_worker.wait();
        c_worker.wait();
        if (!failure && b_failure) failure=b_failure;
        if (!failure && c_failure) failure=c_failure;
        int g=c_guess;
        draft_head->restart=false;
        if (failure || failed) { discard(); if (failure) std::rethrow_exception(failure); throw std::runtime_error("pipelined draft failed"); }
        draft_head->restart=false;
        tentative=b_guess; tentative2=g;
        commit(&id,1,projected);
#ifdef NEMO_RX_LAB
        if (time_chain) {
            stamp_at(12);
            ++restart_profile_n;
            for (size_t i=0;i<stamp.size();++i) restart_profile[i]+=stamp[i];
        }
#endif
        if (time_chain) { rt[5]=rms(); ++rsn; for (int i=0;i<6;++i) rs[i]+=rt[i]; }
    }
    // One-time warm-up after load: the first integer-path prefill pays ~0.5 s
    // of lazy runtime setup. Leaves the session exactly as the R command does.
    void warmup() {
        Tokens ids(320);
        for (int i=0;i<int(ids.size());++i) ids[i]=1000+(i*7919)%100000;
        begin_prompt(ids);
        while (!advance(ids)) {}
        // Also exercise sampling, speculative decode and short-prompt prefill.
        for (int i=0;i<16;++i) {
            const int id=sample(0.6,0.95,32,1234+i,0.02);
            decode(id,topk_detail::supported(0.6,0.95,32,0.02));
        }
        Tokens short_ids(ids.begin(),ids.begin()+42);
        begin_prompt(short_ids);
        while (!advance(short_ids)) {}
        for (int i=0;i<4;++i) decode(sample(0,1,0,7,0),false);
        rewind(0);
        if (draft) { draft->reset_policy(); draft->attempts=draft->accepted=0; }
    }
    int begin_prompt(const Tokens& ids) {
        planned=0;
        int common=int(std::mismatch(tokens.begin(),tokens.end(),ids.begin(),ids.end()).first-tokens.begin());
        rewind(common);
        return int(tokens.size());
    }
    bool advance(const Tokens& ids) {
        if (tokens.size()<ids.size()) {
            int pos=int(tokens.size());
            if (!planned) {
                // Keep a cancellation point on medium continuations even
                // when bulk prompts opt into a deeper pipeline.
                int remaining=int(ids.size())-pos;
                int n=std::min({chunk,remaining,16384-pos%16384});
                // Avoid draining all four stages every 1K on a nearly full
                // chunk. Leave one cancellable suffix of at most 1K; align the
                // preceding tiles to micro so the KV pipeline ends on a full row.
                if (n==remaining && n<chunk && n>1024)
                    n=n<=2048 ? 1024 : ((n-1024+micro-1)/micro)*micro;
                planned=n; planned_tile=tile_for(n);
            }
            // A shorter step beside other lanes ends on a tile of the same
            // plan. Tile sizes change rounding, so they must not follow load.
            const int n=std::min(planned,std::max(1,step_limit/planned_tile)*planned_tile);
            planned-=forward(ids.data()+pos,n,planned_tile);
            if (tokens.size()%16384==0) save();
        }
        if (tokens.size()<ids.size()) return false;
        save();
        return true;
    }
    int sample(double temp, double p, int k, uint64_t seed, double min_p) {
        if (device_winner>=0) {
            const bool ready=split && std::exchange(split->ranked,false);
            if (!temp || k==1) return device_winner;
            // Restored checkpoints have host scores only. Never read a stale
            // projection, including the shared draft/target SplitHead buffers.
            if (topk_detail::supported(temp,p,k,min_p)) {
                auto* host=reinterpret_cast<top_detail::Best*>(cdf_host);
                auto& tail=*stages.back();
                const cdf_detail::Shard shard{tail.device,tail.stream,tail.logits,top_buffer};
                int id=split ? topk_detail::sample(split->shards(),host,scores,temp,p,k,seed,min_p,ready)
                             : topk_detail::sample(std::array{shard},host,scores,temp,p,k,seed,min_p);
                if (id>=0) return id;
            }
            if (cdf_detail::enabled && temp>0 && !k && p==1 && !min_p) {
                int id;
                if (split) id=split->sample_full(device_winner,cdf_host,temp,seed);
                else {
                    auto& tail=*stages.back();
                    const cdf_detail::Shard shard{tail.device,tail.stream,tail.logits,top_buffer};
                    id=cdf_detail::sample(std::array{shard},0,cdf_host,temp,seed);
                }
                if (id>=0) return id;
            }
            materialize();
        }
        return sample_cpu(scores,temp,p,k,seed,min_p);
    }
};

bool end(std::istringstream& in) { return in.eof() || (in>>std::ws).eof(); }
// Formatted extraction alone accepts adjacent fields (1+2, 42.5 as
// seed 42 and min_p .5) and wraps negative unsigned integers.
template<typename T>
bool number(std::istringstream& in, T& value) {
    if (end(in)) return false;
    if (std::is_unsigned<T>::value && in.peek()=='-') return false;
    return (in>>value) && (in.eof() || std::isspace(char(in.peek()),in.getloc()));
}
// Single trusted local stdin client. RAM entries never cross a process or R.
#include "ram_cache.hpp"
#include "lanes.hpp"
void serve(Session& session) {
    RamCache ram(session);
    std::unique_ptr<Lanes> lanes;
    if (const char* value=std::getenv("NEMO_LANES")) {
        const std::string n(value);
        if (n.size()!=1 || n[0]<'1' || n[0]>'0'+Lanes::max_lanes) throw std::runtime_error("NEMO_LANES expects 1..6");
        if (n[0]>'1') lanes=std::make_unique<Lanes>(session,ram,n[0]-'0');
    }
    std::vector<Lanes::Job> jobs;
    std::cout<<"READY"<<std::endl;
    std::string line;
    Tokens pending;
    bool prompt_ready=false;
    int reused=0;
    uint64_t attempts=0, accepted=0;
    const bool report=session.draft && std::getenv("NEMO_DRAFT_STATS");
    if (lanes) std::signal(SIGUSR1,[](int) { yield_requested=1; });
    // The request state above belongs to the bound lane.
    auto hand_over=[&](bool back) {
        auto& l=lanes->lane[lanes->current];
        auto& n=*session.draft; // the counters of the draft run on across lanes
        if (!back) {
            l.pending.swap(pending); l.ready=prompt_ready; l.reused=reused;
            l.attempts=n.attempts-attempts; l.accepted=n.accepted-accepted;
            l.ram={ram.source,ram.lcp,ram.save_ms,ram.restore_ms};
            l.planned=session.planned; l.planned_tile=session.planned_tile;
        } else {
            pending.swap(l.pending); l.pending.clear(); prompt_ready=l.ready; reused=l.reused;
            attempts=n.attempts-l.attempts; accepted=n.accepted-l.accepted;
            session.planned=l.planned; session.planned_tile=l.planned_tile;
            ram.source=l.ram.source; ram.lcp=l.ram.lcp; ram.save_ms=l.ram.save_ms; ram.restore_ms=l.ram.restore_ms;
        }
    };
    while (std::getline(std::cin,line)) {
        std::istringstream in(line); std::string cmd; in>>cmd;
        yield_requested=0;
        // L lane base rows: bind a conversation to a region of the KV rows.
        if (lanes && cmd=="L") {
            int k,base,cap;
            if (number(in,k) && number(in,base) && number(in,cap) && end(in)) {
                hand_over(false);
                const bool ok=lanes->bind(k,base,cap);
                hand_over(true);
                if (ok) { std::cout<<"OK "<<session.tokens.size()<<std::endl; continue; }
            }
        }
        // F lane: park a conversation in RAM and free its rows.
        if (lanes && cmd=="F") {
            int k;
            if (number(in,k) && end(in)) {
                hand_over(false);
                const bool ok=lanes->release(k);
                hand_over(true);
                if (ok) { std::cout<<"OK 0"<<std::endl; continue; }
            }
        }
        // H rows: longest prefill step before the next MORE.
        if (lanes && cmd=="H") {
            int n;
            if (number(in,n) && end(in) && n>=128 && n<=16384 && n%128==0) {
                session.step_limit=n; std::cout<<"OK "<<n<<std::endl; continue;
            }
        }
        // A lane temp p k min_p seed...: queue one generation. G stop...: run all.
        if (lanes && cmd=="A") {
            Lanes::Job job;
            bool ok=number(in,job.lane) && number(in,job.temp) && number(in,job.p) && number(in,job.k) && number(in,job.min_p) &&
                job.lane>=0 && job.lane<int(lanes->lane.size()) && std::isfinite(job.temp) && job.temp>=0 && job.p>0 && job.p<=1 &&
                job.k>=0 && job.k<=vocab && job.min_p>=0 && job.min_p<=1;
            while (ok && !end(in)) {
                uint64_t seed;
                ok=number(in,seed) && int(job.seeds.size())<Lanes::window;
                if (ok) job.seeds.push_back(seed);
            }
            if (ok && !job.seeds.empty()) {
                const auto& l=lanes->lane[job.lane];
                const bool bound=job.lane==lanes->current;
                const int used=int(bound ? session.tokens.size() : l.tokens.size());
                ok=(bound ? prompt_ready : l.ready) && used>1 && used+1<l.cap &&
                    std::none_of(jobs.begin(),jobs.end(),[&](auto& j){ return j.lane==job.lane; });
                if (ok) { jobs.push_back(std::move(job)); std::cout<<"OK "<<jobs.size()<<std::endl; continue; }
            }
            jobs.clear();
        }
        if (lanes && cmd=="G" && !jobs.empty()) {
            std::vector<int> stops; int id; bool ok=true;
            while (ok && !end(in)) if ((ok=number(in,id))) stops.push_back(id);
            if (ok) {
                hand_over(false);
                lanes->joint(jobs,stops);
                hand_over(true);
                std::cout<<"DONE "<<jobs.size()<<std::endl;
                jobs.clear();
                continue;
            }
            jobs.clear();
        }
        if (lanes && cmd=="U" && end(in)) {
            std::cout<<"BUSY "<<lanes->joint_tokens<<' '<<lanes->joint_seconds;
            for (double& t:lanes->busy) { std::cout<<' '<<t; t=0; }
            std::cout<<std::endl;
            lanes->joint_tokens=0; lanes->joint_seconds=0;
            continue;
        }
        if (cmd=="Q" && end(in)) break;
#ifdef NEMO_RX_LAB
        // LAB_PREFILL fdot2 mask8 mask16: arithmetic of the prompts read from now on.
        if (cmd=="LAB_PREFILL" && pending.empty()) {
            int fdot; unsigned low,high;
            if (number(in,fdot) && number(in,low) && number(in,high) && end(in)) {
                prefill_fdot=fdot; prefill_int8=low; prefill_int16=high; std::cout<<"OK"<<std::endl; continue;
            }
        }
        // SCORE keep id...: force these tokens after a prompt, single-token steps. Replies with the count, then per token
        // -log p, KL(kept||this) and whether the best token agrees. keep=1 stores the distributions for later runs.
        if (cmd=="SCORE" && prompt_ready && pending.empty() && !session.tokens.empty()) {
            static std::vector<std::vector<float>> kept;
            int keep,id; Tokens ids; bool ok=number(in,keep) && (keep==0 || keep==1);
            while (ok && !end(in)) if ((ok=number(in,id) && id>=0 && id<vocab)) ids.push_back(id);
            ok=ok && !ids.empty() && session.tokens.size()+ids.size()<size_t(session.ctx) && (keep || kept.size()==ids.size());
            if (ok) {
                session.discard();
                if (keep) kept.assign(ids.size(),{});
                std::ostringstream reply; reply<<"SCORE "<<ids.size()<<std::setprecision(7);
                std::vector<float> now(vocab);
                for (size_t i=0;i<ids.size();++i) {
                    if (session.device_winner>=0) session.materialize();
                    const auto& z=session.scores;
                    const float top=*std::max_element(z.begin(),z.end());
                    double sum=0; for (float f:z) sum+=std::exp(double(f-top));
                    const float shift=float(top+std::log(sum));
                    for (int j=0;j<vocab;++j) now[j]=z[j]-shift;
                    double kl=0; int same=1;
                    if (keep) kept[i]=now;
                    else {
                        const auto& q=kept[i];
                        for (int j=0;j<vocab;++j) if (q[j]>-40) kl+=std::exp(double(q[j]))*(double(q[j])-now[j]);
                        same=std::max_element(q.begin(),q.end())-q.begin()==std::max_element(now.begin(),now.end())-now.begin();
                    }
                    reply<<' '<<-now[ids[i]]<<' '<<kl<<' '<<same;
                    session.forward(&ids[i],1);
                }
                std::cout<<reply.str()<<std::endl;
                continue;
            }
        }
        // Laboratory build only. Switch after P has completed and before
        // sampling, with no speculative slots left from the previous request.
        if (cmd=="LAB_DEPTH" && session.pipe3 && prompt_ready && pending.empty() &&
            session.tentative<0 && session.tentative2<0 && !session.tokens.empty() &&
            std::all_of(session.stages.begin(),session.stages.end(),[](auto& st){return st->clean();})) {
            int n,distributed,delay,peers;
            if (number(in,n) && number(in,distributed) && number(in,delay) && number(in,peers) && end(in) && n>=3 && n<=session.spec_capacity &&
                peers>=0 && peers<=1 && (!peers || !session.peer_slots.empty()) &&
                distributed>=0 && distributed<=1 && delay>=0 && delay<=1 && (!delay || session.devices>=5) && !session.pipe_tail) {
                session.spec_gpus=n;
                session.draft_head->distributed_restart=distributed;
                session.defer_chain=delay;
                session.use_peers=peers;
                session.restart_profile_n=0; session.restart_profile.fill(0.);
                std::cout<<"OK"<<std::endl;
                continue;
            }
        }
        if (cmd=="LAB_RESTART" && session.pipe3 && session.time_chain && end(in)) {
            std::cout<<"RESTART "<<session.restart_profile_n;
            for (double t:session.restart_profile) std::cout<<" "<<t/std::max(1L,session.restart_profile_n);
            std::cout<<std::endl;
            continue;
        }
        if (cmd=="LAB" && session.pipe3 && prompt_ready && pending.empty() &&
            session.tentative<0 && session.tentative2<0 && !session.tokens.empty() &&
            std::all_of(session.stages.begin(),session.stages.end(),[](auto& st){return st->clean();})) {
            int tail,full,policy;
            if (number(in,tail) && number(in,full) && number(in,policy) && end(in) &&
                tail>=0 && tail<int(session.stages[session.spec_gpus-1]->blocks.size()) &&
                full>=0 && full<=1 && policy>=0 && policy<=1) {
                session.pipe_tail=tail;
                session.draft->reset_policy();
                session.draft->backoff=policy;
                auto& h=*session.draft_head;
                h.force_full=full;
                h.n_short=h.n_full=h.n_restart=0;
                session.p3n=session.rsn=0;
                std::fill_n(session.p3,7,0.); std::fill_n(session.rs,6,0.);
                std::cout<<"OK"<<std::endl;
                continue;
            }
        }
        if (cmd=="LAB_STATS" && session.pipe3 && end(in)) {
            const auto& h=*session.draft_head;
            std::cout<<"STATS "<<h.n_short<<" "<<h.n_full<<" "<<h.n_restart<<" "<<session.p3n<<" "<<session.rsn;
            for (double t:session.p3) std::cout<<" "<<t/std::max(1L,session.p3n);
            for (double t:session.rs) std::cout<<" "<<t/std::max(1L,session.rsn);
            std::cout<<std::endl;
            continue;
        }
#endif
        if (cmd=="M" && end(in) && prompt_ready && ram.limit && pending.empty()) {
            std::cout<<"RAM "<<ram.source<<' '<<ram.lcp<<' '<<reused<<' '<<session.tokens.size()-reused
                     <<' '<<long(ram.save_ms*1000)<<' '<<long(ram.restore_ms*1000)
                     <<' '<<ram.used<<' '<<ram.evicted<<' '<<ram.expired<<' '<<ram.pressure<<' '<<ram.alloc_failures<<std::endl;
            continue;
        }
        if (cmd=="R" && end(in)) {
            ram.clear(); ram.completed=0;
            pending.clear();
            prompt_ready=false;
            session.rewind(0);
            if (session.draft) session.draft->reset_policy();
            std::cout<<"OK"<<std::endl;
            continue;
        }
        if (cmd=="X" && end(in)) { prompt_ready=false; pending.clear(); std::cout<<"OK 0"<<std::endl; continue; }
        if (state_test && cmd=="D" && end(in) && pending.empty() && !session.tokens.empty()) {
            std::cout<<session.state_digest()<<std::endl;
            continue;
        }
        if (state_test && cmd=="J" && session.draft && end(in) && pending.empty() && !session.tokens.empty()) {
            std::cout<<session.state_digest(true)<<std::endl;
            continue;
        }
        if (cmd=="P") {
            Tokens ids; int id;
            while (!end(in)) {
                if (!number(in,id) || id<0 || id>=vocab || int(ids.size())>=session.ctx) { ids.clear(); break; }
                ids.push_back(id);
            }
            if (!ids.empty()) {
                prompt_ready=false;
                session.planned=0;
                reused=ram.begin(ids);
                // Only verified guesses count. Keep the adaptive window across prompts.
                if (report) {
                    attempts=session.draft->attempts;
                    accepted=session.draft->accepted;
                }
                pending=std::move(ids);
                cmd="C";
            }
        }
        if (cmd=="C" && end(in) && !pending.empty()) {
            if (session.advance(pending)) {
                ram.completed=int(pending.size());
                prompt_ready=true;
                pending.clear();
                std::cout<<"OK "<<reused<<std::endl;
            } else std::cout<<"MORE "<<session.tokens.size()<<std::endl;
            continue;
        }
        if (cmd=="S" && prompt_ready && !session.tokens.empty() && int(session.tokens.size())<session.ctx) {
            double temp,p,min_p=0; int k; uint64_t seed;
            if (number(in,temp) && number(in,p) && number(in,k) && number(in,seed) &&
                (end(in) || (number(in,min_p) && end(in))) &&
                min_p>=0 && min_p<=1 && std::isfinite(temp) && temp>=0 && p>0 && p<=1 && k>=0 && k<=vocab) {
                int id=session.sample(temp,p,k,seed,min_p);
                // Reply before decoding: the client handles the token while
                // the GPUs advance (every sampled token is decoded, as before;
                // the next command is read once decode returns).
                session.observe(id);
                std::cout<<"T "<<id;
                if (report) std::cout<<" "<<(session.draft->attempts-attempts)<<" "<<(session.draft->accepted-accepted);
                std::cout<<std::endl;
                session.decode(id,topk_detail::supported(temp,p,k,min_p));
                continue;
            }
        }
        std::cout<<"ERR invalid command or context"<<std::endl;
    }
}
} // namespace nemo

int main(int argc,char** argv) try {
    bool plan_only=argc==5 && std::string(argv[3])=="--plan";
    if (argc!=3 && !plan_only)
        throw std::runtime_error("usage: strata-nemo MODEL.gguf CONTEXT [--plan GPU_COUNT]");
    std::string cap=argv[2];
    if (cap.find_first_not_of("0123456789")!=std::string::npos) throw std::runtime_error("expected decimal context");
    int ctx=std::stoi(cap);
    if (ctx<=0 || ctx>350000) throw std::runtime_error("context outside 1..350000");
    if (nemo::q8i::enabled && std::string_view(NEMO_TARGET_ARCH)=="gfx1031")
        throw std::runtime_error("NEMO_Q8I=1 needs more vector registers per workgroup than gfx1031 has. Unset it.");
    if (nemo::prefill_integer && !nemo::prefill_int8 && !nemo::prefill_int16)
        throw std::runtime_error("NEMO_PREFILL_BITS expects 8 or 16");
    nemo::Model model(argv[1],std::getenv("NEMO_MTP_FILE"));
    if (plan_only) {
        const std::string n=argv[4];
        if (n.find_first_not_of("0123456789")!=n.npos) throw std::runtime_error("invalid GPU count");
        const bool pipe=nemo::use_mtp && nemo::split_head && nemo::use_branch && std::getenv("NEMO_CHAIN");
        nemo::Placement plan(model,std::stoi(n),ctx,nemo::use_mtp,nemo::split_head,pipe,std::getenv("NEMO_CUTS"));
        plan.describe(model);
        return 0;
    }
    if (nemo::q8i::enabled && ctx<336) throw std::runtime_error("Q8I warmup needs context >= 336");
    nemo::Session session(model,ctx);
    if (nemo::q8i::enabled) session.warmup();
    nemo::serve(session);
    // Q answered: release ~15 GiB per GPU and the model mapping through process
    // exit (KFD reclaims them) instead of seconds of explicit frees. Lab timing
    // reports print from destructors, so keep the orderly path for them.
    if (!session.time_chain) {
        // The Lookahead destructor's final counters (speculation.py checks them).
        if (session.draft) std::cerr<<"mtp_verified="<<session.draft->attempts<<" accepted="<<session.draft->accepted<<'\n';
        std::cerr.flush();
        std::fflush(stdout);
        std::_Exit(0);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"strata-nemo: "<<e.what()<<'\n';
    return 1;
}
