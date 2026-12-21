#include "ep4_reduce_fixture.hpp"
#include <cuda_runtime.h>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
using namespace qwen4_ep4_fixture;
namespace KERNEL=strata::kernels;
void ck(cudaError_t error,const char* what){if(error!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(error));}
struct Buffer {
 uint8_t* raw=nullptr;size_t bytes=0;
 explicit Buffer(size_t n):bytes(n){ck(cudaMalloc((void**)&raw,n+512),"allocation");ck(cudaMemset(raw,0xa7,n+512),"guard poison");}
 Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
 ~Buffer(){if(raw)cudaFree(raw);}
 template<class T=float>T* ptr()const{return reinterpret_cast<T*>(raw+256);}
 template<class T>void put(const std::vector<T>& v){require(v.size()*sizeof(T)==bytes,"upload extent");ck(cudaMemcpy(raw+256,v.data(),bytes,cudaMemcpyHostToDevice),"upload");}
 template<class T>void equal(const std::vector<T>& v,const char* name)const{
  require(v.size()*sizeof(T)==bytes,"comparison extent");std::vector<uint8_t> got(bytes);ck(cudaMemcpy(got.data(),raw+256,bytes,cudaMemcpyDeviceToHost),"readback");require(std::memcmp(got.data(),v.data(),bytes)==0,name);
 }
 void guards()const{uint8_t g[512];ck(cudaMemcpy(g,raw,256,cudaMemcpyDeviceToHost),"front guard");ck(cudaMemcpy(g+256,raw+256+bytes,256,cudaMemcpyDeviceToHost),"back guard");for(auto v:g)require(v==0xa7,"buffer canary");}
};
// One serial thread per token, all ranks and columns. Uses the original full
// slot image, independently of each rank's poisoned local image.
__global__ void serial_oracle(const float* parts,const float* weights,const int32_t* ids,
 float* out,int tokens,KERNEL::Qwen4EP4Top8Strides s){
 int token=blockIdx.x;if(threadIdx.x||token>=tokens)return;
 for(int rank=0;rank<4;++rank)for(int col=0;col<N;++col){
  bool seen=false;float value=0.f;
  for(int slot=0;slot<K;++slot){
   if(ids[size_t(token)*s.id_token+slot]%4!=rank)continue;
   float a=parts[size_t(token)*s.part_token+size_t(slot)*s.part_slot+col],b=weights[size_t(token)*s.probability_token+slot];
   if(!seen){value=__fmul_rn(a,b);seen=true;}else value=__fmaf_rn(a,b,value);
  }
  out[(size_t(rank)*tokens+token)*s.output_token+col]=value;
 }
}
struct Stream {
 cudaStream_t stream=nullptr;cudaGraphExec_t graph=nullptr;
 Stream(){ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");}
 ~Stream(){if(stream)cudaStreamSynchronize(stream);if(graph)cudaGraphExecDestroy(graph);if(stream)cudaStreamDestroy(stream);}
};
void one_case(int tokens,int pattern){
 Case shape(tokens,tokens!=1,pattern,0);const auto s=shape.s;
 size_t out_words=size_t(tokens)*s.output_token;
 Buffer original(shape.parts.size()*4),weights(shape.prob.size()*4),ids(shape.ids.size()*4);
 Buffer all(out_words*4),pair(out_words*4),zero(out_words*4),poison(out_words*4),oracle(out_words*4*4);
 std::array<std::unique_ptr<Buffer>,4> local,parts;
 for(int rank=0;rank<4;++rank){local[rank]=std::make_unique<Buffer>(out_words*4);parts[rank]=std::make_unique<Buffer>(shape.parts.size()*4);}
 // Explicit default-stream allocation/poison completion before capture or the
 // independent nonblocking stream. No allocation or setup join is timed.
 ck(cudaDeviceSynchronize(),"default-stream initialization join");Stream run;
 auto accumulate=[&](int rank,KERNEL::Qwen4EP4Top8Strides strides,void* stream){return KERNEL::qwen4_ep4_accumulate_top8(parts[rank]->ptr(),weights.ptr(),ids.ptr<int32_t>(),local[rank]->ptr(),tokens,rank,strides,stream);};
 require(!accumulate(0,s,nullptr),"nonnull stream admission");
 auto bad=s;bad.part_slot=std::numeric_limits<int64_t>::max();require(!accumulate(0,bad,run.stream),"overflow admission");
 bad=s;bad.output_token=N-1;require(!accumulate(0,bad,run.stream),"short output stride admission");
 require(!KERNEL::qwen4_ep4_reduce4(nullptr,nullptr,nullptr,nullptr,1,all.ptr(),tokens,s.output_token,s.output_token,run.stream),"active null input admission");
 require(!KERNEL::qwen4_ep4_reduce4(local[0]->ptr(),nullptr,nullptr,nullptr,1,local[0]->ptr(),tokens,s.output_token,s.output_token,run.stream),"active output alias admission");
 require(!KERNEL::qwen4_ep4_reduce4(nullptr,nullptr,nullptr,nullptr,16,all.ptr(),tokens,s.output_token,s.output_token,run.stream),"mask admission");
 ck(cudaStreamBeginCapture(run.stream,cudaStreamCaptureModeThreadLocal),"capture");
 for(int rank=0;rank<4;++rank)require(accumulate(rank,s,run.stream),"local launch");
 require(KERNEL::qwen4_ep4_reduce4(local[0]->ptr(),local[1]->ptr(),local[2]->ptr(),local[3]->ptr(),15,all.ptr(),tokens,s.output_token,s.output_token,run.stream),"four-way launch");
 require(KERNEL::qwen4_ep4_reduce4(poison.ptr(),local[1]->ptr(),local[2]->ptr(),poison.ptr(),6,pair.ptr(),tokens,s.output_token,s.output_token,run.stream),"inactive-NaN QSA2 launch");
 require(KERNEL::qwen4_ep4_reduce4(nullptr,nullptr,nullptr,nullptr,0,zero.ptr(),tokens,s.output_token,s.output_token,run.stream),"all-empty launch");
 cudaGraph_t graph=nullptr;ck(cudaStreamEndCapture(run.stream,&graph),"end capture");
 auto status=cudaGraphInstantiate(&run.graph,graph,nullptr,nullptr,0);cudaGraphDestroy(graph);ck(status,"instantiate");
 for(int refresh:{0,1,0}){
  Case c(tokens,tokens!=1,pattern,refresh);std::array<std::vector<float>,4> expected,rank_parts;
  std::vector<float> blank(out_words,std::bit_cast<float>(Canary));
  original.put(c.parts);weights.put(c.prob);ids.put(c.ids);
  all.put(blank);pair.put(blank);zero.put(blank);poison.put(std::vector<float>(out_words,std::bit_cast<float>(Poison)));
  std::vector<float> oracle_expected;oracle_expected.reserve(4*out_words);
  for(int rank=0;rank<4;++rank){expected[rank]=c.oracle(rank);rank_parts[rank]=c.local_input(rank);parts[rank]->put(rank_parts[rank]);local[rank]->put(blank);oracle_expected.insert(oracle_expected.end(),expected[rank].begin(),expected[rank].end());}
  oracle.put(std::vector<float>(4*out_words,std::bit_cast<float>(Canary)));
  ck(cudaDeviceSynchronize(),"host upload default-to-nonblocking join");
  serial_oracle<<<tokens,1,0,run.stream>>>(original.ptr(),weights.ptr(),ids.ptr<int32_t>(),oracle.ptr(),tokens,s);
  ck(cudaGetLastError(),"serial oracle launch");ck(cudaGraphLaunch(run.graph,run.stream),"captured replay");ck(cudaStreamSynchronize(run.stream),"replay completion");
  oracle.equal(oracle_expected,"serial GPU vs host oracle");
  for(int rank=0;rank<4;++rank){local[rank]->equal(expected[rank],"local production vs independent host/GPU oracle");parts[rank]->equal(rank_parts[rank],"local source unchanged");local[rank]->guards();parts[rank]->guards();}
  all.equal(reduce(expected,tokens,s.output_token,15),"fixed rank tree");
  pair.equal(reduce(expected,tokens,s.output_token,6),"QSA2 inactive ranks not read");
  zero.equal(reduce(expected,tokens,s.output_token,0),"empty rank positive zeros");
  original.equal(c.parts,"original input unchanged");weights.equal(c.prob,"probabilities unchanged");ids.equal(c.ids,"ids unchanged");
  poison.equal(std::vector<float>(out_words,std::bit_cast<float>(Poison)),"inactive poison unchanged");
  for(auto* b:{&original,&weights,&ids,&all,&pair,&zero,&poison,&oracle})b->guards();
 }
 std::printf("{\"kind\":\"case\",\"status\":\"PASS\",\"tokens\":%d,\"pattern\":%d,\"refresh\":\"ABA\",\"fullword_cpu_and_serial_gpu_oracle\":true,\"unowned_nan\":true,\"qsa_mask\":6,\"canaries\":true}\n",tokens,pattern);std::fflush(stdout);
}
int main(int argc,char** argv){try{
 require(argc==2,"usage: ep4_reduce_probe device");char* end=nullptr;long device=std::strtol(argv[1],&end,10);require(end&&!*end&&device>=0&&device<4,"device range");ck(cudaSetDevice(int(device)),"set device");
 for(int tokens:{1,2,3,8,512})for(int pattern:{0,1})one_case(tokens,pattern);
 ck(cudaDeviceSynchronize(),"final completion");std::puts("{\"status\":\"EP4_PRIMITIVES_NUMERIC_PASS\",\"cases\":10,\"graph_replays\":30,\"performance_claim\":false,\"runtime_qualified\":false}");return 0;
}catch(const std::exception& e){std::fprintf(stderr,"ep4_reduce_probe: %s\n",e.what());return 1;}}
