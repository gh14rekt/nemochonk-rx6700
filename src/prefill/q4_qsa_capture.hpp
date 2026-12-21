// Default-off private diagnostic. No kernel, precision or scratch-budget change.
// Synchronizes the owner stream; acquisition is never a performance sample.
#pragma once
#include "q4_qsa_fixture.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include <cuda_runtime.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace strata::prefill::q4_qsa_diag {
inline bool capture(const float* q, const kernels::QsaAttnPools& pools,
                    const int32_t* ids, const int32_t* steps, const float* q_idx,
                    const float* pooled, const float* dead, const float* attn,
                    const kernels::QsaShapes& s, int64_t tokens, int64_t allocation_tokens, int64_t pos,
                    int64_t layer, int device, int64_t capacity, int64_t slots,
                    int64_t max_blocks, uint64_t scratch_floats, const float* scratch,
                    const void* region, uint64_t region_bytes, bool ordinary_local,
                    cudaStream_t stream, std::string& err) {
    static const char* dir = std::getenv("STRATA_Q4_QSA_CAPTURE_DIR");
    if (!dir || !*dir || std::strcmp(dir,"0") == 0) return true;
    struct Config { int64_t layer=3, pos=16384; bool valid=true; };
    static const Config cfg = [] {
        Config c;
        auto parse=[&](const char* name,int64_t& out) {
            const char* p=std::getenv(name);
            if (!p) return;
            char* end=nullptr; errno=0;
            const long long v=std::strtoll(p,&end,10);
            if (errno || !*p || !end || *end) c.valid=false; else out=v;
        };
        parse("STRATA_Q4_QSA_CAPTURE_LAYER",c.layer);
        parse("STRATA_Q4_QSA_CAPTURE_POS_MIN",c.pos);
        return c;
    }();
    const auto fail = [&](const char* why) {err = std::string("QSA capture: ")+why; return false;};
    const int64_t wanted_layer=cfg.layer, min_pos=cfg.pos;
    if (!cfg.valid || wanted_layer < 0 || wanted_layer >= 40 || wanted_layer%4 != 3 ||
        min_pos < 0 || min_pos > 65535 || dir[0] != '/')
        return fail("invalid layer/position/directory selector");
    if (layer != wanted_layer || pos < min_pos) return true;
    static std::mutex mutex;
    static bool done = false;
    std::lock_guard<std::mutex> lock(mutex);
    if (done) return true;
    if (!ordinary_local || !stream || !q || !ids || !steps || !q_idx || !pooled || !dead || !attn ||
        !pools.page_table || !pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale ||
        pools.k_q4 || pools.v_q4 || pools.k_pool || pools.v_pool || s.n_head != 16 || s.n_head_kv != 2 ||
        s.head_dim != 256 || s.page_size != 4 || s.idx_n_head != 4 || s.idx_dim != 128 ||
        s.idx_block != 4 || s.idx_top_k != 2048 || tokens < 512 || tokens > 4096 || pos < 0 ||
        slots <= 0 || slots != (capacity+3)/4)
        return fail("requires ordinary local Qwen4 GQA8/INT8 PATTN and an absolute existing output directory");
    Header h;
    h.layer = uint64_t(layer); h.device = uint64_t(device); h.source_tokens = uint64_t(tokens);
    h.allocation_tokens = uint64_t(allocation_tokens);
    h.source_scratch_floats = scratch_floats; h.source_batch = source_batch(h.source_tokens,scratch_floats);
    h.queries = std::min(h.source_tokens,4*h.source_batch); h.position = uint64_t(pos); h.capacity = uint64_t(capacity);
    h.logical_pages = (h.position+h.queries+3)/4; h.pooled_rows = (h.position+h.queries)/4+1;
    h.max_blocks = uint64_t(max_blocks);
    h.available_scratch_floats = tail_floats(region,region_bytes,scratch);
    if (!h.available_scratch_floats) return fail("scratch is outside the ordinary phase region");
    h.region_bytes = region_bytes;
    h.scratch_offset = reinterpret_cast<uintptr_t>(scratch)-reinterpret_cast<uintptr_t>(region);
    // Bound all copies before allocating host payload, including the page-table read.
    h.physical_pages = h.logical_pages;
    Layout l;
    if (!layout(h,l)) return fail("unsupported fixture extent");
    // The lease owner creates this host directory with mode0700 before bind
    // mounting it. A root container may create the leaf; completed leaves are
    // readable by the host owner while the private parent prevents traversal.
    struct DirHandle { int fd=-1; ~DirHandle() { if (fd >= 0) ::close(fd); } };
    DirHandle output_dir{::open(dir,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC)};
    struct stat ds{};
    if (output_dir.fd < 0 || ::fstat(output_dir.fd,&ds) || !S_ISDIR(ds.st_mode) || (ds.st_mode&0777) != 0700)
        return fail("output directory must already exist with mode0700, without a symlink leaf");
    std::vector<int32_t> table(size_t(h.logical_pages),-1);
    if (cudaMemcpyAsync(table.data(),pools.page_table,table.size()*4,cudaMemcpyDeviceToHost,stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) return fail("page table copy/synchronize failed");
    int32_t last = -1;
    for (int32_t page : table) {
        if (page < 0 || page >= slots) return fail("nonlocal or out-of-range physical page");
        last = std::max(last,page);
    }
    h.physical_pages = uint64_t(last)+1;
    if (!layout(h,l)) return fail("physical page span exceeds fixture bound");
    std::vector<uint8_t> bytes(size_t(l.total),0xff);
    const void* src[Sections] = {steps,pools.page_table,q,ids,pools.k_q,pools.v_q,pools.k_scale,pools.v_scale,
                                q_idx,pooled,dead,attn};
    for (int i = 0; i < Sections; ++i)
        if (cudaMemcpyAsync(bytes.data()+l.offset[i],src[i],size_t(l.bytes[i]),cudaMemcpyDeviceToHost,stream) != cudaSuccess) {
            // Earlier copies may still own this pageable host vector on an
            // asynchronous backend. Drain before the early-return destructor.
            (void)cudaStreamSynchronize(stream);
            return fail("tensor copy failed");
        }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return fail("tensor synchronize failed");
    h.payload_bytes = l.total; h.payload_fnv64 = hash(bytes.data(),bytes.size());
    if (!content(h,l,bytes.data(),bytes.size())) return fail("invalid captured steps/IDs/scales/finite outputs");
    const std::string filename = "qsa_l"+std::to_string(layer)+"_p"+std::to_string(pos)+
        "_t"+std::to_string(tokens)+"_q"+std::to_string(h.queries)+".bin";
    const std::string path = std::string(dir)+"/"+filename;
    const int fd = ::openat(output_dir.fd,filename.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
    if (fd < 0) return fail("exclusive file creation failed");
    std::FILE* f = ::fdopen(fd,"wb");
    if (!f) {::close(fd); return fail("fdopen failed");}
    bool ok = std::fwrite(&h,1,sizeof h,f) == sizeof h &&
              std::fwrite(bytes.data(),1,bytes.size(),f) == bytes.size();
    if (ok) ok = std::fflush(f) == 0 && ::fchmod(fd,0644) == 0;
    const int closed = std::fclose(f);
    if (!ok || closed) return fail("write/flush/leaf-mode/close failed");
    done = true;
    std::fprintf(stderr,"QSA_CAPTURE layer=%lld device=%d pos=%lld source_T=%lld allocation_T=%lld queries=%llu batch=%llu "
        "scratch_bytes=%llu region_bytes=%llu scratch_offset=%llu available_tail_bytes=%llu payload_bytes=%llu file=%s\n",
        (long long)layer,device,(long long)pos,(long long)tokens,(long long)allocation_tokens,(unsigned long long)h.queries,
        (unsigned long long)h.source_batch,(unsigned long long)(h.source_scratch_floats*4),
        (unsigned long long)h.region_bytes,(unsigned long long)h.scratch_offset,
        (unsigned long long)(h.available_scratch_floats*4),(unsigned long long)h.payload_bytes,path.c_str());
    return true;
}
} // namespace strata::prefill::q4_qsa_diag
