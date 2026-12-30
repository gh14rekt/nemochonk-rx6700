// The draft device owns the complete MTP layer and the append-only MTP KV.
// Share GPU 3's read-only head. Dedicated input/output storage and a
// separate stream allow the target to reach GPU 3 before prediction ends.
// Its stage scratch is borrowed during *prefill*
// only. Single-token draft uses private buffers on an independent stream.
__global__ void unpack_rows(const QBlock* packed, float* x) {
    int i=blockIdx.x*256+threadIdx.x;
    x[i]=__half2float(packed[i/32].d)*packed[i/32].q[i%32];
}
struct Lookahead {
    Stage &owner, &last;
    SplitHead* split;
    DraftHead* draft_head;
    top_detail::Best* top_buffer=nullptr;
    int winner=-1;
    float *head_input;
    std::array<float,width> handoff;
    hipStream_t projection{};
    Layer layer;
    MTP mtp;
    const QBlock* table;
    static constexpr int blocks=width/32;
    std::vector<QBlock> rows;
    QBlock* encoded;
    float *h,*e,*logits;
    std::vector<float> scores;
    hipStream_t stream{};
    uint64_t attempts=0,accepted=0;
    int window=0,hits=0,cooldown=0;
    Lookahead(Model& model,int ctx,Stage& stage,Stage& tail,SplitHead* head,DraftHead* own=nullptr):owner(stage),last(tail),split(head),draft_head(own),layer(model,"mtp.",ctx,stage.scratch),
        mtp(layer),
        table(static_cast<const QBlock*>(model.data("token_embd.weight"))),
        rows(tile_rows*blocks),scores(vocab) {
        // Unlike the device-resident target, the draft gathers one GGUF
        // embedding per input ID on the host. Lock only this tensor; the
        // Model mapping outlives all streams and munmap releases the lock.
        if (std::getenv("NEMO_LOCK_EMBED") && ::mlock(table,model.bytes("token_embd.weight")))
            throw std::runtime_error("Nemo: cannot lock MTP embedding table");
        encoded=static_cast<QBlock*>(layer.reserve(rows.size()*sizeof(QBlock)));
        h=layer.alloc(tile_rows*width); e=layer.alloc(tile_rows*width);
        HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        if (q8i::enabled) q8i::workspace(stream);
        prefill_buffers(stream);
        size_t free,total;
        HIP_OK(hipMemGetInfo(&free,&total));
        std::cerr<<"mtp_gpu="<<owner.device<<" free_mib="<<(free>>20)<<'\n';
        if (split) return;
        last.select();
        if (top_detail::enabled)
            top_buffer=static_cast<top_detail::Best*>(last.global.reserve((vocab/256+1)*sizeof(top_detail::Best)));
        head_input=last.global.alloc(width);
        logits=last.global.alloc(vocab);
        HIP_OK(hipStreamCreateWithFlags(&projection,hipStreamNonBlocking));
    }
    ~Lookahead() {
        (void)hipSetDevice(last.device);
        if (projection) (void)hipStreamDestroy(projection);
        (void)hipSetDevice(owner.device);
        (void)hipStreamDestroy(stream);
        std::cerr<<"mtp_verified="<<attempts<<" accepted="<<accepted<<'\n';
    }
    void reset_policy() { window=hits=cooldown=0; }
    // Cooldown pauses drafting when the miss path costs more than plain
    // decode. With three tokens in flight a restart (~9.7 ms) is no dearer
    // than a non-speculative step (~10.3 ms): the session turns it off.
    bool backoff=true;
    void observe(bool hit) {
        ++attempts; accepted+=hit; hits+=hit;
        if (!backoff) return;
        if (++window==16) {
            if (hits<6) cooldown=64;
            hits=window=0;
        }
    }
    bool enabled() {
        if (!cooldown) return true;
        --cooldown;
        return false;
    }
    void prepare(const float* hidden,const int* ids,int n) {
        owner.select();
        for (int i=0;i<n;++i) std::copy_n(table+size_t(ids[i])*blocks,blocks,rows.data()+i*blocks);
        HIP_OK(hipMemcpyAsync(encoded,rows.data(),n*blocks*sizeof(QBlock),hipMemcpyHostToDevice,stream));
        HIP_OK(hipMemcpyAsync(h,hidden,n*width*4,hipMemcpyHostToDevice,stream));
        unpack_rows<<<n*width/256,256,0,stream>>>(encoded,e);
    }
    void project(int pos) {
        HIP_OK(hipGetLastError());
        if (draft_head) {
            winner=draft_head->project(mtp.x,stream);
            owner.select();
            return;
        }
        if (split) {
            winner=split->project(mtp.x,stream);
            owner.select();
            return;
        }
        HIP_OK(hipMemcpyAsync(handoff.data(),mtp.x,width*4,hipMemcpyDeviceToHost,stream));
        HIP_OK(hipStreamSynchronize(stream));
        last.select();
        HIP_OK(hipMemcpyAsync(head_input,handoff.data(),width*4,hipMemcpyHostToDevice,projection));
        q8(last.head,head_input,logits,width,vocab,projection);
        HIP_OK(hipGetLastError());
        dump(pos+1,"mtp",-1,logits,vocab,projection);
        if (!trace && top_buffer) winner=top_detail::argmax(logits,top_buffer,projection);
        else HIP_OK(hipMemcpyAsync(scores.data(),logits,vocab*4,hipMemcpyDeviceToHost,projection));
        HIP_OK(hipStreamSynchronize(projection));
        owner.select();
    }
    void append(const float* hidden,const int* ids,int pos,int n) {
        prepare(hidden,ids,n);
        if (trace) {
            for (int i=0;i<n;++i) {
                mtp.step(h+i*width,e+i*width,pos+i,true,stream);
                project(pos+i);
            }
        } else mtp.append_batch(h,e,pos,n,stream);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(stream));
    }
    // Pipelined drafting: step() on a target hidden, chain() on the MTP head
    // input itself (row pos pairs the estimated hidden[pos] with token pos+1),
    // pick() projects the last step. predict() = step() + pick().
    void step(const float* hidden,int id,int pos) {
        prepare(hidden,&id,1);
        mtp.step(h,e,pos,true,stream);
    }
    void chain(int id,int pos) {
        owner.select();
        HIP_OK(hipMemcpyAsync(h,mtp.x,width*4,hipMemcpyDeviceToDevice,stream));
        std::copy_n(table+size_t(id)*blocks,blocks,rows.data());
        HIP_OK(hipMemcpyAsync(encoded,rows.data(),blocks*sizeof(QBlock),hipMemcpyHostToDevice,stream));
        unpack_rows<<<width/256,256,0,stream>>>(encoded,e);
        mtp.step(h,e,pos,true,stream);
    }
    int pick(int pos) {
        project(pos);
        if (split || draft_head || (!trace && top_buffer)) return winner;
        for (float f:scores) if (!std::isfinite(f)) throw std::runtime_error("nonfinite draft logits");
        return int(std::max_element(scores.begin(),scores.end())-scores.begin());
    }
    int predict(const float* hidden,int id,int pos) {
        prepare(hidden,&id,1);
        mtp.step(h,e,pos,true,stream);
        project(pos);
        if (split || draft_head || (!trace && top_buffer)) return winner;
        for (float f:scores) if (!std::isfinite(f)) throw std::runtime_error("nonfinite draft logits");
        return int(std::max_element(scores.begin(),scores.end())-scores.begin());
    }
};
