// Included inside strata::core after the private runtime owns all four ranks.
namespace {
bool ep4_session_ram(uint64_t bytes,uint64_t reserve,std::string& why){
    if(conversation_memory_admit(available_host_bytes(),bytes,reserve))return true;
    why="head EP4 session: insufficient known host memory above reserve";return false;
}
__global__ void ep4_restore_frontier(K::Qwen4EP4QsaFrontier* f,K::Qwen4EP4QsaControl* c,int position){
    if(threadIdx.x||blockIdx.x)return;
    if(!f->generation||f->pending_owner||c->pending){c->status=1;return;}
    f->position=position; // retain fresh reset generation and monotone serial
}
}

SessionFileIdentity Qwen4HeadEp4Runtime::Impl::session_identity(const Qwen4HeadEp4SessionOptions& o){
    SessionFileIdentity id;std::vector<SessionModelFile> files;
    for(size_t i=0;i<options.shards.size();++i)files.push_back({"original shard "+std::to_string(i),options.shards[i],false});
    files.push_back({"native pack index",options.pack+"/index.txt",false});
    files.push_back({"native dense",options.pack+"/dense.bin",false});
    files.push_back({"native optional extra",options.pack+"/extra.bin",true});
    files.push_back({"original PLE",options.ple_shard,false});
    std::string e;auto beat=[&]{if(o.phase)o.phase("fingerprint",2u<<20);};beat();
    need(session_model_fingerprint(files,id.model,e,beat),e);
    SessionConfig c;c.engine_version=STRATA_VERSION;c.backend="cuda";c.kv="int8";
    c.max_context=options.max_context;c.kv_resident=options.max_context;
    c.rope={int64_t(rope.type),rope.freq_base,rope.factor,rope.freq_scale(),rope.orig_ctx,
            rope.ext_factor,rope.attn_factor,rope.beta_fast,rope.beta_slow};
    c.switches={{qwen4_head_ep4_math(options.gdn_profile),1},{head_ep4_session::kLayout,1},
        {"original_dense_q8_head",1},{"rank_tree_01_23",1},{"qsa_fixed_g8",1},
        {"prompt_a4_per32",1},{"verifier_a4_per16",1},{"deferred_all40_commit",1}};
    id.config=session_config_fingerprint(c);return id;
}

std::vector<int32_t> Qwen4HeadEp4Runtime::accepted_tokens()const{
    std::lock_guard<std::mutex> lock(p_->api);return p_->tokens;
}
bool Qwen4HeadEp4Runtime::usable()const{
    std::lock_guard<std::mutex> lock(p_->api);return p_->initialized&&!p_->failed&&!p_->cancelled.load();
}

bool Qwen4HeadEp4Runtime::save_session(const std::string& path,size_t& bytes,SessionStatus& status,
                                      std::string& e,const Qwen4HeadEp4SessionOptions& o){
    std::lock_guard<std::mutex> lock(p_->api);status={};bytes=0;bool reading_device=false;
    try{
        need(p_->initialized&&!p_->failed&&!p_->cancelled.load()&&!p_->pending&&p_->pos>0,"SAVE requires a healthy consumed nonempty prefix");
        need(!path.empty(),"SAVE requires a path");
        if(!p_->drain()){p_->failed=true;throw std::runtime_error("head EP4 session: SAVE common join failed");}
        const auto id=p_->session_identity(o);SessionSaveLive live;live.tokens=p_->tokens.size();live.kv_layers=20;
        for(auto n:head_ep4_session::state_bytes)live.state_bytes+=n;
        if(!ep4_session_ram(session_save_peak_bytes(nullptr,live),o.memory_reserve_bytes,e)){status.error=SessionError::memory;return false;}
        if(o.phase)o.phase("capture",live.state_bytes);
        SavedConversation meta;meta.geometry=head_ep4_session::geometry;meta.layer_lo=0;meta.layer_hi=40;meta.cvec=false;meta.live.ids=p_->tokens;
        const std::array<std::vector<uint8_t>*,5> state={&meta.live.gdn,&meta.live.ple,&meta.live.tails,&meta.live.dead,&meta.live.block_pos};
        for(size_t i=0;i<state.size();++i)state[i]->reserve(head_ep4_session::state_bytes[i]);
        std::vector<SessionKvSource> kv;kv.reserve(20);
        auto append=[&](std::vector<uint8_t>& to,const void* from,size_t n){size_t at=to.size();to.resize(at+n);reading_device=true;
            ck(cudaMemcpy(to.data()+at,from,n,cudaMemcpyDeviceToHost),"SAVE canonical readback");reading_device=false;};
        std::string transfer_error;
        for(int d=0;d<4;++d){device(d);const auto& r=*p_->rank[d];append(meta.live.ple,r.history,size_t(Hist)*D*4);
            for(const auto& a:r.layer){if(!a.is_qsa){append(meta.live.gdn,a.state_arena,L::state_words*4);continue;}
                if(!L::qsa_active(d))continue;const auto& s=a.qsa_state;
                K::Qwen4EP4QsaFrontier f{};reading_device=true;ck(cudaMemcpy(&f,s.frontier,sizeof f,cudaMemcpyDeviceToHost),"SAVE frontier");reading_device=false;
                need(f.position==p_->pos&&f.pending_owner==0,"SAVE canonical QSA frontier");
                append(meta.live.tails,s.tail,3*128*4);append(meta.live.dead,s.dead,128*4);append(meta.live.block_pos,s.block_pos,4);
                const std::array<const uint8_t*,5> ptr={reinterpret_cast<const uint8_t*>(s.k),reinterpret_cast<const uint8_t*>(s.v),
                    reinterpret_cast<const uint8_t*>(s.k_scale),reinterpret_cast<const uint8_t*>(s.v_scale),reinterpret_cast<const uint8_t*>(s.pooled)};
                SessionKvSource v;v.format=K::kKvInt8;v.cells=p_->pos;v.heads=1;v.head_dim=256;v.page_size=4;v.pooled_rows=p_->pos/4+1;v.idx_dim=128;
                const auto ext=head_ep4_session::kv_bytes(p_->pos);for(size_t i=0;i<5;++i)v.sizes[i]=size_t(ext[i]);
                v.read=[&,d,ptr,ext](size_t part,size_t off,void* dst,size_t n){
                    if(part>=5||off>ext[part]||n>ext[part]-off){transfer_error="SAVE KV read extent";return false;}
                    const auto a=cudaSetDevice(d);const auto b=a==cudaSuccess?cudaMemcpy(dst,ptr[part]+off,n,cudaMemcpyDeviceToHost):a;
                    if(b!=cudaSuccess){p_->failed=true;p_->cancel();transfer_error=std::string("SAVE device read: ")+cudaGetErrorString(b);return false;}return true;
                };
                v.error=[&]{return transfer_error;};kv.push_back(std::move(v));
            }
        }
        need(kv.size()==20,"SAVE owner directory");for(size_t i=0;i<5;++i)need(state[i]->size()==head_ep4_session::state_bytes[i],"SAVE canonical layout closure");
        SessionWriteOptions write;write.min_free_bytes=o.disk_reserve_bytes;write.progress=o.progress;write.phase=o.phase;
        return session_file_write(path,meta,kv,id,bytes,e,write,&status);
    }catch(const std::bad_alloc&){status.error=SessionError::memory;e="head EP4 session: SAVE allocation failed";return false;}
    catch(const std::exception& x){if(reading_device){p_->failed=true;p_->cancel();}status.error=reading_device||p_->failed?SessionError::io:SessionError::invalid;e=x.what();return false;}
}

bool Qwen4HeadEp4Runtime::restore_session(const std::string& path,size_t& bytes,SessionStatus& status,
                                         bool& touched,std::string& e,const Qwen4HeadEp4SessionOptions& o){
    std::lock_guard<std::mutex> lock(p_->api);status={};bytes=0;touched=false;
    try{
        need(p_->initialized&&!p_->failed&&!p_->cancelled.load()&&!p_->pending,"RESTORE requires a healthy consumed prefix");
        need(!path.empty(),"RESTORE requires a path");const auto id=p_->session_identity(o);
        auto limits=head_ep4_session::limits(p_->options.max_context);limits.progress=o.progress;
        limits.admit=[&](uint64_t n,std::string& why){return ep4_session_ram(n,o.memory_reserve_bytes,why);};
        SavedConversation image;if(!session_file_read(path,id,image,bytes,e,limits,&status))return false;
        if(o.phase)o.phase("validate",bytes);
        if(!head_ep4_session::validate(image,p_->options.max_context,e)){status.error=SessionError::invalid;return false;}
        // No device or live-state mutation has happened before this line.
        need(!p_->cancelled.load(),"RESTORE cancelled before device transfer");
        if(!p_->drain()){p_->failed=true;p_->cancel();throw std::runtime_error("head EP4 session: RESTORE prerequisite common join failed");}
        const int32_t count=int32_t(image.live.ids.size());auto restored_tokens=std::move(image.live.ids);
        if(o.phase)o.phase("transfer",bytes);
        touched=true;p_->commit_started=true;p_->reset();p_->commit_started=true;
        std::array<size_t,5> offset{};size_t qi=0;
        auto upload=[&](void* dst,const std::vector<uint8_t>& from,size_t n,size_t slot,cudaStream_t stream){
            need(offset[slot]<=from.size()&&n<=from.size()-offset[slot],"RESTORE canonical transfer extent");
            ck(cudaMemcpyAsync(dst,from.data()+offset[slot],n,cudaMemcpyHostToDevice,stream),"RESTORE canonical transfer");offset[slot]+=n;};
        for(int d=0;d<4;++d){device(d);auto& r=*p_->rank[d];upload(r.history,image.live.ple,size_t(Hist)*D*4,1,r.stream);
            for(auto& a:r.layer){if(!a.is_qsa){upload(a.state_arena,image.live.gdn,L::state_words*4,0,r.stream);continue;}
                if(!L::qsa_active(d))continue;auto& s=a.qsa_state;const auto& k=image.kv[qi++];
                upload(s.tail,image.live.tails,3*128*4,2,r.stream);upload(s.dead,image.live.dead,128*4,3,r.stream);upload(s.block_pos,image.live.block_pos,4,4,r.stream);
                const std::array<const ConversationBuffer*,5> part={&k.k,&k.v,&k.k_scale,&k.v_scale,&k.pooled};
                const std::array<uint8_t*,5> ptr={reinterpret_cast<uint8_t*>(s.k),reinterpret_cast<uint8_t*>(s.v),
                    reinterpret_cast<uint8_t*>(s.k_scale),reinterpret_cast<uint8_t*>(s.v_scale),reinterpret_cast<uint8_t*>(s.pooled)};
                for(size_t i=0;i<5;++i)need(part[i]->visit(0,part[i]->size(),[&](const uint8_t* p,size_t n,size_t at){
                    ck(cudaMemcpyAsync(ptr[i]+at,p,n,cudaMemcpyHostToDevice,r.stream),"RESTORE logical QSA prefix");return true;}),"RESTORE segmented transfer extent");
                ep4_restore_frontier<<<1,1,0,r.stream>>>(s.frontier,a.qs.control,count);
            }
            ck(cudaMemcpyAsync(r.ws.expected_pos,&count,4,cudaMemcpyHostToDevice,r.stream),"RESTORE expected frontier");
            status_after_commit<<<1,64,0,r.stream>>>(r.ws.commit_views,r.ws.expected_pos,r.ws.status);
        }
        need(qi==20&&offset==head_ep4_session::state_bytes,"RESTORE full owner transfer closure");
        need(p_->drain(),"RESTORE common transfer join");p_->check_commit_status();
        need(!p_->cancelled.load(),"RESTORE cancelled during device transfer");
        p_->tokens=std::move(restored_tokens);p_->pos=count;p_->accepted=0;p_->head_rows=0;p_->commit_started=false;e.clear();return true;
    }catch(const std::bad_alloc&){status.error=SessionError::memory;e="head EP4 session: RESTORE allocation failed";}
    catch(const std::exception& x){status.error=touched||p_->failed?SessionError::io:SessionError::invalid;e=x.what();}
    if(touched){p_->failed=true;p_->commit_started=true;p_->cancel();(void)p_->drain();}return false;
}
