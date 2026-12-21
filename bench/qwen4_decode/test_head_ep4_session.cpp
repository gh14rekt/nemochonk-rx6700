#include "strata/core/qwen4_head_ep4_session.hpp"
#include <filesystem>
#include <cstdio>
#include <stdexcept>
namespace C=strata::core;
namespace S=C::head_ep4_session;
void check(bool v,const std::string& e){if(!v)throw std::runtime_error(e);}
int main(int argc,char** argv){try{
    check(argc==2,"provide an unused private round-trip file");const std::string path=argv[1];check(!std::filesystem::exists(path),"round-trip path already exists");
    struct Remove {std::string p;~Remove(){std::error_code e;std::filesystem::remove(p,e);}} remove{path};
    C::SavedConversation image;image.geometry=S::geometry;image.layer_hi=40;image.cvec=false;image.live.ids={1,2,3};
    const std::array<std::vector<uint8_t>*,5> arrays={&image.live.gdn,&image.live.ple,&image.live.tails,&image.live.dead,&image.live.block_pos};
    for(size_t i=0;i<5;++i)arrays[i]->resize(S::state_bytes[i]);
    for(int j=0;j<20;++j){C::ConversationKv k;k.format=strata::kernels::kKvInt8;k.cells=3;k.heads=1;k.head_dim=256;k.page_size=4;k.pooled_rows=1;k.idx_dim=128;
        const std::array<C::ConversationBuffer*,5> buffers={&k.k,&k.v,&k.k_scale,&k.v_scale,&k.pooled};const auto sizes=S::kv_bytes(3);
        for(size_t i=0;i<5;++i)buffers[i]->resize(size_t(sizes[i]));
        k.k.visit(0,k.k.size(),[&](uint8_t* p,size_t n,size_t at){for(size_t i=0;i<n;++i)p[i]=uint8_t(j+at+i);return true;});
        image.kv.push_back(std::move(k));}
    std::string e;check(S::validate(image,350000,e),e);size_t rejected=0;
    auto bad=[&]{check(!S::validate(image,350000,e),"corrupt image admitted");++rejected;};
    image.geometry[4]=1;bad();image.geometry=S::geometry;
    image.layer_hi=39;bad();image.layer_hi=40;
    image.cvec=true;bad();image.cvec=false;
    image.live.ids[1]=248320;bad();image.live.ids[1]=2;
    image.live.gdn.pop_back();bad();image.live.gdn.push_back(0);
    image.live.gdn[2]=0x80;image.live.gdn[3]=0x7f;bad();image.live.gdn[2]=image.live.gdn[3]=0;
    image.live.block_pos[0]=4;bad();image.live.block_pos[0]=0;
    image.kv[19].heads=2;bad();image.kv[19].heads=1;
    image.kv[19].k.pop_back();bad();image.kv[19].k.resize(768);
    image.kv[3].k_scale.visit(0,2,[](uint8_t* p,size_t,size_t){p[1]=0x7c;return true;});bad();
    image.kv[3].k_scale.visit(0,2,[](uint8_t* p,size_t,size_t){p[1]=0;return true;});
    check(S::validate(image,350000,e),e);
    const C::SessionFileIdentity id{0x1234,0x5678};size_t bytes=0;C::SessionStatus status;
    check(C::session_file_write(path,image,id,bytes,e,{},&status),e);check(status.published,"session not published");
    auto limits=S::limits(350000);C::SavedConversation restored;size_t read=0;
    check(!C::session_file_read(path,{id.model,id.config+1},restored,read,e,limits,&status)&&status.error==C::SessionError::invalid&&restored.kv.empty(),"foreign identity not refused before payload");
    check(C::session_file_read(path,id,restored,read,e,limits,&status),e);check(read==bytes&&S::validate(restored,350000,e),e);
    check(restored.live.ids==image.live.ids&&restored.live.gdn==image.live.gdn&&restored.live.ple==image.live.ple,"canonical round-trip mismatch");
    for(int i=0;i<20;++i)check(restored.kv[size_t(i)].k==image.kv[size_t(i)].k&&restored.kv[size_t(i)].pooled==image.kv[size_t(i)].pooled,"owned KV round-trip mismatch");
    std::printf("HEAD_EP4_SESSION_CPU_PASS rejected=%zu owners=20 bytes=%zu numeric_format=%d\n",rejected,bytes,strata::kernels::kKvInt8);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
