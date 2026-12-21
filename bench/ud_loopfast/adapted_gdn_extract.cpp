// Read-only production loader; selected raw FP32 A and production-folded B.
#include "strata/core/loop_checkpoint.hpp"
#include <array>
#include <cstdint>
#include <cmath>
#include <bit>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace strata::core;
int main(int argc,char** argv) try {
    if(argc!=3) throw std::runtime_error("usage: adapted_gdn_extract CHECKPOINT OUT_DIR");
    const std::filesystem::path out=argv[2];
    if(!std::filesystem::is_directory(out) || !std::filesystem::is_empty(out))
        throw std::runtime_error("output must be a new empty directory");
    if(std::endian::native!=std::endian::little) throw std::runtime_error("little-endian fixture required");
    LoopCheckpoint ck;std::string err;
    if(!read_loop_checkpoint(argv[1],ck,err)) throw std::runtime_error(err);
    constexpr std::array<LoopTarget,5> targets{LoopTarget::GdnQkv,LoopTarget::GdnA,LoopTarget::GdnB,LoopTarget::GdnZ,LoopTarget::GdnOut};
    constexpr int outs[]{10240,48,48,6144,2560},ins[]{2560,2560,2560,2560,6144};
    const std::array<int,18> all{16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38};
    int written=0;
    for(int layer:all) {
        // Validate all18 production-loaded geometries even for the cached pair.
        for(int k=0;k<5;++k) {
            const auto& w=ck.loras.at(layer-LoopPlan::kStart).at(size_t(targets[k]));
            if(w.in!=ins[k] || w.out!=outs[k] || w.a.size()!=size_t(16*w.in) || w.b.size()!=size_t(16*w.out))
                throw std::runtime_error("unexpected original GDN geometry");
            for(float v:w.a)if(!std::isfinite(v))throw std::runtime_error("nonfinite A");
            for(float v:w.b)if(!std::isfinite(v))throw std::runtime_error("nonfinite B");
        }
        if(layer!=16 && layer!=38)continue;
        std::ofstream f(out/("L"+std::to_string(layer)+"-lora.bin"),std::ios::binary);
        auto u=[&](uint32_t n){f.write(reinterpret_cast<const char*>(&n),4);};
        f.write("LGDNv001",8);u(layer);u(5);
        for(int k=0;k<5;++k) {
            const auto& w=ck.loras.at(layer-LoopPlan::kStart).at(size_t(targets[k]));
            if(w.in!=ins[k] || w.out!=outs[k] || w.a.size()!=size_t(16*w.in) || w.b.size()!=size_t(16*w.out))
                throw std::runtime_error("unexpected selected GDN geometry");
            u(uint32_t(targets[k]));u(w.in);u(w.out);
            f.write(reinterpret_cast<const char*>(w.a.data()),std::streamsize(w.a.size()*4));
            f.write(reinterpret_cast<const char*>(w.b.data()),std::streamsize(w.b.size()*4));
        }
        if(!f) throw std::runtime_error("fixture write failed");
        ++written;
    }
    std::cout<<"{\"status\":\"EXTRACTED_WITH_PRODUCTION_LOADER\",\"all18_shapes_checked\":true,\"files\":"<<written<<"}\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}

