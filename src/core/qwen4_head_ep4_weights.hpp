#pragma once
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace strata::core::head_ep4 {
struct Blob {std::string name;size_t bytes=0;std::vector<uint8_t> data;};
struct HostLayer {
    std::vector<Blob> blobs;
    kernels::NativeExpertLayout original{};
    bool qsa=false,phase=false;
    size_t bytes() const {size_t n=0;for(const auto& b:blobs)n+=(b.bytes+255)&~size_t(255);return n;}
};
class Model {
public:
    struct Ref {const GgufFile* file=nullptr;const TensorInfo* tensor=nullptr;size_t bytes=0;};
    Model(const std::string& pack,const std::vector<std::string>& shards);
    Ref tensor(const std::string&) const;
    HostLayer layer(int layer,int rank,bool materialize) const;
    std::vector<Blob> ple(bool materialize) const;
    std::vector<Blob> head(bool materialize) const;
    size_t embedding_row_bytes() const;
private:
    struct Native {int file,kind;uint64_t offset,bytes,k,m;};
    std::filesystem::path pack_;
    std::vector<std::unique_ptr<GgufFile>> files_;
    std::map<std::string,Ref> tensors_;
    std::map<std::string,Native> native_;
    Blob original(const std::string&,int k,int m,bool materialize,int type=-1) const;
    Blob packed(const std::string&,int k,int m,int kind,bool materialize) const;
};
}
