#pragma once
#include "strata/artifact/gguf_reader.hpp"
#include <string_view>
#include <variant>

namespace nemo::input {
using Shape = std::vector<uint64_t>;
using Type = strata::MetaType;

struct Mapping {
    const uint8_t* base;
    size_t size;
    explicit Mapping(const std::string& path) {
        static_assert(sizeof(size_t) >= 8, "Nemo requires a 64-bit address space");
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) throw std::runtime_error("cannot open GGUF: " + path);
        struct stat st{};
        if (::fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size < 24) {
            ::close(fd);
            throw std::runtime_error("invalid GGUF file: " + path);
        }
        size = st.st_size;
        void* p = ::mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
        ::close(fd);
        if (p == MAP_FAILED) throw std::runtime_error("GGUF mmap failed");
        base = static_cast<const uint8_t*>(p);
    }
    ~Mapping() { ::munmap(const_cast<uint8_t*>(base),size); }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
};

struct Header {
    const Mapping& file;
    size_t pos=0;
    const uint8_t* take(uint64_t n) {
        const auto limit=std::min<size_t>(file.size,128ULL<<20);
        if (n>limit-pos) throw std::runtime_error("truncated or oversized GGUF header");
        const auto* p=file.base+pos;
        pos+=n;
        return p;
    }
    template<class T> T read() {
        T v;
        std::memcpy(&v,take(sizeof v),sizeof v);
        return v;
    }
    std::string_view str() {
        const auto n=read<uint64_t>();
        return {reinterpret_cast<const char*>(take(n)),n};
    }
    static size_t scalar_size(Type type) {
        static constexpr size_t sizes[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
        auto i=static_cast<uint32_t>(type);
        if (i>=13 || !sizes[i]) throw std::runtime_error("invalid GGUF metadata type");
        return sizes[i];
    }
};

struct Tensor : strata::TensorInfo {
    const uint8_t* data=nullptr;
};
using Directory = std::map<std::string,Tensor>;

// The header may span multiple files. Never trust a count, offset or rank
// from one shard to bound reads from another.
struct Input {
    std::vector<std::unique_ptr<Mapping>> files;
    Directory tensors;
    std::vector<std::string_view> tokens;
    using Value=std::variant<uint64_t,float,std::string_view,std::vector<int32_t>>;
    std::map<std::string,Value> meta;
    template<class T> const T& get(const std::string& key) const {
        auto it=meta.find(key);
        if (it==meta.end() || !std::holds_alternative<T>(it->second))
            throw std::runtime_error("missing or invalid GGUF metadata: "+key);
        return std::get<T>(it->second);
    }
    uint64_t number(const std::string& key) const { return get<uint64_t>(key); }
    std::string_view text(const std::string& key) const { return get<std::string_view>(key); }

    explicit Input(const std::string& path) {
        auto paths=strata::gguf_split_paths(path);
        if (paths.size()>64) throw std::runtime_error("too many GGUF shards");
        for (size_t i=0;i<paths.size();++i) {
            files.emplace_back(std::make_unique<Mapping>(paths[i]));
            read_part(*files.back(),i,paths.size());
        }
        if ((paths.size()>1 || meta.count("split.tensors.count")) &&
            number("split.tensors.count")!=tensors.size()) throw std::runtime_error("wrong split tensor count");
    }

    void read_part(const Mapping& file, size_t index, size_t parts) {
        Header h{file};
        if (h.read<uint32_t>()!=0x46554747 || h.read<uint32_t>()!=3)
            throw std::runtime_error("expected GGUF v3");
        const auto n=h.read<uint64_t>(), count=h.read<uint64_t>();
        if (!n || n>4096 || n+tensors.size()>4096 || count>8192) throw std::runtime_error("invalid GGUF counts");
        std::map<std::string,Value> local;
        for (size_t i=0;i<count;++i) {
            auto k=h.str();
            if (k.empty() || k.size()>256 || k.find('\0')!=k.npos) throw std::runtime_error("invalid GGUF key");
            const std::string key(k);
            auto add=local.emplace(key,uint64_t(-1));
            if (!add.second) throw std::runtime_error("duplicate GGUF key: "+key);
            auto& v=add.first->second;
            auto type=h.read<Type>();
            if (type==Type::STRING) v=h.str();
            else if (type==Type::F32) v=h.read<float>();
            else if (type==Type::U32) v=uint64_t(h.read<uint32_t>());
            else if (type==Type::I32) v=uint64_t(h.read<int32_t>());
            else if (type==Type::U16) v=uint64_t(h.read<uint16_t>());
            else if (type==Type::BOOL) v=uint64_t(h.read<uint8_t>());
            else if (type==Type::ARRAY) {
                auto elt=h.read<Type>();
                auto size=h.read<uint64_t>();
                if (size>4000000) throw std::runtime_error("oversized GGUF array");
                if (elt==Type::STRING) {
                    bool vocab=key=="tokenizer.ggml.tokens";
                    if (vocab && (size!=262144 || index)) throw std::runtime_error("invalid vocabulary");
                    for (size_t j=0;j<size;++j) {
                        auto s=h.str();
                        if (vocab) tokens.push_back(s);
                    }
                } else if (key.rfind("nemochonk.",0)==0 && elt==Type::I32 && size<=64) {
                    std::vector<int32_t> x(size);
                    for (auto& a:x) a=h.read<int32_t>();
                    v=std::move(x);
                } else h.take(size*Header::scalar_size(elt));
            } else h.take(Header::scalar_size(type));
        }
        auto number_or=[&](const std::string& k,uint64_t fallback) {
            auto it=local.find(k);
            if (it==local.end()) return fallback;
            if (auto* u=std::get_if<uint64_t>(&it->second)) return *u;
            throw std::runtime_error("bad GGUF number: "+k);
        };
        if (number_or("split.no",parts==1?0:UINT64_MAX)!=index ||
            number_or("split.count",1)!=parts ||
            (index && number_or("split.tensors.count",0)!=number("split.tensors.count")))
            throw std::runtime_error("wrong shard index or set size");
        const size_t align=number_or("general.alignment",32);
        if (align<4 || align>65536 || (align&(align-1))) throw std::runtime_error("invalid GGUF alignment");
        if (!index) meta=std::move(local);
        std::vector<Tensor*> part;
        for (size_t i=0;i<n;++i) {
            auto name=h.str();
            if (name.empty() || name.size()>128 || name.find('\0')!=name.npos)
                throw std::runtime_error("invalid tensor name");
            auto added=tensors.try_emplace(std::string(name));
            if (!added.second) throw std::runtime_error("duplicate tensor: "+std::string(name));
            auto& t=added.first->second;
            t.name=name;
            auto rank=h.read<uint32_t>();
            if (!rank || rank>4) throw std::runtime_error("invalid tensor rank: "+t.name);
            for (size_t d=0;d<rank;++d) t.shape.push_back(h.read<uint64_t>());
            while (t.shape.size()>1 && t.shape.back()==1) t.shape.pop_back();
            t.type=h.read<uint32_t>();
            t.offset=h.read<uint64_t>();
            part.push_back(&t);
        }
        size_t start=(h.pos+align-1)&~(align-1);
        if (start>file.size) throw std::runtime_error("truncated GGUF directory");
        std::sort(part.begin(),part.end(),[](auto a,auto b){return a->offset<b->offset;});
        uint64_t next=0;
        for (auto* t:part) {
            const auto bytes=strata::tensor_payload_bytes(*t);
            if (!bytes || t->offset%align || t->offset<next || t->offset>file.size-start ||
                bytes>file.size-start-t->offset) throw std::runtime_error("invalid GGUF extent: "+t->name);
            t->data=file.base+start+t->offset;
            next=t->offset+bytes;
        }
    }
};
} // namespace nemo::input
