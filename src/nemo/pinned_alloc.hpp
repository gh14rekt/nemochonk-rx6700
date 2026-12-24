// Adapted for local text-only testing from 0FL01/GCNStrata D9 (4a228342).
template<typename T> struct PinnedAlloc {
    using value_type=T;
    PinnedAlloc()=default;
    template<typename U> PinnedAlloc(const PinnedAlloc<U>&) {}
    static std::mutex& lock() { static std::mutex m; return m; }
    static constexpr size_t capacity=8;
    struct Slot { T* ptr=nullptr; size_t count=0; };
    static auto& pool() { static std::array<Slot,capacity> slots{}; return slots; }
    T* allocate(size_t n) {
        {
            std::lock_guard<std::mutex> g(lock());
            for(auto& slot:pool()) if(slot.ptr && slot.count==n)
                return std::exchange(slot.ptr,nullptr);
        }
        void* q=nullptr;
        if(hipHostMalloc(&q,n*sizeof(T),hipHostMallocPortable)!=hipSuccess)
            throw std::bad_alloc();
        return static_cast<T*>(q);
    }
    void deallocate(T* q,size_t n) noexcept {
        {
            std::lock_guard<std::mutex> g(lock());
            for(auto& slot:pool()) if(!slot.ptr) { slot={q,n}; return; }
        }
        (void)hipHostFree(q);
    }
    // resize() default-initializes: no 31 MiB memset before the copy.
    template<typename U, typename... A> void construct(U* q, A&&... a) {
        if constexpr (sizeof...(A)==0) ::new(static_cast<void*>(q)) U;
        else ::new(static_cast<void*>(q)) U(std::forward<A>(a)...);
    }
    template<typename U> bool operator==(const PinnedAlloc<U>&) const { return true; }
    template<typename U> bool operator!=(const PinnedAlloc<U>&) const { return false; }
};
