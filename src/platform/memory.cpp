// src/platform/memory.cpp - see include/strata/platform/memory.hpp.
#include "strata/platform/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <map>
#include <sys/mman.h>
#include <unistd.h>

namespace strata::platform {

LockResult lock_resident(void* p, uint64_t bytes) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
    if (mlock(p, bytes) != 0) { r.note = "mlock failed (raise ulimit -l)"; return r; }
    r.ok = true;
    r.locked_bytes = bytes;
    r.note = "mlock";
    return r;
}

LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions) {
    LockResult r;
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        if (mlock(g.first, g.second) != 0) { r.note = "mlock failed (raise ulimit -l)"; r.ok = r.locked_bytes > 0; return r; }
        r.locked_bytes += g.second;
    }
    r.ok = r.locked_bytes > 0;
    r.note = r.ok ? "mlock of " + std::to_string(regions.size()) + " regions" : "nothing to lock";
    return r;
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p != nullptr && bytes != 0) munlock(p, bytes);
}

uint64_t lock_gpu_shared_mappings() {
    // leaked on purpose: the scan thread is detached and may run while static objects are destroyed at exit
    static std::mutex& mu = *new std::mutex;
    // shared mappings already locked, by start and inode: a buffer freed and made again at the same address is a new
    // shmem object (a new inode) and is locked again
    // Keep only successfully locked VMAs from the last complete scan; unmapping already unlocks them.
    // The epoch avoids allocating new tracking nodes on ordinary scans of unchanged mappings.
    using Locked = std::map<std::pair<uintptr_t, unsigned long>, uint64_t>;
    static Locked& done = *new Locked;
    static uint64_t epoch = 0;
    const std::lock_guard<std::mutex> lock(mu);
    std::FILE* f = std::fopen("/proc/self/maps", "r");
    if (f == nullptr) return 0;
    uint64_t newly = 0;
    int failed = 0;
    ++epoch;
    // getline keeps a long pathname in one record. Only evict on a complete, well-formed procfs snapshot.
    char* line = nullptr;
    size_t cap = 0;
    ssize_t n;
    bool complete = true, saw_vma = false;
    while ((n = ::getline(&line, &cap, f)) > 0) {
        unsigned long a = 0, e = 0, off = 0, inode = 0;
        char perms[8] = {0}, dev[16] = {0};
        if (line[n - 1] != '\n' ||
            std::sscanf(line, "%lx-%lx %7s %lx %15s %lu", &a, &e, perms, &off, dev, &inode) != 6 || e <= a) {
            complete = false;
            continue;
        }
        saw_vma = true;
        if (std::strcmp(perms, "rw-s") != 0 || std::strstr(line, " /dev/zero (deleted)") == nullptr) continue;
        const auto [it, inserted] = done.try_emplace({(uintptr_t) a, inode}, epoch);
        if (!inserted) {
            it->second = epoch;
            continue;
        }
        // MLOCK_ONFAULT: the pages the GPU maps are resident already; nothing else is touched
        if (mlock2((void*) a, (size_t) (e - a), MLOCK_ONFAULT) != 0 && mlock((void*) a, (size_t) (e - a)) != 0) {
            done.erase(it);
            ++failed;
            continue;
        }
        newly += e - a;
    }
    if (complete && saw_vma && std::feof(f) && !std::ferror(f)) {
        for (auto it = done.begin(); it != done.end();) {
            if (it->second != epoch) it = done.erase(it);
            else ++it;
        }
    }
    std::free(line);
    std::fclose(f);
    static bool said = false;
    if (failed > 0 && !said) {
        std::fprintf(stderr, "strata: mlock of %d GPU-mapped host buffers failed (raise ulimit -l): a moved page stops the GPUs (#267)\n", failed);
        said = true;
    }
    return newly;
}

bool gpu_shared_memory_budget(const void*, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    why = "DXGI is Windows-only";
    return false;
}

uint64_t total_physical_memory() {
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? (uint64_t) pages * (uint64_t) page : 0;
}

namespace {
constexpr uint64_t kAdviseStep = 128ull << 10;
}

bool read_ahead_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_READ_AHEAD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

void advise_willneed(const void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0 || !read_ahead_enabled()) return;
    const long ps = sysconf(_SC_PAGE_SIZE);
    const uintptr_t pg = ps > 0 ? (uintptr_t) ps : 4096, end = (uintptr_t) p + bytes;
    for (uintptr_t a = (uintptr_t) p & ~(pg - 1); a < end; a += kAdviseStep)
        (void) madvise((void*) a, (size_t) std::min<uintptr_t>(kAdviseStep, end - a), MADV_WILLNEED);
}

void advise_willneed(int fd, uint64_t offset, uint64_t bytes) {
    if (fd < 0 || !read_ahead_enabled()) return;
    for (uint64_t at = 0; at < bytes; at += kAdviseStep)
#if defined(__APPLE__)   // macOS: F_RDADVISE is the read-ahead hint
    {
        radvisory ra{(off_t) (offset + at), (int) std::min(kAdviseStep, bytes - at)};
        (void) fcntl(fd, F_RDADVISE, &ra);
    }
#else
        (void) posix_fadvise(fd, (off_t) (offset + at), (off_t) std::min(kAdviseStep, bytes - at), POSIX_FADV_WILLNEED);
#endif
}

ProcIo proc_io_sample() {
    ProcIo r;
    if (std::FILE* f = std::fopen("/proc/self/io", "r")) {
        char key[64];
        unsigned long long v;
        while (std::fscanf(f, "%63[^:]: %llu\n", key, &v) == 2)
            if (std::strcmp(key, "read_bytes") == 0) { r.read_bytes = v; r.valid = true; }
        std::fclose(f);
    }
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        if (const char* p = std::strrchr(buf, ')')) {   // fields after the command: state ppid ... minflt cminflt majflt
            unsigned long long minflt = 0, cminflt = 0, majflt = 0;
            if (std::sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %llu %llu %llu", &minflt, &cminflt, &majflt) == 3)
                r.major_faults = majflt;
        }
    }
    return r;
}

}  // namespace strata::platform
