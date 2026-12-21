#!/usr/bin/env python3
"""Host admission/oracle/failure tests. Mock memcpy is NOT a GPU parity test."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "bench/qwen4_frontier/pattn_probe.cpp"
MASK = (1 << 64) - 1

MOCK_CUDA = r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
using cudaError_t=int;
constexpr int cudaSuccess=0,cudaMemcpyDeviceToHost=1,cudaMemcpyHostToDevice=2,cudaStreamNonBlocking=1;
using cudaStream_t=void*;
struct MockEvent { std::chrono::steady_clock::time_point t; };
using cudaEvent_t=MockEvent*;
struct cudaDeviceProp { char gcnArchName[32]="gfx906"; int warpSize=64,multiProcessorCount=60; };
inline int mock_async=0,mock_sync=0;
inline bool fault(const char* f) {const char* s=std::getenv("PATTN_MOCK_FAULT");return s&&std::strcmp(s,f)==0;}
inline const char* cudaGetErrorString(int) {return "mock failure";}
inline int cudaGetDeviceCount(int* n) {*n=fault("no_device")?0:1;return 0;}
inline int cudaSetDevice(int) {return 0;}
inline int cudaGetDeviceProperties(cudaDeviceProp* p,int) {*p=cudaDeviceProp{};return 0;}
inline int cudaStreamCreateWithFlags(void** p,int) {*p=reinterpret_cast<void*>(1);return 0;}
inline int cudaStreamSynchronize(void*) {++mock_sync;return 0;}
inline int cudaStreamDestroy(void*) {return 0;}
inline int cudaMalloc(void** p,size_t n) {return posix_memalign(p,256,n);}
inline int cudaFree(void* p) {std::free(p);return 0;}
inline int cudaMemset(void* p,int v,size_t n) {std::memset(p,v,n);return 0;}
inline int cudaMemsetAsync(void* p,int v,size_t n,void*) {return cudaMemset(p,v,n);}
inline int cudaMemcpy(void* d,const void* s,size_t n,int) {std::memcpy(d,s,n);return 0;}
inline int cudaMemcpyAsync(void* d,const void* s,size_t n,int k,void*) {
    if (++mock_async==5&&fault("copy_failure")) return 1;
    return cudaMemcpy(d,s,n,k);
}
inline int cudaEventCreate(MockEvent** p) {*p=new MockEvent;return 0;}
inline int cudaEventDestroy(MockEvent* p) {delete p;return 0;}
inline int cudaEventRecord(MockEvent* p,void*) {p->t=std::chrono::steady_clock::now();return 0;}
inline int cudaEventSynchronize(MockEvent*) {return 0;}
inline int cudaEventElapsedTime(float* ms,MockEvent* a,MockEvent* b) {
    *ms=float(std::chrono::duration<double,std::milli>(b->t-a->t).count());return 0;
}
"""

MOCK_KERNELS = r"""
#include "strata/kernels/qsa_pattn.hpp"
#include <cuda_runtime.h>
namespace strata::kernels {
static bool produce(const float* q,const QsaAttnPools& p,float* scratch,uint64_t nf,float* out,int64_t n) {
    if (fault("dispatch")) return false;
    if (fault("skip")) return true;
    const size_t bytes=size_t(n)*4096*4;
    std::memcpy(out,q,bytes-(fault("partial")?4:0));
    if (fault("bit")) {uint32_t b;std::memcpy(&b,out,4);b^=1;std::memcpy(out,&b,4);}
    if (fault("tail")) out[n*4096]=0;
    if (fault("prefix")) out[-1]=0;
    if (fault("scratch")) scratch[nf]=0;
    if (fault("input")) const_cast<int8_t*>(p.k_q)[0]=127;
    return true;
}
bool qsa_pattn_batch(const float* q,const QsaAttnPools& p,const int32_t*,const int32_t*,int64_t,const QsaShapes&,
                    float* scratch,uint64_t nf,float* out,int64_t n,void*,QsaPattnLaunchReceipt*) {return produce(q,p,scratch,nf,out,n);}
bool qsa_pattn_diagnostic_part(const float* q,const QsaAttnPools& p,const int32_t*,const int32_t*,int64_t,
                             const QsaShapes&,float* scratch,uint64_t nf,float* out,int64_t n,int part,void*) {
    if (!part) return true;
    if (!produce(q,p,scratch,nf,out,n)) return false;
    if (fault("parts")) out[0]=2;
    return true;
}
}
"""

CAPTURE_MAIN = r"""
#include "src/prefill/q4_qsa_capture.hpp"
#include <fstream>
#include <iostream>
namespace f=strata::prefill::q4_qsa_diag;
int main(int argc,char** argv) {
    if(argc!=3)return 3;
    f::Header h;f::Layout l;
    std::ifstream in(argv[1],std::ios::binary);
    in.read(reinterpret_cast<char*>(&h),sizeof h);
    if(!f::layout(h,l))return 4;
    std::vector<uint8_t> p(size_t(l.total));
    in.read(reinterpret_cast<char*>(p.data()),std::streamsize(p.size()));
    if(!f::content(h,l,p.data(),p.size()))return 5;
    auto ptr=[&](f::Section x){return p.data()+l.offset[x];};
    strata::kernels::QsaAttnPools pools;
    pools.page_table=reinterpret_cast<int32_t*>(ptr(f::PageTable));
    pools.k_q=reinterpret_cast<int8_t*>(ptr(f::KCodes));pools.v_q=reinterpret_cast<int8_t*>(ptr(f::VCodes));
    pools.k_scale=reinterpret_cast<uint16_t*>(ptr(f::KScales));pools.v_scale=reinterpret_cast<uint16_t*>(ptr(f::VScales));
    const uintptr_t arena=0x100000;
    std::string err;
    const bool on=std::strcmp(argv[2],"off")!=0;
    auto call=[&] {
      return f::capture(reinterpret_cast<float*>(ptr(f::Query)),pools,
        reinterpret_cast<int32_t*>(ptr(f::Ids)),reinterpret_cast<int32_t*>(ptr(f::Steps)),
        reinterpret_cast<float*>(ptr(f::IndexQuery)),reinterpret_cast<float*>(ptr(f::IndexPooled)),
        reinterpret_cast<float*>(ptr(f::IndexDead)),reinterpret_cast<float*>(ptr(f::Attention)),
        strata::kernels::qsa_real_shapes(),int64_t(h.source_tokens),int64_t(h.allocation_tokens),int64_t(h.position),3,0,350000,87500,87502,
        h.source_scratch_floats,reinterpret_cast<float*>(arena+h.scratch_offset),
        reinterpret_cast<void*>(arena),h.region_bytes,on,reinterpret_cast<void*>(1),err);
    };
    const bool ok=call();
    if(ok&&!call())return 6;
    std::cout<<"{\"ok\":"<<(ok?"true":"false")<<",\"copies\":"<<mock_async<<",\"syncs\":"<<mock_sync<<"}\n";
    return ok?0:1;
}
"""

HEADER_MAIN = r"""
#include "src/prefill/q4_qsa_fixture.hpp"
#include <iostream>
namespace f=strata::prefill::q4_qsa_diag;
int main() {
    if(f::source_batch(4096,f::kDefaultScratch)!=100 || f::source_batch(2560,f::kDefaultScratch)!=99 ||
       f::source_batch(512,f::kDefaultScratch)!=86)return 1;
    const auto a=reinterpret_cast<void*>(0x100000),p=reinterpret_cast<void*>(0x200000);
    if(f::tail_floats(a,0x200000,p)!=(0x100000-256)/4)return 2;
    if(f::tail_floats(a,256,p)||f::tail_floats(a,0x200000,reinterpret_cast<void*>(0x200001))||
       f::tail_floats(a,0x200000,reinterpret_cast<void*>(0xfff00))||
       f::tail_floats(reinterpret_cast<void*>(UINTPTR_MAX-255),512,p))return 3;
    if(f::tail_floats(a,0x100100,p)!=0 || f::tail_floats(a,0x100200,p)!=64)return 4;
    std::cout<<"{\"balanced_batches\":true,\"alignment_overflow_tail_guards\":true}\n";
}
"""


def fnv(payload: bytes | bytearray) -> int:
    h = 14695981039346656037
    for b in payload:
        h = ((h ^ b) * 1099511628211) & MASK
    return h


def fixture() -> tuple[bytes, dict[str, int]]:
    q, pos, pages = 400, 0, 100
    sizes = [q * 16, pages * 4, q * 4096 * 4, q * 2051 * 4,
             pages * 8 * 256, pages * 8 * 256, pages * 8 * 8, pages * 8 * 8,
             q * 512 * 4, 101 * 128 * 4, 128 * 4, q * 4096 * 4]
    offsets, n = [], 0
    for size in sizes:
        offsets.append(n)
        n += size
    p = bytearray(n)
    for i in range(q):
        nkv = i + 1
        struct.pack_into("<4i", p, offsets[0] + i * 16, i, nkv, nkv // 4, nkv)
        for j in range(nkv):
            struct.pack_into("<i", p, offsets[3] + (i * 2051 + j) * 4, j)
    for i in range(pages):
        struct.pack_into("<i", p, offsets[1] + i * 4, i)
    for s in (2, 8, 9, 10, 11):
        p[offsets[s]:offsets[s] + sizes[s]] = struct.pack("<f", 1.0) * (sizes[s] // 4)
    for s in (6, 7):
        p[offsets[s]:offsets[s] + sizes[s]] = struct.pack("<H", 0x2400) * (sizes[s] // 2)
    # One real ordinary T=4096 arena layout, copied as numeric geometry only.
    region, scratch = 623830016, 452461056
    header = [0x314E545441503451, 1, 216, 3, 0, 4096, q, pos, 350000,
              pages, pages, 87502, 101, 4361216, (region-scratch-256)//4, region, scratch, 100,
              n, fnv(p), 16, 2, 256, 4, 2051, 4, 4096]
    return struct.pack("<27Q", *header) + p, {"attention": 216+offsets[11], "ids": 216+offsets[3]}


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="qsa-pattn-host-")
        cls.d = Path(cls.tmp.name)
        (cls.d/"cuda_runtime.h").write_text(MOCK_CUDA)
        (cls.d/"mock.cpp").write_text(MOCK_KERNELS)
        (cls.d/"capture.cpp").write_text(CAPTURE_MAIN)
        (cls.d/"header.cpp").write_text(HEADER_MAIN)
        cls.binary = cls.d/"probe"
        cls.capture = cls.d/"capture"
        cls.header = cls.d/"header"
        common = ["g++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-fsanitize=undefined",
                  "-fno-sanitize-recover=all", "-DSTRATA_GEOMETRY_Q4_LITE=1", "-I"+str(cls.d),
                  "-I"+str(ROOT/"include"), "-I"+str(ROOT)]
        for sources, binary in [([PROBE, cls.d/"mock.cpp"], cls.binary),
                                ([cls.d/"capture.cpp"], cls.capture), ([cls.d/"header.cpp"], cls.header)]:
            subprocess.run(common + [str(x) for x in sources] + ["-o", str(binary)], check=True, capture_output=True, text=True)
        cls.bytes, cls.offsets = fixture()
        cls.path = cls.d/"fixture.bin"
        cls.path.write_bytes(cls.bytes)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_probe(self, fault="", extra=(), path=None):
        env = {**os.environ, "PATTN_MOCK_FAULT": fault}
        p = subprocess.run([str(self.binary), "--fixture", str(path or self.path), "--reps", "1", *extra],
                           env=env, text=True, capture_output=True, check=False)
        rows = [json.loads(line) for line in p.stdout.splitlines()]
        return p, rows

    def test_valid_replays_and_reverse_order(self):
        p, rows = self.run_probe()
        self.assertEqual(p.returncode, 0, p.stderr)
        clean = [r for r in rows if r["kind"] == "clean_attention"]
        self.assertEqual([r["arm"] for r in clean], ["stock", "wide4", "wide4", "stock"])
        self.assertEqual([r["kernel_launches"] for r in clean], [8, 2, 2, 8])
        self.assertTrue(rows[-1]["input_bytes_unchanged"])
        self.assertEqual(len([r for r in rows if r["kind"] == "oracle"]), 12)

    def test_poison_fullword_guards_and_readonly_rejections(self):
        for fault in ("skip", "partial", "bit", "prefix", "tail", "scratch", "input", "dispatch", "parts"):
            with self.subTest(fault=fault):
                p, rows = self.run_probe(fault)
                self.assertEqual(p.returncode, 1, fault)
                self.assertFalse(rows[-1]["pass"])

    def test_no_device_and_cpu_only(self):
        p, _ = self.run_probe("no_device")
        self.assertEqual(p.returncode, 77)
        p, rows = self.run_probe("no_device", ("--check-only", "1"))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(len(rows), 1)

    def test_layout_rejects_unbounded_or_inconsistent_fields(self):
        for field, value in ((1, 2), (2, 192), (3, 2), (6, 401), (8, 349000),
                             (10, 87501), (13, 1), (14, 1 << 28), (15, 623830017), (16, 623830017), (17, 99),
                             (18, 0), (20, 24), (24, 2048), (26, 512)):
            with self.subTest(field=field):
                p = bytearray(self.bytes)
                struct.pack_into("<Q", p, 8*field, value)
                path = self.d/"bad-header.bin"
                path.write_bytes(p)
                run, rows = self.run_probe(extra=("--check-only", "1"), path=path)
                self.assertEqual(run.returncode, 1)
                self.assertFalse(rows[-1]["pass"])

    def test_reference_nan_rejected_even_with_matching_hash(self):
        p = bytearray(self.bytes)
        struct.pack_into("<I", p, self.offsets["attention"], 0xFFFFFFFF)
        struct.pack_into("<Q", p, 19*8, fnv(p[216:]))
        path = self.d/"bad-reference.bin"
        path.write_bytes(p)
        run, rows = self.run_probe(extra=("--check-only", "1"), path=path)
        self.assertEqual(run.returncode, 1)
        self.assertFalse(rows[-1]["pass"])

    def test_identity_order_guard(self):
        p = bytearray(self.bytes)
        # Query 1 requires IDs [0,1]. Duplicate zero is within range but wrong.
        struct.pack_into("<i", p, self.offsets["ids"]+(2051+1)*4, 0)
        struct.pack_into("<Q", p, 19*8, fnv(p[216:]))
        path = self.d/"bad-ids.bin"
        path.write_bytes(p)
        run, _ = self.run_probe(extra=("--check-only", "1"), path=path)
        self.assertEqual(run.returncode, 1)

    def capture_run(self, directory: Path, mode="on", fault=""):
        env = {**os.environ, "PATTN_MOCK_FAULT": fault, "STRATA_Q4_QSA_CAPTURE_DIR": str(directory) if mode != "off" else "0",
               "STRATA_Q4_QSA_CAPTURE_POS_MIN": "0"}
        return subprocess.run([str(self.capture), str(self.path), mode], env=env, text=True, capture_output=True, check=False)

    def test_capture_is_exact_once_and_exclusive(self):
        d = self.d/"capture-output"
        d.mkdir(mode=0o700)
        p = self.capture_run(d)
        self.assertEqual(p.returncode, 0, p.stderr)
        files = list(d.iterdir())
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0].read_bytes(), self.bytes)
        self.assertEqual(files[0].stat().st_mode & 0o777, 0o644)
        # A fresh process must refuse the old file, not overwrite it.
        self.assertEqual(self.capture_run(d).returncode, 1)

    def test_capture_disabled_performs_no_copies(self):
        d = self.d/"disabled"
        p = self.capture_run(d, mode="off")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), {"ok": True, "copies": 0, "syncs": 0})
        self.assertFalse(d.exists())

    def test_capture_rejects_invalid_selectors_without_copies(self):
        for name, value in (("STRATA_Q4_QSA_CAPTURE_LAYER", "abc"), ("STRATA_Q4_QSA_CAPTURE_LAYER", "4"),
                            ("STRATA_Q4_QSA_CAPTURE_POS_MIN", "1tail"), ("STRATA_Q4_QSA_CAPTURE_POS_MIN", "65536")):
            with self.subTest(name=name, value=value):
                env = {**os.environ, "STRATA_Q4_QSA_CAPTURE_DIR": str(self.d/"unused"),
                       "STRATA_Q4_QSA_CAPTURE_POS_MIN": "0", name: value}
                p = subprocess.run([str(self.capture), str(self.path), "on"], env=env, text=True, capture_output=True)
                self.assertEqual(p.returncode, 1)
                self.assertEqual(json.loads(p.stdout), {"ok": False, "copies": 0, "syncs": 0})

    def test_capture_requires_private_existing_nonsymlink_directory(self):
        public = self.d/"public-parent"
        public.mkdir(mode=0o755)
        public.chmod(0o755)
        link = self.d/"symlink-parent"
        link.symlink_to(public, target_is_directory=True)
        for directory in (self.d/"absent-parent", public, link):
            with self.subTest(directory=directory.name):
                p = self.capture_run(directory)
                self.assertEqual(p.returncode, 1)
                self.assertEqual(json.loads(p.stdout), {"ok": False, "copies": 0, "syncs": 0})

    def test_capture_failure_drains_prior_copies(self):
        d = self.d/"failed-copy"
        d.mkdir(mode=0o700)
        p = self.capture_run(d, fault="copy_failure")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(json.loads(p.stdout)["syncs"], 2)
        self.assertEqual(list(d.iterdir()), [])

    def test_address_and_balanced_batch_bounds(self):
        p = subprocess.run([str(self.header)], text=True, capture_output=True, check=False)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(json.loads(p.stdout)["alignment_overflow_tail_guards"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
