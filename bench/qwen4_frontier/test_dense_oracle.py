#!/usr/bin/env python3
"""CPU control-flow tests of the unchanged dense_probe host driver.

The HIP/library/kernel substitutes write deterministic FP32 words, not GEMM.
These tests prove that missing writes, bit differences, corrupt inputs and
canary failures are rejected. They do not prove any GPU arithmetic or timing.
All generated headers, fixtures and binaries live in TemporaryDirectory.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


MOCK = r'''
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
using hipError_t = int;
constexpr int hipSuccess=0, hipMemcpyHostToDevice=1, hipMemcpyDeviceToHost=2,
              hipMemcpyDeviceToDevice=3, hipStreamNonBlocking=1;
using hipStream_t = void*;
using hipEvent_t = void*;
struct hipDeviceProp_t { char gcnArchName[256]; int warpSize; };
struct dim3 { explicit dim3(unsigned, unsigned=1, unsigned=1) {} };
namespace mock {
inline std::map<void*,size_t> buffers;
inline bool inside_event=false, completed_event=false;
inline size_t blas_calls=0;
inline std::string fault() { const char* p=std::getenv("DENSE_MOCK_FAULT"); return p?p:""; }
inline void range(const void* p,size_t n) {
    const auto b=reinterpret_cast<uintptr_t>(p);
    for (const auto& a:buffers) {
        const auto lo=reinterpret_cast<uintptr_t>(a.first);
        if(b>=lo && b-lo<=a.second && n<=a.second-(b-lo)) return;
    }
    throw std::runtime_error("mock device boundary");
}
inline void untimed() {
    if(inside_event) throw std::runtime_error("validation inside timed interval");
}
inline void fill(float* out,size_t count,const char* name,const uint16_t* x) {
    range(out,count*4);
    const bool blas=std::string(name)=="hipblas";
    const auto f=fault();
    const bool skip=(blas && ++blas_calls==1 && f=="reference_skip") ||
        (!blas && (f=="skip" || (f=="late_skip" && completed_event && !inside_event)));
    for(size_t i=0;i<count-(skip?1:0);++i) {
        uint32_t word=0x3f800000u+uint32_t(i%97);
        if(!blas && f=="one_ulp" && i==0) ++word;
        std::memcpy(out+i,&word,4);
    }
    if(!blas && f=="tail") { range(out+count,4); uint32_t z=0; std::memcpy(out+count,&z,4); }
    if(!blas && f=="input") { range(x,2); *const_cast<uint16_t*>(x)=0; }
}
}
inline const char* hipGetErrorString(int) { return "mock HIP error"; }
inline int hipSetDevice(int) { return 0; }
inline int hipGetDeviceProperties(hipDeviceProp_t* p,int) {
    std::strcpy(p->gcnArchName,"gfx906"); p->warpSize=64; return 0;
}
inline int hipMalloc(void** p,size_t n) {
    *p=std::malloc(n); if(!*p) return 1; mock::buffers[*p]=n; return 0;
}
inline int hipFree(void* p) { mock::buffers.erase(p); std::free(p); return 0; }
inline int hipMemcpy(void* dst,const void* src,size_t n,int kind) {
    mock::untimed();
    if(kind==hipMemcpyHostToDevice || kind==hipMemcpyDeviceToDevice) mock::range(dst,n);
    if(kind==hipMemcpyDeviceToHost || kind==hipMemcpyDeviceToDevice) mock::range(src,n);
    std::memcpy(dst,src,n); return 0;
}
inline int hipMemcpyAsync(void* d,const void* s,size_t n,int k,hipStream_t) { return hipMemcpy(d,s,n,k); }
inline int hipMemset(void* p,int b,size_t n) { mock::untimed(); mock::range(p,n); std::memset(p,b,n); return 0; }
inline int hipMemsetAsync(void* p,int b,size_t n,hipStream_t) { return hipMemset(p,b,n); }
inline int hipStreamCreateWithFlags(hipStream_t* s,int) { *s=nullptr; return 0; }
inline int hipStreamDestroy(hipStream_t) { return 0; }
inline int hipStreamSynchronize(hipStream_t) { return 0; }
inline int hipGetLastError() { return 0; }
inline int hipEventCreate(hipEvent_t* e) { *e=nullptr; return 0; }
inline int hipEventDestroy(hipEvent_t) { return 0; }
inline int hipEventRecord(hipEvent_t,hipStream_t) {
    mock::inside_event=!mock::inside_event;
    if(!mock::inside_event) mock::completed_event=true;
    return 0;
}
inline int hipEventSynchronize(hipEvent_t) { return 0; }
inline int hipEventElapsedTime(float* t,hipEvent_t,hipEvent_t) { *t=1; return 0; }
using hipblasStatus_t=int;
using hipblasHandle_t=void*;
enum hipDataType { HIP_R_16BF, HIP_R_16F, HIP_R_32F };
constexpr int HIPBLAS_STATUS_SUCCESS=0, HIPBLAS_OP_T=1, HIPBLAS_OP_N=2,
    HIPBLAS_COMPUTE_32F=3, HIPBLAS_GEMM_DEFAULT=4;
inline int hipblasCreate(hipblasHandle_t* h) { *h=nullptr; return 0; }
inline int hipblasSetStream(hipblasHandle_t,hipStream_t) { return 0; }
inline int hipblasDestroy(hipblasHandle_t) { return 0; }
inline int hipblasGemmEx(hipblasHandle_t,int,int,int n,int t,int k,const float*,
    const void* w,hipDataType,int,const void* x,hipDataType,int,const float*,
    void* y,hipDataType,int,int,int) {
    mock::range(w,size_t(n)*k*2); mock::range(x,size_t(t)*k*2);
    mock::fill(static_cast<float*>(y),size_t(n)*t,"hipblas",static_cast<const uint16_t*>(x)); return 0;
}
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) kernel(__VA_ARGS__)
'''

TILES = r'''
#pragma once
#include "mock_hip.hpp"
namespace q4hc_probe {
template<int KT,class S> inline void launch(const uint16_t* w,const uint16_t* x,float* y,
    unsigned n,unsigned t,unsigned k,hipStream_t) {
    mock::range(w,size_t(n)*k*2); mock::range(x,size_t(t)*k*2);
    mock::fill(y,size_t(n)*t,"custom",x);
}
}
namespace q4dense_probe {
inline void q8_to_f16(const uint8_t* in,uint16_t* out,size_t count) {
    mock::range(in,count/32*34); mock::range(out,count*2);
    for(size_t i=0;i<count;++i) out[i]=0x3c00;
}
template<int T,int K> inline void launch(const uint16_t* w,const uint16_t* x,float* y,
    unsigned n,unsigned t,unsigned k,hipStream_t s) { q4hc_probe::launch<K,uint16_t>(w,x,y,n,t,k,s); }
}
'''


class DenseHostOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("g++"):
            raise unittest.SkipTest("g++ required for host driver regression tests")
        cls.tmp = tempfile.TemporaryDirectory(prefix="qwen4-dense-oracle-")
        p = cls.root = Path(cls.tmp.name)
        (p / "hipblas").mkdir()
        (p / "mock_hip.hpp").write_text(MOCK)
        (p / "hipblas/hipblas.h").write_text('#include "mock_hip.hpp"\n')
        (p / "hc_tile_probe.hpp").write_text(TILES)
        (p / "dense_fp16_probe.hpp").write_text('#include "hc_tile_probe.hpp"\n')
        src = Path(__file__).with_name("dense_probe.cu")
        shutil.copyfile(src, p / "dense_probe.cpp")
        cls.binary = p / "dense_host"
        subprocess.run(["g++", "-std=c++17", "-O0", "-Wall", "-Wextra", "-Werror",
                        "-I", str(p), str(p / "dense_probe.cpp"), "-o", str(cls.binary)],
                       check=True, capture_output=True, text=True)
        (p / "x.bf16").write_bytes(b"\x80\x3f" * (2560 * 2048))
        (p / "w.bf16").write_bytes(b"\x80\x3f" * (128 * 2048))
        (p / "x.f16").write_bytes(b"\x00\x3c" * (2560 * 2048))
        (p / "w.q8_0").write_bytes((b"\x00\x3c" + b"\x01" * 32) * (512 * 2048 // 32))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_probe(self, fault="", native=False, arm="all", check_only=0):
        p = self.root
        args = [str(self.binary), "--type", "q8_0" if native else "bf16", "--n", "512" if native else "128",
                "--t", "2560", "--k", "2048", "--reps", "1", "--rounds", "2", "--arm", arm,
                "--check-only", str(check_only), "--w", str(p / ("w.q8_0" if native else "w.bf16")),
                "--x", str(p / ("x.f16" if native else "x.bf16"))]
        env = dict(os.environ, DENSE_MOCK_FAULT=fault)
        run = subprocess.run(args, env=env, capture_output=True, text=True, timeout=30)
        rows = [json.loads(s) for s in run.stdout.splitlines()]
        return run, rows

    def test_complete_writes_both_types(self):
        for native in [False, True]:
            with self.subTest(native=native):
                run, rows = self.run_probe(native=native)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(rows[-1]["oracle"], "poisoned_fp32_replay_v1")
                self.assertTrue(rows[-1]["all_exact"])
                self.assertEqual(sum(r["kind"] == "timing" for r in rows), 8)
                self.assertEqual(sum(r["kind"] == "parity" for r in rows), 8)

    def test_missing_write_is_not_inherited(self):
        run, rows = self.run_probe("skip")
        self.assertEqual(run.returncode, 2)
        bad = [r for r in rows if r["kind"] == "parity" and r["arm"] != "hipblas"]
        self.assertTrue(all(r["poison_words"] == 1 and not r["exact"] for r in bad))

    def test_post_timing_replay_catches_late_missing_write(self):
        run, rows = self.run_probe("late_skip")
        self.assertEqual(run.returncode, 2)
        before = [r for r in rows if r["kind"] == "parity" and r["phase"] == "before_timing"]
        after = [r for r in rows if r["kind"] == "parity" and r["phase"] == "after_timing" and r["arm"] != "hipblas"]
        self.assertTrue(all(r["exact"] for r in before))
        self.assertTrue(all(r["poison_words"] == 1 for r in after))

    def test_one_ulp_is_rejected(self):
        run, rows = self.run_probe("one_ulp")
        self.assertEqual(run.returncode, 2)
        bad = [r for r in rows if r["kind"] == "parity" and r["arm"] != "hipblas"]
        self.assertTrue(all(r["differ"] == 1 and r["nonfinite"] == 0 for r in bad))

    def test_invalid_reference_fails_before_timing(self):
        run, rows = self.run_probe("reference_skip")
        self.assertEqual(run.returncode, 1)
        self.assertIn("incomplete hipBLAS reference", run.stderr)
        self.assertFalse(any(r["kind"] in ["timing", "done"] for r in rows))

    def test_boundary_and_immutability_guards(self):
        for fault, message in [("tail", "output boundary"), ("input", "immutable input changed")]:
            with self.subTest(fault=fault):
                run, rows = self.run_probe(fault)
                self.assertEqual(run.returncode, 1)
                self.assertIn(message, run.stderr)
                self.assertFalse(any(r["kind"] == "done" for r in rows))

    def test_diagnostic_arm_without_timing(self):
        run, rows = self.run_probe(arm="hipblas", check_only=1)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue(rows[-1]["check_only"])
        self.assertEqual(rows[-1]["arms"], 1)
        self.assertFalse(any(r["kind"] == "timing" for r in rows))
        run, _ = self.run_probe(arm="f16_64x64_k16")
        self.assertEqual(run.returncode, 1)
        self.assertIn("unknown arm", run.stderr)


if __name__ == "__main__":
    unittest.main()
