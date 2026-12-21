// Preserve the existing libc ABI for the host sqrtf call when building on
// glibc 2.43 for an older deployment image. No device math is changed.
#if !defined(__linux__) || !defined(__x86_64__)
#error "This symbol version is specific to x86-64 Linux glibc"
#endif
extern "C" float strata_glibc_sqrtf(float);
__asm__(".symver strata_glibc_sqrtf,sqrtf@GLIBC_2.2.5");
extern "C" float __wrap_sqrtf(float x) { return strata_glibc_sqrtf(x); }
