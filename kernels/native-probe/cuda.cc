#include <dlfcn.h>
#include <gnu/libc-version.h>
#include <cstdio>

// Driver ABI only. No CUDA toolkit or Triton is needed to run this probe.
int main() {
  std::printf("glibc %s\n", gnu_get_libc_version());
  void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!driver) { std::fprintf(stderr, "CUDA driver unavailable: %s\n", dlerror()); return 1; }
  auto init = reinterpret_cast<int (*)(unsigned)>(dlsym(driver, "cuInit"));
  auto version = reinterpret_cast<int (*)(int*)>(dlsym(driver, "cuDriverGetVersion"));
  auto count = reinterpret_cast<int (*)(int*)>(dlsym(driver, "cuDeviceGetCount"));
  auto attribute = reinterpret_cast<int (*)(int*, int, int)>(dlsym(driver, "cuDeviceGetAttribute"));
  int v = 0, n = 0;
  if (!init || !version || !count || !attribute || init(0) || version(&v) || count(&n)) {
    std::fprintf(stderr, "CUDA driver initialization failed\n"); dlclose(driver); return 1;
  }
  // The backend uses device 0, so testing any other device would be misleading.
  int major = 0, minor = 0;
  if (n < 1 || attribute(&major, 75, 0) || attribute(&minor, 76, 0) || major != 12 || minor != 1) {
    std::fprintf(stderr, "Device 0 must be GB10/sm_121\n"); dlclose(driver); return 1;
  }
  std::printf("cuda %d 121\n", v);
  dlclose(driver);
  return 0;
}
