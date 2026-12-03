#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>

int main() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      std::fprintf(stderr, "No Metal device\n");
      return 1;
    }
    std::puts("metal 1");
    return 0;
  }
}
