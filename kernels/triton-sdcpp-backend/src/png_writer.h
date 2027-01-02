#pragma once

#include <cstdint>
#include <string>

namespace kinfer::sdcpp {

// Encodes interleaved 8-bit RGB pixels as a PNG (colour type 2, filter 0).
// Returns false on a zlib failure or a non-positive extent.
bool EncodePngRgb(
    const uint8_t* rgb, int32_t width, int32_t height, std::string* out);

}  // namespace kinfer::sdcpp
