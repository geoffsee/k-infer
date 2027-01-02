#include "png_writer.h"

#include <zlib.h>

#include <cstring>
#include <vector>

namespace kinfer::sdcpp {
namespace {

void AppendBigEndian32(std::string* out, uint32_t v) {
  out->push_back(static_cast<char>((v >> 24) & 0xFF));
  out->push_back(static_cast<char>((v >> 16) & 0xFF));
  out->push_back(static_cast<char>((v >> 8) & 0xFF));
  out->push_back(static_cast<char>(v & 0xFF));
}

// Writes length, type, payload and CRC as one PNG chunk. The CRC covers the
// type and payload, not the length.
void AppendChunk(std::string* out, const char* type, const std::string& payload) {
  AppendBigEndian32(out, static_cast<uint32_t>(payload.size()));
  const size_t crc_start = out->size();
  out->append(type, 4);
  out->append(payload);
  const uLong crc = crc32(0L, reinterpret_cast<const Bytef*>(out->data() + crc_start),
                          static_cast<uInt>(4 + payload.size()));
  AppendBigEndian32(out, static_cast<uint32_t>(crc));
}

}  // namespace

bool EncodePngRgb(const uint8_t* rgb, int32_t width, int32_t height, std::string* out) {
  if (out == nullptr || rgb == nullptr || width <= 0 || height <= 0) return false;
  out->clear();

  // One filter byte per scanline, then the row. Filter 0 keeps the encoder a
  // memcpy per row; the images here are large enough that zlib still compresses
  // to a fraction of raw.
  const size_t stride = static_cast<size_t>(width) * 3;
  std::vector<uint8_t> raw((stride + 1) * static_cast<size_t>(height));
  for (int32_t y = 0; y < height; ++y) {
    uint8_t* row = raw.data() + (stride + 1) * static_cast<size_t>(y);
    row[0] = 0;
    std::memcpy(row + 1, rgb + stride * static_cast<size_t>(y), stride);
  }

  uLongf compressed_size = compressBound(static_cast<uLong>(raw.size()));
  std::vector<uint8_t> compressed(compressed_size);
  if (compress2(compressed.data(), &compressed_size, raw.data(),
                static_cast<uLong>(raw.size()), Z_DEFAULT_COMPRESSION) != Z_OK) {
    return false;
  }

  static const char kSignature[8] = {'\x89', 'P', 'N', 'G', '\r', '\n', '\x1a', '\n'};
  out->append(kSignature, 8);

  std::string ihdr;
  AppendBigEndian32(&ihdr, static_cast<uint32_t>(width));
  AppendBigEndian32(&ihdr, static_cast<uint32_t>(height));
  ihdr.push_back(8);   // bit depth
  ihdr.push_back(2);   // colour type: truecolour RGB
  ihdr.push_back(0);   // compression: deflate
  ihdr.push_back(0);   // filter method: adaptive
  ihdr.push_back(0);   // interlace: none
  AppendChunk(out, "IHDR", ihdr);
  AppendChunk(out, "IDAT",
              std::string(reinterpret_cast<const char*>(compressed.data()), compressed_size));
  AppendChunk(out, "IEND", std::string());
  return true;
}

}  // namespace kinfer::sdcpp
