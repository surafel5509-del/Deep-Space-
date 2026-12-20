// PROJECT LUMEN AI — core/src/gguf.cpp
//
// GGUF parsing and dequantisation.
//
// PROVENANCE: the block layouts and the arithmetic in dequant_row_* below are
// ported from llama.cpp (ggml-org/llama.cpp, MIT licence): ggml/src/ggml-common.h
// (block structs, QK_* constants, get_scale_min_k4) and ggml/src/ggml-quants.c
// (dequantize_row_q*_K etc.). The point is exactness: a GGUF file written by
// llama.cpp must decode to the same floats here, so the port keeps llama.cpp's
// loop structure, masking and half-precision scale handling unchanged rather
// than expressing the same maths "more cleanly". Tests check known blocks.
#include "lumen/gguf.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace lumen {
namespace {

constexpr int QK_K = 256;
constexpr int QK4_0 = 32, QK5_0 = 32, QK8_0 = 32;
constexpr int K_SCALE_SIZE = 12;

// Sizes from ggml-common.h's static_asserts.
constexpr size_t kQ2K = 2 * 2 + QK_K / 16 + QK_K / 4;              //  84
constexpr size_t kQ3K = 2 + QK_K / 4 + QK_K / 8 + 12;             // 110
constexpr size_t kQ4K = 2 * 2 + K_SCALE_SIZE + QK_K / 2;          // 144
constexpr size_t kQ5K = 2 * 2 + K_SCALE_SIZE + QK_K / 2 + QK_K / 8;  // 176
constexpr size_t kQ6K = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;      // 210
constexpr size_t kQ4_0 = 2 + QK4_0 / 2;   // 18
constexpr size_t kQ5_0 = 2 + 4 + QK5_0 / 2;  // 22
constexpr size_t kQ8_0 = 2 + QK8_0;       // 34

static_assert(kQ2K == 84 && kQ3K == 110 && kQ4K == 144 && kQ5K == 176 && kQ6K == 210,
              "GGUF block sizes disagree with ggml-common.h");
static_assert(kQ4_0 == 18 && kQ5_0 == 22 && kQ8_0 == 34, "GGUF 32-element block sizes");

inline uint16_t rd_u16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
inline uint32_t rd_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline uint64_t rd_u64(const uint8_t* p) {
  return static_cast<uint64_t>(rd_u32(p)) | (static_cast<uint64_t>(rd_u32(p + 4)) << 32);
}

// get_scale_min_k4, verbatim from ggml-common.h.
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
  }
}

// ---- dequantizers: one block each, same arithmetic as llama.cpp -------------

void dequant_q2_K(const uint8_t* x, float* y, int64_t k) {
  const int nb = static_cast<int>(k / QK_K);
  for (int i = 0; i < nb; ++i) {
    const uint8_t* blk = x + i * kQ2K;
    const uint8_t* scales = blk;
    const uint8_t* q = blk + QK_K / 16;
    const float d = half_to_float(rd_u16(blk + kQ2K - 4));
    const float min = half_to_float(rd_u16(blk + kQ2K - 2));
    int is = 0;
    for (int n = 0; n < QK_K; n += 128) {
      int shift = 0;
      for (int j = 0; j < 4; ++j) {
        uint8_t sc = scales[is++];
        float dl = d * (sc & 0xF), ml = min * (sc >> 4);
        for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l] >> shift) & 3)) - ml;
        sc = scales[is++];
        dl = d * (sc & 0xF);
        ml = min * (sc >> 4);
        for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3)) - ml;
        shift += 2;
      }
      q += 32;
    }
  }
}

void dequant_q3_K(const uint8_t* x, float* y, int64_t k) {
  const int nb = static_cast<int>(k / QK_K);
  const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
  for (int i = 0; i < nb; ++i) {
    const uint8_t* blk = x + i * kQ3K;
    const float d_all = half_to_float(rd_u16(blk + 108));
    const uint8_t* q = blk + 32;      // qs
    const uint8_t* hm = blk;          // hmask
    uint32_t aux[4];
    std::memcpy(aux, blk + 96, 12);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    uint8_t m = 1;
    int is = 0;
    for (int n = 0; n < QK_K; n += 128) {
      int shift = 0;
      for (int j = 0; j < 4; ++j) {
        float dl = d_all * (scales[is++] - 32);
        for (int l = 0; l < 16; ++l)
          *y++ = dl * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
        dl = d_all * (scales[is++] - 32);
        for (int l = 0; l < 16; ++l)
          *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
        shift += 2;
        m <<= 1;
      }
      q += 32;
    }
  }
}

void dequant_q4_K(const uint8_t* x, float* y, int64_t k) {
  const int nb = static_cast<int>(k / QK_K);
  for (int i = 0; i < nb; ++i) {
    const uint8_t* blk = x + i * kQ4K;
    const uint8_t* q = blk + 4 + K_SCALE_SIZE;
    const uint8_t* scales = blk + 4;
    const float d = half_to_float(rd_u16(blk));
    const float min = half_to_float(rd_u16(blk + 2));
    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {
      uint8_t sc, m;
      get_scale_min_k4(is + 0, scales, &sc, &m);
      const float d1 = d * sc, m1 = min * m;
      get_scale_min_k4(is + 1, scales, &sc, &m);
      const float d2 = d * sc, m2 = min * m;
      for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
      for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
      q += 32;
      is += 2;
    }
  }
}

void dequant_q5_K(const uint8_t* x, float* y, int64_t k) {
  const int nb = static_cast<int>(k / QK_K);
  for (int i = 0; i < nb; ++i) {
    const uint8_t* blk = x + i * kQ5K;
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 4 + K_SCALE_SIZE;
    const uint8_t* ql = qh + QK_K / 8;
    const float d = half_to_float(rd_u16(blk));
    const float min = half_to_float(rd_u16(blk + 2));
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < QK_K; j += 64) {
      uint8_t sc, m;
      get_scale_min_k4(is + 0, scales, &sc, &m);
      const float d1 = d * sc, m1 = min * m;
      get_scale_min_k4(is + 1, scales, &sc, &m);
      const float d2 = d * sc, m2 = min * m;
      for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
      for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
      ql += 32;
      is += 2;
      u1 = static_cast<uint8_t>(u1 << 2);
      u2 = static_cast<uint8_t>(u2 << 2);
    }
  }
}

void dequant_q6_K(const uint8_t* x, float* y, int64_t k) {
  const int nb = static_cast<int>(k / QK_K);
  for (int i = 0; i < nb; ++i) {
    const uint8_t* blk = x + i * kQ6K;
    const float d = half_to_float(rd_u16(blk + kQ6K - 2));
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + QK_K / 2;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + QK_K / 2 + QK_K / 4);
    for (int n = 0; n < QK_K; n += 128) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        y[l + 0] = d * sc[is + 0] * q1;
        y[l + 32] = d * sc[is + 2] * q2;
        y[l + 64] = d * sc[is + 4] * q3;
        y[l + 96] = d * sc[is + 6] * q4;
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

void dequant_q8_0(const uint8_t* x, float* y, int64_t k) {
  const int nb = static_cast<int>(k / QK8_0);
  for (int i = 0; i < nb; ++i) {
    const uint8_t* blk = x + i * kQ8_0;
    const float d = half_to_float(rd_u16(blk));
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
    for (int j = 0; j < QK8_0; ++j) y[i * QK8_0 + j] = static_cast<float>(qs[j]) * d;
  }
}

void dequant_q4_0(const uint8_t* x, float* y, int64_t k) {
  const int nb = static_cast<int>(k / QK4_0);
  for (int i = 0; i < nb; ++i) {
    const uint8_t* blk = x + i * kQ4_0;
    const float d = half_to_float(rd_u16(blk));
    const uint8_t* qs = blk + 2;
    for (int j = 0; j < QK4_0 / 2; ++j) {
      const int x0 = (qs[j] & 0x0F) - 8;
      const int x1 = (qs[j] >> 4) - 8;
      y[i * QK4_0 + j] = x0 * d;
      y[i * QK4_0 + j + QK4_0 / 2] = x1 * d;
    }
  }
}

void dequant_q5_0(const uint8_t* x, float* y, int64_t k) {
  const int nb = static_cast<int>(k / QK5_0);
  for (int i = 0; i < nb; ++i) {
    const uint8_t* blk = x + i * kQ5_0;
    const float d = half_to_float(rd_u16(blk));
    const uint32_t qh = rd_u32(blk + 2);
    const uint8_t* qs = blk + 6;
    for (int j = 0; j < QK5_0 / 2; ++j) {
      const uint8_t xh0 = static_cast<uint8_t>(((qh >> (j + 0)) << 4) & 0x10);
      const uint8_t xh1 = static_cast<uint8_t>(((qh >> (j + 12))) & 0x10);
      const int x0 = ((qs[j] & 0x0F) | xh0) - 16;
      const int x1 = ((qs[j] >> 4) | xh1) - 16;
      y[i * QK5_0 + j] = x0 * d;
      y[i * QK5_0 + j + QK5_0 / 2] = x1 * d;
    }
  }
}

}  // namespace

float half_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x3FF;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {  // subnormal: renormalise
      exp = 127 - 15 + 1;
      while ((mant & 0x400) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FF;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 0x1F) {
    bits = sign | 0x7F800000 | (mant << 13);
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

const char* ggml_type_name(GgmlType t) {
  switch (t) {
    case GgmlType::F32: return "F32";
    case GgmlType::F16: return "F16";
    case GgmlType::Q4_0: return "Q4_0";
    case GgmlType::Q4_1: return "Q4_1";
    case GgmlType::Q5_0: return "Q5_0";
    case GgmlType::Q5_1: return "Q5_1";
    case GgmlType::Q8_0: return "Q8_0";
    case GgmlType::Q2_K: return "Q2_K";
    case GgmlType::Q3_K: return "Q3_K";
    case GgmlType::Q4_K: return "Q4_K";
    case GgmlType::Q5_K: return "Q5_K";
    case GgmlType::Q6_K: return "Q6_K";
  }
  return "unknown";
}

namespace {

size_t type_block_elems(GgmlType t) {
  switch (t) {
    case GgmlType::F32: return 1;
    case GgmlType::F16: return 1;
    case GgmlType::Q4_0:
    case GgmlType::Q4_1:
    case GgmlType::Q5_0:
    case GgmlType::Q5_1:
    case GgmlType::Q8_0: return 32;
    case GgmlType::Q2_K:
    case GgmlType::Q3_K:
    case GgmlType::Q4_K:
    case GgmlType::Q5_K:
    case GgmlType::Q6_K: return 256;
  }
  throw std::runtime_error("unsupported ggml type");
}

size_t type_block_bytes(GgmlType t) {
  switch (t) {
    case GgmlType::F32: return 4;
    case GgmlType::F16: return 2;
    case GgmlType::Q4_0: return kQ4_0;
    case GgmlType::Q4_1: return 20;
    case GgmlType::Q5_0: return kQ5_0;
    case GgmlType::Q5_1: return 24;
    case GgmlType::Q8_0: return kQ8_0;
    case GgmlType::Q2_K: return kQ2K;
    case GgmlType::Q3_K: return kQ3K;
    case GgmlType::Q4_K: return kQ4K;
    case GgmlType::Q5_K: return kQ5K;
    case GgmlType::Q6_K: return kQ6K;
  }
  throw std::runtime_error("unsupported ggml type");
}

void dequantise_into(const uint8_t* src, GgmlType type, int64_t elems, float* out) {
  switch (type) {
    case GgmlType::F32: {
      std::memcpy(out, src, static_cast<size_t>(elems) * 4);
      return;
    }
    case GgmlType::F16: {
      for (int64_t i = 0; i < elems; ++i) out[i] = half_to_float(rd_u16(src + 2 * i));
      return;
    }
    case GgmlType::Q4_0: dequant_q4_0(src, out, elems); return;
    case GgmlType::Q4_1: {
      const int nb = static_cast<int>(elems / 32);
      for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 20;
        const float d = half_to_float(rd_u16(blk));
        const float m = half_to_float(rd_u16(blk + 2));
        for (int j = 0; j < 16; ++j) {
          out[i * 32 + j] = (blk[4 + j] & 0xF) * d + m;
          out[i * 32 + j + 16] = (blk[4 + j] >> 4) * d + m;
        }
      }
      return;
    }
    case GgmlType::Q5_0: dequant_q5_0(src, out, elems); return;
    case GgmlType::Q5_1: {
      const int nb = static_cast<int>(elems / 32);
      for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 24;
        const float d = half_to_float(rd_u16(blk));
        const float m = half_to_float(rd_u16(blk + 2));
        const uint32_t qh = rd_u32(blk + 4);
        for (int j = 0; j < 16; ++j) {
          const uint8_t xh0 = static_cast<uint8_t>(((qh >> (j + 0)) << 4) & 0x10);
          const uint8_t xh1 = static_cast<uint8_t>(((qh >> (j + 12))) & 0x10);
          out[i * 32 + j] = ((blk[8 + j] & 0xF) | xh0) * d + m;
          out[i * 32 + j + 16] = ((blk[8 + j] >> 4) | xh1) * d + m;
        }
      }
      return;
    }
    case GgmlType::Q8_0: dequant_q8_0(src, out, elems); return;
    case GgmlType::Q2_K: dequant_q2_K(src, out, elems); return;
    case GgmlType::Q3_K: dequant_q3_K(src, out, elems); return;
    case GgmlType::Q4_K: dequant_q4_K(src, out, elems); return;
    case GgmlType::Q5_K: dequant_q5_K(src, out, elems); return;
    case GgmlType::Q6_K: dequant_q6_K(src, out, elems); return;
  }
  throw std::runtime_error("unsupported ggml type in dequantise_into");
}

}  // namespace

int64_t GgufTensor::rows() const {
  if (dims.size() <= 1) return 1;
  int64_t r = 1;
  for (size_t i = 1; i < dims.size(); ++i) r *= dims[i];
  return r;
}

int64_t GgufTensor::numel() const {
  int64_t n = 1;
  for (int64_t d : dims) n *= d;
  return n;
}

size_t GgufTensor::byte_size() const {
  const size_t be = type_block_elems(type), bb = type_block_bytes(type);
  const int64_t n = numel();
  if (n % static_cast<int64_t>(be) != 0) throw std::runtime_error("tensor not block-aligned");
  return static_cast<size_t>(n / static_cast<int64_t>(be)) * bb;
}

namespace {
template <typename T>
T read_le(const std::vector<uint8_t>& buf, size_t& pos) {
  T v{};
  if (pos + sizeof(T) > buf.size()) throw std::runtime_error("truncated GGUF");
  std::memcpy(&v, buf.data() + pos, sizeof(T));
  pos += sizeof(T);
  return v;
}
}  // namespace

GgufFile GgufFile::open(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.good()) throw std::runtime_error("cannot open " + path);
  const std::streamoff size = in.tellg();
  if (size <= 0) throw std::runtime_error("empty file: " + path);
  GgufFile f;
  f.data_.resize(static_cast<size_t>(size));
  in.seekg(0);
  in.read(reinterpret_cast<char*>(f.data_.data()), size);
  if (!in.good()) throw std::runtime_error("short read on " + path);
  f.parse();
  return f;
}

void GgufFile::parse() {
  size_t pos = 0;
  char magic[4];
  if (data_.size() < 16) throw std::runtime_error("file too small for GGUF");
  std::memcpy(magic, data_.data(), 4);
  pos = 4;
  if (std::string(magic, 4) != "GGUF") throw std::runtime_error("not a GGUF file");
  version_ = static_cast<int>(read_le<uint32_t>(data_, pos));
  if (version_ < 1 || version_ > 3) throw std::runtime_error("unsupported GGUF version");
  const int64_t ntensors = version_ == 1 ? read_le<uint32_t>(data_, pos)
                                         : static_cast<int64_t>(read_le<uint64_t>(data_, pos));
  const int64_t nkv = version_ == 1 ? read_le<uint32_t>(data_, pos)
                                    : static_cast<int64_t>(read_le<uint64_t>(data_, pos));
  if (ntensors < 0 || nkv < 0 || ntensors > 100000 || nkv > 100000)
    throw std::runtime_error("implausible GGUF counts");

  auto read_string = [&]() -> std::string {
    const uint64_t len = read_le<uint64_t>(data_, pos);
    if (len > (1u << 24) || pos + len > data_.size()) throw std::runtime_error("bad GGUF string");
    std::string s(reinterpret_cast<const char*>(data_.data() + pos), static_cast<size_t>(len));
    pos += static_cast<size_t>(len);
    return s;
  };

  for (int64_t i = 0; i < nkv; ++i) {
    const std::string key = read_string();
    const uint32_t type = read_le<uint32_t>(data_, pos);
    Value v;
    v.type = type;
    switch (type) {
      case 0: v.bytes.assign(1, read_le<uint8_t>(data_, pos)); break;   // uint8
      case 1: v.bytes.assign(1, static_cast<uint8_t>(read_le<int8_t>(data_, pos))); break;
      case 2: read_le<uint16_t>(data_, pos); break;
      case 3: read_le<int16_t>(data_, pos); break;
      case 4: {
        const uint32_t x = read_le<uint32_t>(data_, pos);
        v.ints.push_back(static_cast<int32_t>(x));
        break;
      }
      case 5: v.ints.push_back(read_le<int32_t>(data_, pos)); break;
      case 6: v.floats.push_back(read_le<float>(data_, pos)); break;
      case 7: v.bytes.assign(1, read_le<uint8_t>(data_, pos)); break;   // bool
      case 8: v.strings.push_back(read_string()); break;
      case 9: {  // array
        v.array_elem = read_le<uint32_t>(data_, pos);
        const uint64_t count = read_le<uint64_t>(data_, pos);
        if (count > 1000000) throw std::runtime_error("implausible GGUF array length");
        switch (v.array_elem) {
          case 0: for (uint64_t k = 0; k < count; ++k) read_le<uint8_t>(data_, pos); break;
          case 1: for (uint64_t k = 0; k < count; ++k) read_le<int8_t>(data_, pos); break;
          case 2: for (uint64_t k = 0; k < count; ++k) read_le<uint16_t>(data_, pos); break;
          case 3: for (uint64_t k = 0; k < count; ++k) read_le<int16_t>(data_, pos); break;
          case 4: for (uint64_t k = 0; k < count; ++k)
              v.ints.push_back(static_cast<int32_t>(read_le<uint32_t>(data_, pos)));
            break;
          case 5: for (uint64_t k = 0; k < count; ++k) v.ints.push_back(read_le<int32_t>(data_, pos));
            break;
          case 6: for (uint64_t k = 0; k < count; ++k) v.floats.push_back(read_le<float>(data_, pos));
            break;
          case 7: for (uint64_t k = 0; k < count; ++k) read_le<uint8_t>(data_, pos); break;
          case 8: for (uint64_t k = 0; k < count; ++k) v.strings.push_back(read_string()); break;
          case 10: for (uint64_t k = 0; k < count; ++k) read_le<uint64_t>(data_, pos); break;
          case 11: for (uint64_t k = 0; k < count; ++k) read_le<int64_t>(data_, pos); break;
          case 12: for (uint64_t k = 0; k < count; ++k) read_le<double>(data_, pos); break;
          default: throw std::runtime_error("unknown GGUF array element type");
        }
        break;
      }
      case 10: read_le<uint64_t>(data_, pos); break;
      case 11: read_le<int64_t>(data_, pos); break;
      case 12: read_le<double>(data_, pos); break;
      default: throw std::runtime_error("unknown GGUF metadata type " + std::to_string(type));
    }
    meta_[key] = std::move(v);
  }

  tensors_.reserve(static_cast<size_t>(ntensors));
  for (int64_t i = 0; i < ntensors; ++i) {
    GgufTensor t;
    t.name = read_string();
    const uint32_t nd = read_le<uint32_t>(data_, pos);
    if (nd > 8) throw std::runtime_error("tensor with too many dimensions");
    for (uint32_t d = 0; d < nd; ++d) t.dims.push_back(static_cast<int64_t>(read_le<uint64_t>(data_, pos)));
    t.type = static_cast<GgmlType>(read_le<uint32_t>(data_, pos));
    t.offset = read_le<uint64_t>(data_, pos);
    tensors_.push_back(std::move(t));
  }

  // Tensor data starts after the header, aligned to general.alignment (32 in
  // every llama.cpp writer, but the key is part of the format and some tools
  // use 64). Reading it matters: a wrong data start silently shifts every weight.
  uint64_t alignment = 32;
  {
    auto it = meta_.find("general.alignment");
    if (it != meta_.end() && !it->second.ints.empty() && it->second.ints.front() > 0)
      alignment = static_cast<uint64_t>(it->second.ints.front());
    if (alignment == 0 || (alignment & (alignment - 1)) != 0)
      throw std::runtime_error("GGUF general.alignment is not a power of two");
  }
  data_start_ = (pos + alignment - 1) / alignment * alignment;
  if (data_start_ > data_.size()) throw std::runtime_error("GGUF data section starts past EOF");
  for (const auto& t : tensors_) {
    if (data_start_ + t.offset + t.byte_size() > data_.size())
      throw std::runtime_error("tensor " + t.name + " extends past EOF");
  }
}

bool GgufFile::has(const std::string& key) const { return meta_.count(key) > 0; }

std::vector<std::string> GgufFile::keys() const {
  std::vector<std::string> out;
  out.reserve(meta_.size());
  for (const auto& kv : meta_) out.push_back(kv.first);
  return out;
}

std::string GgufFile::get_str(const std::string& key, const std::string& fallback) const {
  auto it = meta_.find(key);
  if (it == meta_.end() || it->second.strings.empty()) return fallback;
  return it->second.strings.front();
}

int64_t GgufFile::get_int(const std::string& key, int64_t fallback) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) return fallback;
  if (!it->second.ints.empty()) return it->second.ints.front();
  if (!it->second.bytes.empty()) return it->second.bytes.front();
  return fallback;
}

double GgufFile::get_float(const std::string& key, double fallback) const {
  auto it = meta_.find(key);
  if (it == meta_.end() || it->second.floats.empty()) return fallback;
  return it->second.floats.front();
}

std::vector<std::string> GgufFile::get_str_array(const std::string& key) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) return {};
  return it->second.strings;
}

std::vector<int32_t> GgufFile::get_i32_array(const std::string& key) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) return {};
  return it->second.ints;
}

std::vector<float> GgufFile::get_f32_array(const std::string& key) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) return {};
  return it->second.floats;
}

const GgufTensor* GgufFile::find(const std::string& name) const {
  for (const auto& t : tensors_)
    if (t.name == name) return &t;
  return nullptr;
}

std::vector<float> GgufFile::dequantise(const GgufTensor& t) const {
  std::vector<float> out(static_cast<size_t>(t.numel()));
  const uint8_t* src = data_.data() + data_start_ + t.offset;
  dequantise_into(src, t.type, t.numel(), out.data());
  return out;
}

void GgufFile::dequantise_row(const GgufTensor& t, int64_t row, float* out) const {
  const int64_t cols = t.cols();
  const size_t bb = type_block_bytes(t.type), be = type_block_elems(t.type);
  if (cols % static_cast<int64_t>(be) != 0) throw std::runtime_error("row not block-aligned");
  const size_t row_bytes = static_cast<size_t>(cols / static_cast<int64_t>(be)) * bb;
  const uint8_t* src = data_.data() + data_start_ + t.offset + static_cast<size_t>(row) * row_bytes;
  dequantise_into(src, t.type, cols, out);
}

}  // namespace lumen
