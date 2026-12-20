// PROJECT LUMEN AI — core/tests/gguf_builder.h
//
// Writes GGUF v3 files for tests. Having a writer means the reader can be
// checked end-to-end (header, metadata, tensor table, quantised blocks, and a
// whole Llama forward pass) without downloading a 90 MB checkpoint, and it lets
// the tests construct exact blocks whose dequantised values are known on paper.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace lumen_test {

class GgufWriter {
 public:
  explicit GgufWriter(uint32_t version = 3) : version_(version) {}

  /** Declares general.alignment and pads the data section to it. */
  void set_alignment(uint32_t a) {
    alignment_ = a;
    add_u32("general.alignment", a);
  }

  void add_u32(const std::string& key, uint32_t v) {
    kv_.push_back({key, 4, u32(v), {}, {}, {}});
  }
  void add_i32(const std::string& key, int32_t v) {
    kv_.push_back({key, 5, u32(static_cast<uint32_t>(v)), {}, {}, {}});
  }
  void add_f32(const std::string& key, float v) {
    std::vector<uint8_t> b(4);
    std::memcpy(b.data(), &v, 4);
    kv_.push_back({key, 6, b, {}, {}, {}});
  }
  void add_str(const std::string& key, const std::string& s) {
    kv_.push_back({key, 8, str_bytes(s), {}, {}, {}});
  }
  void add_str_array(const std::string& key, const std::vector<std::string>& items) {
    std::vector<uint8_t> b;
    b.resize(8);
    const uint64_t n = items.size();
    std::memcpy(b.data(), &n, 8);
    for (const auto& s : items) {
      const auto sb = str_bytes(s);
      b.insert(b.end(), sb.begin(), sb.end());
    }
    kv_.push_back({key, 9, b, 8, {}, {}});
  }
  void add_i32_array(const std::string& key, const std::vector<int32_t>& items) {
    std::vector<uint8_t> b(8);
    const uint64_t n = items.size();
    std::memcpy(b.data(), &n, 8);
    for (int32_t v : items) {
      const auto ub = u32(static_cast<uint32_t>(v));
      b.insert(b.end(), ub.begin(), ub.end());
    }
    kv_.push_back({key, 9, b, 5, {}, {}});
  }
  void add_f32_array(const std::string& key, const std::vector<float>& items) {
    std::vector<uint8_t> b(8);
    const uint64_t n = items.size();
    std::memcpy(b.data(), &n, 8);
    for (float v : items) {
      std::vector<uint8_t> fb(4);
      std::memcpy(fb.data(), &v, 4);
      b.insert(b.end(), fb.begin(), fb.end());
    }
    kv_.push_back({key, 9, b, 6, {}, {}});
  }

  /** Adds a float32 tensor with shape {dims[0], dims[1], ...} (dims[0] fastest). */
  void add_f32_tensor(const std::string& name, const std::vector<int64_t>& dims,
                      const std::vector<float>& data) {
    Tensor t;
    t.name = name;
    t.dims = dims;
    t.type = 0;
    t.bytes.resize(data.size() * 4);
    std::memcpy(t.bytes.data(), data.data(), t.bytes.size());
    tensors_.push_back(std::move(t));
  }

  void add_raw_tensor(const std::string& name, const std::vector<int64_t>& dims, uint32_t type,
                      const std::vector<uint8_t>& bytes) {
    Tensor t;
    t.name = name;
    t.dims = dims;
    t.type = type;
    t.bytes = bytes;
    tensors_.push_back(std::move(t));
  }

  static void append_bytes(std::string& out, const std::vector<uint8_t>& v) {
    out.append(reinterpret_cast<const char*>(v.data()), v.size());
  }
  static void append_text(std::string& out, const std::string& s) { out += s; }

  bool write(const std::string& path) const {
    std::string out;
    out += "GGUF";
    append_bytes(out, u32(version_));
    if (version_ == 1) {
      append_bytes(out, u32(static_cast<uint32_t>(tensors_.size())));
      append_bytes(out, u32(static_cast<uint32_t>(kv_.size())));
    } else {
      append_bytes(out, u64(tensors_.size()));
      append_bytes(out, u64(kv_.size()));
    }
    for (const auto& e : kv_) {
      append_bytes(out, str_bytes(e.key));
      append_bytes(out, u32(e.type));
      if (e.type == 9) {
        append_bytes(out, u32(e.array_elem));
        append_bytes(out, e.value);
      } else {
        append_bytes(out, e.value);
      }
    }
    uint64_t offset = 0;
    for (const auto& t : tensors_) {
      append_bytes(out, str_bytes(t.name));
      append_bytes(out, u32(static_cast<uint32_t>(t.dims.size())));
      for (int64_t d : t.dims) append_bytes(out, u64(static_cast<uint64_t>(d)));
      append_bytes(out, u32(t.type));
      append_bytes(out, u64(offset));
      offset += (t.bytes.size() + 31) & ~static_cast<size_t>(31);
    }
    while (out.size() % alignment_ != 0) out.push_back('\0');
    for (const auto& t : tensors_) {
      out.append(reinterpret_cast<const char*>(t.bytes.data()), t.bytes.size());
      while (out.size() % alignment_ != 0) out.push_back('\0');
    }
    std::ofstream f(path, std::ios::binary);
    f.write(out.data(), static_cast<std::streamsize>(out.size()));
    return f.good();
  }

  /** f16 encoding, for tensors that carry half-precision scales. */
  static uint16_t to_f16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3FF;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
  }

 private:
  struct Entry {
    std::string key;
    uint32_t type;
    std::vector<uint8_t> value;
    uint32_t array_elem;
    std::vector<std::string> strings;
    std::vector<float> floats;
  };
  struct Tensor {
    std::string name;
    std::vector<int64_t> dims;
    uint32_t type;
    std::vector<uint8_t> bytes;
  };

  static std::vector<uint8_t> u32(uint32_t v) {
    std::vector<uint8_t> b(4);
    std::memcpy(b.data(), &v, 4);
    return b;
  }
  static std::vector<uint8_t> u64(uint64_t v) {
    std::vector<uint8_t> b(8);
    std::memcpy(b.data(), &v, 8);
    return b;
  }
  static std::vector<uint8_t> str_bytes(const std::string& s) {
    auto b = u64(s.size());
    b.insert(b.end(), s.begin(), s.end());
    return b;
  }

  uint32_t version_;
  uint32_t alignment_ = 32;
  std::vector<Entry> kv_;
  std::vector<Tensor> tensors_;
};

/** GPT-2's byte → unicode table, duplicated here so the writer can name tokens. */
inline std::vector<std::string> byte_char_table() {
  std::vector<int> used;
  for (int b = '!'; b <= '~'; ++b) used.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) used.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) used.push_back(b);
  std::vector<bool> taken(256, false);
  for (int b : used) taken[b] = true;
  std::vector<uint32_t> cp(256, 0);
  for (int b : used) cp[static_cast<size_t>(b)] = static_cast<uint32_t>(b);
  uint32_t extra = 0;
  for (int b = 0; b < 256; ++b)
    if (!taken[static_cast<size_t>(b)]) cp[static_cast<size_t>(b)] = 256 + extra++;
  std::vector<std::string> out(256);
  for (int b = 0; b < 256; ++b) {
    const uint32_t c = cp[static_cast<size_t>(b)];
    std::string s;
    if (c < 0x80) {
      s.push_back(static_cast<char>(c));
    } else if (c < 0x800) {
      s.push_back(static_cast<char>(0xC0 | (c >> 6)));
      s.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else {
      s.push_back(static_cast<char>(0xE0 | (c >> 12)));
      s.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
      s.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    }
    out[static_cast<size_t>(b)] = s;
  }
  return out;
}

}  // namespace lumen_test
