// PROJECT LUMEN AI — core/include/lumen/gguf.h
//
// Minimal, exact GGUF reader.
//
// GGUF stores quantised tensors in blocks defined by llama.cpp's ggml. Rather
// than inventing a layout, the dequantisers here are ports of llama.cpp's
// `dequantize_row_*` functions (see core/src/gguf.cpp for the provenance note),
// and the block sizes are asserted at compile time against the documented
// static_asserts in ggml-common.h.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace lumen {

/** ggml tensor types we can decode. Values are the on-disk enum. */
enum class GgmlType : uint32_t {
  F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8,
  Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14,
};

const char* ggml_type_name(GgmlType t);

struct GgufTensor {
  std::string name;
  std::vector<int64_t> dims;  // dims[0] is the element count along a row
  GgmlType type = GgmlType::F32;
  uint64_t offset = 0;  // from the start of the data section
  int64_t rows() const;    // product of dims[1..]
  int64_t cols() const { return dims.empty() ? 0 : dims[0]; }
  int64_t numel() const;
  size_t byte_size() const;
};

class GgufFile {
 public:
  GgufFile() = default;

  /** Reads and parses a GGUF file. Throws std::runtime_error on bad input. */
  static GgufFile open(const std::string& path);

  int version() const { return version_; }
  int64_t tensor_count() const { return static_cast<int64_t>(tensors_.size()); }

  bool has(const std::string& key) const;
  std::string get_str(const std::string& key, const std::string& fallback = "") const;
  int64_t get_int(const std::string& key, int64_t fallback = 0) const;
  double get_float(const std::string& key, double fallback = 0.0) const;
  std::vector<std::string> get_str_array(const std::string& key) const;
  std::vector<int32_t> get_i32_array(const std::string& key) const;
  std::vector<float> get_f32_array(const std::string& key) const;
  /** Keys present, for diagnostics (`lumen gguf --info`). */
  std::vector<std::string> keys() const;

  const GgufTensor* find(const std::string& name) const;
  const std::vector<GgufTensor>& tensors() const { return tensors_; }

  /** Whole tensor as row-major float32 (dims[0] fastest). */
  std::vector<float> dequantise(const GgufTensor& t) const;

  /** Dequantises one row of [rows, cols] into `out` (cols floats). */
  void dequantise_row(const GgufTensor& t, int64_t row, float* out) const;

  /** Bytes actually read from disk. */
  size_t file_bytes() const { return data_.size(); }

 private:
  struct Value {
    uint32_t type = 0;         // gguf metadata type id
    uint32_t array_elem = 0;   // for arrays
    std::vector<uint8_t> bytes;      // scalars/strings: raw content
    std::vector<std::string> strings;
    std::vector<int32_t> ints;
    std::vector<float> floats;
  };

  void parse();

  std::vector<uint8_t> data_;
  std::vector<uint8_t> strings_blob_;  // unused; kept for symmetry
  std::map<std::string, Value> meta_;
  std::vector<GgufTensor> tensors_;
  uint64_t data_start_ = 0;
  int version_ = 0;
};

/** f16 → f32 (exact for normal values, handles subnormals and inf/nan). */
float half_to_float(uint16_t h);

}  // namespace lumen
