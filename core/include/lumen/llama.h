// PROJECT LUMEN AI — core/include/lumen/llama.h
//
// Llama-architecture inference over GGUF checkpoints: RMSNorm, RoPE (NeoX
// pairing), grouped-query attention with a KV cache, SwiGLU feed-forward, and a
// GPT-2-style byte-level BPE tokenizer read from the file's own metadata.
//
// This is inference only. Weights stay in their quantised form on disk/in RAM
// and are dequantised a row at a time inside the matrix-vector product, which is
// what makes a 135M-parameter model fit in a phone's memory: the alternative
// (dequantise everything to float32) would need ~540 MB for this model.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "lumen/gguf.h"

namespace lumen {

struct LlamaConfig {
  int32_t n_vocab = 0;
  int32_t n_embd = 0;
  int32_t n_head = 0;
  int32_t n_head_kv = 0;
  int32_t n_layer = 0;
  int32_t n_ff = 0;
  int32_t n_ctx_train = 0;
  int32_t head_dim = 0;
  int32_t n_ctx = 0;  // runtime context window (<= n_ctx_train)
  float rms_eps = 1e-5f;
  double rope_theta = 10000.0;
  int32_t bos = 1;
  int32_t eos = 2;
};

/** Byte-level BPE exactly as llama.cpp stores it (`tokenizer.ggml.*`). */
class Gpt2Bpe {
 public:
  struct Token {
    std::string text;
    int32_t type = 1;  // 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte
  };

  Gpt2Bpe() = default;
  static Gpt2Bpe from_gguf(const GgufFile& f);

  int vocab_size() const { return static_cast<int>(tokens_.size()); }
  const std::vector<Token>& tokens() const { return tokens_; }
  std::string token_text(int32_t id) const;
  int32_t find_special(const std::string& literal) const;

  /** Encodes text; special tokens are recognised literally and not merged. */
  std::vector<int32_t> encode(const std::string& text) const;

  /** Decodes ids to bytes (invalid UTF-8 sequences are emitted verbatim). */
  std::string decode(const std::vector<int32_t>& ids) const;
  std::string decode(int32_t id) const;

 private:
  std::vector<int32_t> encode_ordinary(const std::string& text) const;

  std::vector<Token> tokens_;
  std::unordered_map<std::string, int32_t> special_;   // literal → id
  std::unordered_map<std::string, int32_t> vocab_;     // token text → id
  std::unordered_map<std::string, int32_t> ranks_;     // "A B" → merge rank
  std::vector<std::string> byte_chars_;                // byte value → unicode char (utf8)
  std::unordered_map<uint32_t, uint8_t> char_to_byte_; // codepoint → byte
};

class LlamaModel {
 public:
  /**
   * Loads a GGUF checkpoint. Throws std::runtime_error with a readable reason.
   *
   * `n_ctx_hint` bounds the KV cache. 0 means "choose safely": the smaller of the
   * model's training context and 512 positions. This matters on a phone — the KV
   * cache for SmolLM2-135M is ~44 KiB per position per model, so using the
   * training context (2048) would reserve 90 MiB on top of the 90 MiB of weights.
   */
  static LlamaModel load(const std::string& path, int n_ctx_hint = 0);

  const LlamaConfig& config() const { return cfg_; }
  const Gpt2Bpe& tokenizer() const { return tok_; }
  const GgufFile& file() const { return file_; }
  /** Bytes of KV cache actually allocated, for the UI to report honestly. */
  double kv_cache_mb() const {
    return (k_cache_.size() + v_cache_.size()) * sizeof(float) / (1024.0 * 1024.0);
  }

  void reset();
  /** Runs one token at `pos` and writes the full vocabulary logits. */
  void forward(int32_t token, int32_t pos, std::vector<float>* logits);

  /** Prompt → completion. Streams decoded pieces to `on_piece` if given. */
  std::string generate(const std::string& prompt, int max_tokens = 128,
                       float temperature = 0.8f, int top_k = 40, uint64_t seed = 1234,
                       const std::function<void(const std::string&)>& on_piece = nullptr,
                       const std::function<bool()>& should_stop = nullptr);

  /** Timing of the last generate() call, for honest UI reporting. */
  double last_tokens_per_second() const { return last_tok_per_sec_; }
  int last_prompt_tokens() const { return last_prompt_tokens_; }
  int last_generated_tokens() const { return last_generated_tokens_; }

 private:
  void matvec(const GgufTensor& w, const float* x, float* y) const;
  void rmsnorm(const float* x, const float* w, float* out, int n) const;
  void rope(float* v, int n_heads, int pos) const;
  void attention(int layer, int pos, const float* q, float* out) const;
  const float* norm_weights(const std::string& name);

  GgufFile file_;
  LlamaConfig cfg_;
  Gpt2Bpe tok_;

  // Small tensors (norms) dequantised once at load.
  std::unordered_map<std::string, std::vector<float>> small_;
  std::vector<int> layer_tensor_;  // 9 tensor indices per layer (indices, not
                                   // pointers: the file is moved on return)

  std::vector<float> k_cache_, v_cache_;  // [n_layer][n_ctx][n_head_kv*head_dim]
  std::vector<float> x_, h_, q_, k_, v_, attn_out_, gate_, up_, act_, ffn_out_, ctx_;
  std::vector<float> logits_;
  mutable std::vector<float> scratch_;

  double last_tok_per_sec_ = 0.0;
  int last_prompt_tokens_ = 0;
  int last_generated_tokens_ = 0;
};

}  // namespace lumen
