// PROJECT LUMEN AI — core/layers.h
// Neural network modules. Each layer owns its parameters *and* their
// gradients, and implements forward + analytic backward explicitly.
//
// Design note (why explicit backward instead of a dynamic autograd tape):
//   A tape-based engine is flexible but allocates a node per op, which on a
//   low-RAM phone is a large constant factor over the actual math. LUMEN's
//   layer set is small and fixed, so analytic backward is both faster and
//   easier to verify: every layer's gradient is checked against central
//   finite differences on its own, and the composed model is checked again
//   as a whole (core/tests/test_gradients.cpp).
#pragma once

#include <string>
#include <vector>

#include "lumen/ops.h"
#include "lumen/tensor.h"

namespace lumen {

struct Param {
  std::string name;
  Tensor* value;
  Tensor* grad;
};

class Module {
 public:
  virtual ~Module() = default;
  // `seq_len` > 0 tells sequence-aware layers how many rows form one sample
  // (activations are stored flat as [batch * seq_len, dim]).
  virtual Tensor forward(const Tensor& x, int seq_len = 0) = 0;
  virtual Tensor backward(const Tensor& dy) = 0;
  virtual std::vector<Param> params() = 0;
  virtual void set_training(bool) {}

  std::vector<Param> all_params() {
    std::vector<Param> out = params();
    for (Module* c : children_) {
      auto sub = c->all_params();
      out.insert(out.end(), sub.begin(), sub.end());
    }
    return out;
  }
  void zero_grad();
  i64 num_params() {
    i64 n = 0;
    for (const Param& p : all_params()) n += p.value->numel();
    return n;
  }

 protected:
  void add_child(Module* m) { children_.push_back(m); }
  std::vector<Module*> children_;
};

// ---------------------------------------------------------------------------
class Dense : public Module {
 public:
  // W is [out_features, in_features]; y = x W^T + b.
  Dense(int in_features, int out_features, Pcg32& rng, bool use_bias = true);
  Tensor forward(const Tensor& x, int seq_len = 0) override;
  Tensor backward(const Tensor& dy) override;
  std::vector<Param> params() override;

  Tensor W, b, dW, db;

 private:
  int in_, out_;
  bool use_bias_;
  Tensor x_cache_;
};

// ---------------------------------------------------------------------------
class LayerNorm : public Module {
 public:
  LayerNorm(int dim, float eps = 1e-5f);
  Tensor forward(const Tensor& x, int seq_len = 0) override;
  Tensor backward(const Tensor& dy) override;
  std::vector<Param> params() override;

  Tensor gamma, beta, dgamma, dbeta;

 private:
  float eps_;
  Tensor x_cache_;
  LayerNormCache cache_;
};

// ---------------------------------------------------------------------------
class Embedding : public Module {
 public:
  Embedding(int vocab, int dim, Pcg32& rng, float std = 0.02f);
  // ids.size() tokens -> [ids.size(), dim]
  Tensor forward(const Tensor& x, int seq_len = 0) override;
  Tensor lookup(const std::vector<int>& ids);
  Tensor backward(const Tensor& dy) override;
  std::vector<Param> params() override;

  Tensor table, dtable;

 private:
  std::vector<int> last_ids_;
  int vocab_, dim_;
};

// ---------------------------------------------------------------------------
class Gelu : public Module {
 public:
  Tensor forward(const Tensor& x, int seq_len = 0) override;
  Tensor backward(const Tensor& dy) override;
  std::vector<Param> params() override { return {}; }

 private:
  Tensor x_cache_;
};

// ---------------------------------------------------------------------------
// Incremental decoding cache.
//
// One K and one V buffer per layer, each [capacity, d_model], holding the
// head-concatenated projections for the positions decoded so far. Caching turns
// generation from O(T^2) attention work per token into O(T): the new query is
// compared against the cached keys instead of recomputing every key.
struct KvCache {
  int capacity = 0;
  int len = 0;  // positions decoded so far
  std::vector<Tensor> k, v;
  void reset() { len = 0; }
};

struct LumenLiteConfig;  // fwd
void init_kv_cache(KvCache& cache, const LumenLiteConfig& cfg, int capacity);
// NOTE (design constraint, learned the hard way):
// A KV cache cannot be *slid* when the model uses learned absolute position
// embeddings. Shifting rows down by one changes each token's position, so its
// cached K/V (computed with pos_emb[p]) no longer matches what a recomputation
// would produce with pos_emb[p-1]. Measured: logits diverge immediately after
// the first shift, and greedy output diverges one token later.
// Sliding therefore requires relative position encodings (RoPE/ALiBi), which is
// the documented roadmap item; until then generation beyond `block_size` falls
// back to the re-indexing path, which is exactly what the uncached generator
// does.

// ---------------------------------------------------------------------------
// Multi-head self-attention. x: [B*T, D] -> y: [B*T, D].
// Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V, computed per head and
// concatenated; then projected by Wo.
class MultiHeadAttention : public Module {
 public:
  // `causal` masks future positions so position t can only attend to <= t.
  // A decoder-only LM without this mask can copy the token it is predicting,
  // which shows up as an implausibly low training loss (observed 0.20 nats
  // vs 1.07 on validation before this was found and fixed).
  MultiHeadAttention(int d_model, int n_heads, Pcg32& rng, bool use_bias = true,
                     bool causal = true);
  Tensor forward(const Tensor& x, int seq_len = 0) override;
  Tensor backward(const Tensor& dy) override;
  std::vector<Param> params() override;

  // Inference-only path: attends one new position against the cache. Writes the
  // new key/value at row `pos`. No backward is supported here (it is not used
  // during training), and by construction it can only see positions <= pos, so
  // the causal mask is implicit.
  Tensor forward_cached_1(const Tensor& x, int pos, Tensor& k_cache, Tensor& v_cache);

  Dense wq, wk, wv, wo;

 private:
  int d_model_, n_heads_, head_dim_;
  float scale_;
  bool causal_ = true;
  int batch_ = 0, seq_ = 0;
  Tensor x_cache_;
  // Per (batch, head) caches, indexed b * n_heads + h.
  std::vector<Tensor> q_, k_, v_, p_, head_out_;
};

// ---------------------------------------------------------------------------
// Pre-LN transformer block:  h = x + Attn(LN1(x));  y = h + MLP(LN2(h)).
class TransformerBlock : public Module {
 public:
  TransformerBlock(int d_model, int n_heads, int mlp_mult, float dropout, Pcg32& rng);
  Tensor forward(const Tensor& x, int seq_len = 0) override;
  Tensor forward_cached_1(const Tensor& x, int pos, Tensor& k_cache, Tensor& v_cache);
  Tensor backward(const Tensor& dy) override;
  std::vector<Param> params() override;
  void set_training(bool t) override;

  LayerNorm ln1, ln2;
  MultiHeadAttention attn;
  Dense fc1, fc2;
  Gelu gelu;

 private:
  float dropout_p_;
  bool training_ = true;
  bool dropout_applied_ = false;
  Pcg32 rng_;
  std::vector<std::uint8_t> mask1_, mask2_;
  Tensor x_cache_, h_cache_, attn_in_, mlp_in_, fc1_out_, mlp_out_;
};

// ---------------------------------------------------------------------------
// LUMEN LITE: byte-level decoder-only transformer.
struct LumenLiteConfig {
  int vocab_size = 257;
  int d_model = 64;
  int n_heads = 4;
  int n_layers = 2;
  int block_size = 64;
  int mlp_mult = 4;
  float dropout = 0.0f;
  bool tie_embeddings = true;
  float init_std = 0.02f;

  std::string to_string() const;
  i64 approx_param_count() const;
};

class LumenLiteModel : public Module {
 public:
  explicit LumenLiteModel(const LumenLiteConfig& cfg, Pcg32& rng);
  ~LumenLiteModel() override;
  LumenLiteModel(const LumenLiteModel&) = delete;
  LumenLiteModel& operator=(const LumenLiteModel&) = delete;
  // x holds int32 token ids reinterpreted as floats? No: use forward_ids.
  Tensor forward(const Tensor& x, int seq_len = 0) override;
  // ids: row-major [B*T] token ids. Returns logits [B*T, vocab].
  Tensor forward_ids(const std::vector<int>& ids, int batch, int seq);
  Tensor backward(const Tensor& dlogits) override;
  std::vector<Param> params() override;
  void set_training(bool t) override;

  // Convenience: mean CE loss and gradient step input for a batch.
  float loss(const std::vector<int>& inputs, const std::vector<int>& targets,
             int batch, int seq, Tensor* dlogits_out = nullptr, float* acc_out = nullptr);
  // Greedy / temperature sampling helper (see inference.cpp).
  std::vector<int> generate(const std::vector<int>& prompt, int max_new_tokens,
                            float temperature, int top_k, Pcg32& rng);

  // --- KV-cached decoding (single sequence) -------------------------------
  // `pos` must be < block_size and equal to cache.len.
  Tensor forward_token(int token_id, int pos, KvCache& cache);
  // Mathematically equivalent to generate(), but O(T) attention work per token
  // instead of O(T^2). Verified against generate() in test_kv_cache.cpp.
  std::vector<int> generate_cached(const std::vector<int>& prompt, int max_new_tokens,
                                   float temperature, int top_k, Pcg32& rng);

  LumenLiteConfig cfg;
  Embedding tok_emb;
  Embedding pos_emb;  // table over positions, ids 0..block_size-1
  std::vector<TransformerBlock*> blocks;
  LayerNorm ln_f;
  Dense lm_head;

 private:
  Tensor x_cache_;  // [B*T, D] after embedding sum
  std::vector<int> last_ids_;
  std::vector<int> last_pos_ids_;
  int last_batch_ = 0;
  int last_seq_ = 0;
};

}  // namespace lumen
