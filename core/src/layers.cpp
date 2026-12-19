// PROJECT LUMEN AI — core/src/layers.cpp
#include "lumen/layers.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace lumen {

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------
void Module::zero_grad() {
  for (const Param& p : all_params()) p.grad->zero_();
}

// ---------------------------------------------------------------------------
// Dense
// ---------------------------------------------------------------------------
Dense::Dense(int in_features, int out_features, Pcg32& rng, bool use_bias)
    // Initialised in declaration order (W, b, dW, db) to keep -Wreorder quiet.
    : W({out_features, in_features}),
      b({1, use_bias ? out_features : 0}),
      dW({out_features, in_features}),
      db({1, use_bias ? out_features : 0}),
      in_(in_features), out_(out_features), use_bias_(use_bias) {
  // He initialisation is used for hidden layers; the LM head is rescaled by
  // the model. Var = 2/fan_in keeps the forward pass variance O(1).
  const float std = init::he_std(in_features);
  for (float& v : W.data) v = rng.normal(0.0f, std);
  if (use_bias_) b.fill_(0.0f);
}

Tensor Dense::forward(const Tensor& x, int) {
  LUMEN_CHECK(x.rank() == 2 && x.cols() == in_, "Dense input shape mismatch");
  x_cache_ = x;
  Tensor y = matmul_nt(x, W);  // [n,in] x [out,in]^T -> [n,out]
  if (use_bias_) add_row_vector(y, b);
  return y;
}

Tensor Dense::backward(const Tensor& dy) {
  LUMEN_CHECK(dy.rank() == 2 && dy.cols() == out_, "Dense grad shape mismatch");
  const int n = dy.rows();
  // dW[o,i] += sum_b dy[b,o] * x[b,i]
  for (int bi = 0; bi < n; ++bi) {
    const float* g = dy.row(bi);
    const float* xr = x_cache_.row(bi);
    for (int o = 0; o < out_; ++o) {
      const float go = g[o];
      if (go == 0.0f) continue;
      float* wr = dW.row(o);
      for (int i = 0; i < in_; ++i) wr[i] += go * xr[i];
    }
  }
  if (use_bias_) add_row_vector_grad(dy, db);
  return matmul(dy, W);  // [n,out] x [out,in] -> [n,in]
}

std::vector<Param> Dense::params() {
  std::vector<Param> p{{"W", &W, &dW}};
  if (use_bias_) p.push_back({"b", &b, &db});
  return p;
}

// ---------------------------------------------------------------------------
// LayerNorm
// ---------------------------------------------------------------------------
LayerNorm::LayerNorm(int dim, float eps)
    : gamma({dim}, 1.0f), beta({dim}, 0.0f), dgamma({dim}, 0.0f), dbeta({dim}, 0.0f),
      eps_(eps) {}

Tensor LayerNorm::forward(const Tensor& x, int) {
  x_cache_ = x;
  Tensor y;
  layernorm_forward(x, gamma, beta, eps_, y, cache_);
  return y;
}

Tensor LayerNorm::backward(const Tensor& dy) {
  Tensor dx;
  layernorm_backward(dy, x_cache_, gamma, cache_, dx, dgamma, dbeta);
  return dx;
}

std::vector<Param> LayerNorm::params() {
  return {{"gamma", &gamma, &dgamma}, {"beta", &beta, &dbeta}};
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------
Embedding::Embedding(int vocab, int dim, Pcg32& rng, float std)
    : table({vocab, dim}), dtable({vocab, dim}), vocab_(vocab), dim_(dim) {
  for (float& v : table.data) v = rng.normal(0.0f, std);
}

Tensor Embedding::lookup(const std::vector<int>& ids) {
  last_ids_ = ids;
  Tensor out({static_cast<int>(ids.size()), dim_});
  for (size_t r = 0; r < ids.size(); ++r) {
    const int id = ids[r];
    LUMEN_CHECK(id >= 0 && id < vocab_, "embedding id out of range");
    std::copy_n(table.row(id), dim_, out.row(static_cast<int>(r)));
  }
  return out;
}

Tensor Embedding::forward(const Tensor& x, int) {
  std::vector<int> ids(x.data.size());
  for (size_t i = 0; i < x.data.size(); ++i) ids[i] = static_cast<int>(x.data[i]);
  return lookup(ids);
}

Tensor Embedding::backward(const Tensor& dy) {
  LUMEN_CHECK(static_cast<int>(last_ids_.size()) == dy.rows(), "embedding grad mismatch");
  for (int r = 0; r < dy.rows(); ++r) {
    float* trow = dtable.row(last_ids_[r]);
    const float* grow = dy.row(r);
    for (int j = 0; j < dim_; ++j) trow[j] += grow[j];
  }
  return Tensor({0});  // no input gradient: indices are discrete
}

std::vector<Param> Embedding::params() { return {{"table", &table, &dtable}}; }

// ---------------------------------------------------------------------------
// Gelu
// ---------------------------------------------------------------------------
Tensor Gelu::forward(const Tensor& x, int) {
  x_cache_ = x;
  Tensor y = x;
  gelu_forward(y);
  return y;
}

Tensor Gelu::backward(const Tensor& dy) {
  Tensor dx;
  gelu_backward(x_cache_, dy, dx);
  return dx;
}

// ---------------------------------------------------------------------------
// MultiHeadAttention
// ---------------------------------------------------------------------------
MultiHeadAttention::MultiHeadAttention(int d_model, int n_heads, Pcg32& rng, bool use_bias,
                                       bool causal)
    : wq(d_model, d_model, rng, use_bias), wk(d_model, d_model, rng, use_bias),
      wv(d_model, d_model, rng, use_bias), wo(d_model, d_model, rng, use_bias),
      d_model_(d_model), n_heads_(n_heads), head_dim_(d_model / n_heads), causal_(causal) {
  LUMEN_CHECK(d_model % n_heads == 0, "d_model must be divisible by n_heads");
  scale_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));
}

Tensor MultiHeadAttention::forward(const Tensor& x, int seq_len) {
  LUMEN_CHECK(seq_len > 0, "attention needs seq_len");
  LUMEN_CHECK(x.rank() == 2 && x.cols() == d_model_, "attention input shape mismatch");
  const int rows = x.rows();
  LUMEN_CHECK(rows % seq_len == 0, "activation rows not divisible by seq_len");
  batch_ = rows / seq_len;
  seq_ = seq_len;
  x_cache_ = x;

  Tensor qa = wq.forward(x);
  Tensor ka = wk.forward(x);
  Tensor va = wv.forward(x);

  const int nh = n_heads_, hd = head_dim_, T = seq_, B = batch_;
  q_.assign(B * nh, Tensor());
  k_.assign(B * nh, Tensor());
  v_.assign(B * nh, Tensor());
  p_.assign(B * nh, Tensor());
  head_out_.assign(B * nh, Tensor());

  Tensor concat({rows, d_model_});
  for (int b = 0; b < B; ++b) {
    for (int h = 0; h < nh; ++h) {
      const int idx = b * nh + h;
      Tensor q({T, hd}), k({T, hd}), v({T, hd});
      for (int t = 0; t < T; ++t) {
        const int row = b * T + t;
        const int col = h * hd;
        std::copy_n(qa.row(row) + col, hd, q.row(t));
        std::copy_n(ka.row(row) + col, hd, k.row(t));
        std::copy_n(va.row(row) + col, hd, v.row(t));
      }
      Tensor s = matmul_nt(q, k);  // [T,T]
      scale_inplace(s, scale_);
      if (causal_) {
        // Future positions get -inf, so softmax gives them exactly 0. Row i
        // always keeps at least the diagonal, so no row is fully masked.
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < T; ++i)
          for (int j = i + 1; j < T; ++j) s.at(i, j) = neg_inf;
      }
      softmax_rows_inplace(s);
      Tensor o = matmul(s, v);     // [T,hd]
      q_[idx] = q;
      k_[idx] = k;
      v_[idx] = v;
      p_[idx] = s;
      head_out_[idx] = o;
      for (int t = 0; t < T; ++t)
        std::copy_n(o.row(t), hd, concat.row(b * T + t) + h * hd);
    }
  }
  return wo.forward(concat);
}

Tensor MultiHeadAttention::backward(const Tensor& dy) {
  Tensor dconcat = wo.backward(dy);  // [B*T, D]
  const int nh = n_heads_, hd = head_dim_, T = seq_, B = batch_;
  Tensor dQ({B * T, d_model_}), dK({B * T, d_model_}), dV({B * T, d_model_});

  for (int b = 0; b < B; ++b) {
    for (int h = 0; h < nh; ++h) {
      const int idx = b * nh + h;
      const Tensor& p = p_[idx];
      const Tensor& q = q_[idx];
      const Tensor& k = k_[idx];
      const Tensor& v = v_[idx];

      Tensor dO({T, hd});
      for (int t = 0; t < T; ++t)
        std::copy_n(dconcat.row(b * T + t) + h * hd, hd, dO.row(t));

      // dV = P^T dO ; dP = dO V^T
      Tensor dVh = matmul_tn(p, dO);
      Tensor dP = matmul_nt(dO, v);
      Tensor dS = softmax_rows_backward(p, dP);
      scale_inplace(dS, scale_);
      Tensor dQh = matmul(dS, k);
      Tensor dKh = matmul_tn(dS, q);

      for (int t = 0; t < T; ++t) {
        const int row = b * T + t;
        const int col = h * hd;
        for (int d = 0; d < hd; ++d) {
          dQ.at(row, col + d) = dQh.at(t, d);
          dK.at(row, col + d) = dKh.at(t, d);
          dV.at(row, col + d) = dVh.at(t, d);
        }
      }
    }
  }
  Tensor dx = wq.backward(dQ);
  Tensor dx2 = wk.backward(dK);
  Tensor dx3 = wv.backward(dV);
  add_into(dx, dx2);
  add_into(dx, dx3);
  return dx;
}

std::vector<Param> MultiHeadAttention::params() {
  std::vector<Param> out;
  auto push = [&out](const std::string& prefix, const std::vector<Param>& ps) {
    for (const Param& p : ps) out.push_back({prefix + p.name, p.value, p.grad});
  };
  push("wq.", wq.params());
  push("wk.", wk.params());
  push("wv.", wv.params());
  push("wo.", wo.params());
  return out;
}

// ---------------------------------------------------------------------------
// TransformerBlock
// ---------------------------------------------------------------------------
TransformerBlock::TransformerBlock(int d_model, int n_heads, int mlp_mult, float dropout,
                                   Pcg32& rng)
    : ln1(d_model), ln2(d_model), attn(d_model, n_heads, rng), fc1(d_model, d_model * mlp_mult, rng),
      fc2(d_model * mlp_mult, d_model, rng), dropout_p_(dropout),
      rng_(rng.next_u32(), 11) {}

Tensor TransformerBlock::forward(const Tensor& x, int seq_len) {
  x_cache_ = x;
  Tensor n1 = ln1.forward(x, seq_len);
  attn_in_ = n1;
  Tensor a = attn.forward(n1, seq_len);
  dropout_applied_ = training_ && dropout_p_ > 0.0f;
  if (dropout_applied_) dropout_forward(a, dropout_p_, rng_, mask1_);
  Tensor h = add(x, a);
  h_cache_ = h;
  Tensor n2 = ln2.forward(h, seq_len);
  fc1_out_ = fc1.forward(n2, seq_len);
  Tensor g = gelu.forward(fc1_out_, seq_len);
  if (dropout_applied_) dropout_forward(g, dropout_p_, rng_, mask2_);
  Tensor m = fc2.forward(g, seq_len);
  return add(h, m);
}

Tensor TransformerBlock::backward(const Tensor& dy) {
  Tensor dm = dy;
  if (dropout_applied_) dropout_backward(dm, mask2_, dropout_p_);
  Tensor dg = fc2.backward(dm);
  Tensor dfc1 = gelu.backward(dg);
  Tensor dn2 = fc1.backward(dfc1);
  Tensor dh = ln2.backward(dn2);
  add_into(dh, dy);

  Tensor da = dh;
  if (dropout_applied_) dropout_backward(da, mask1_, dropout_p_);
  Tensor dn1 = attn.backward(da);
  Tensor dx = ln1.backward(dn1);
  add_into(dx, dh);
  return dx;
}

void TransformerBlock::set_training(bool t) { training_ = t; }

std::vector<Param> TransformerBlock::params() {
  // Compose child parameter lists with a stable prefix so serialization and
  // the optimizer see a single flat, deterministic ordering.
  std::vector<Param> out;
  auto push = [&out](const std::string& prefix, const std::vector<Param>& ps) {
    for (const Param& p : ps) out.push_back({prefix + p.name, p.value, p.grad});
  };
  push("ln1.", ln1.params());
  push("attn.", attn.params());
  push("ln2.", ln2.params());
  push("fc1.", fc1.params());
  push("fc2.", fc2.params());
  return out;
}

// ---------------------------------------------------------------------------
// LUMEN LITE
// ---------------------------------------------------------------------------
std::string LumenLiteConfig::to_string() const {
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "vocab=%d d_model=%d heads=%d layers=%d block=%d mlp=%d dropout=%.2f tie=%d",
                vocab_size, d_model, n_heads, n_layers, block_size, mlp_mult, dropout,
                tie_embeddings ? 1 : 0);
  return std::string(buf);
}

i64 LumenLiteConfig::approx_param_count() const {
  i64 emb = static_cast<i64>(vocab_size) * d_model + static_cast<i64>(block_size) * d_model;
  i64 attn = static_cast<i64>(4) * d_model * d_model;
  i64 mlp = static_cast<i64>(2) * mlp_mult * d_model * d_model;
  i64 ln = static_cast<i64>(2) * 2 * d_model;
  i64 head = tie_embeddings ? 0 : static_cast<i64>(d_model) * vocab_size;
  return emb + n_layers * (attn + mlp + ln) + 2 * d_model + head;
}

LumenLiteModel::LumenLiteModel(const LumenLiteConfig& c, Pcg32& rng)
    : cfg(c), tok_emb(c.vocab_size, c.d_model, rng, c.init_std),
      pos_emb(c.block_size, c.d_model, rng, c.init_std),
      ln_f(c.d_model), lm_head(c.d_model, c.vocab_size, rng, /*use_bias=*/false) {
  for (int i = 0; i < c.n_layers; ++i)
    blocks.push_back(new TransformerBlock(c.d_model, c.n_heads, c.mlp_mult, c.dropout, rng));
  // GPT-2 style residual scaling: the output projection starts small so the
  // residual stream variance does not grow with depth.
  const float s = 1.0f / std::sqrt(2.0f * static_cast<float>(c.n_layers));
  for (float& v : lm_head.W.data) v *= s;
}

LumenLiteModel::~LumenLiteModel() {
  for (TransformerBlock* b : blocks) delete b;
  blocks.clear();
}

Tensor LumenLiteModel::forward(const Tensor& x, int seq_len) {
  std::vector<int> ids(x.data.size());
  for (size_t i = 0; i < x.data.size(); ++i) ids[i] = static_cast<int>(x.data[i]);
  LUMEN_CHECK(seq_len > 0, "model forward needs seq_len");
  return forward_ids(ids, static_cast<int>(ids.size()) / seq_len, seq_len);
}

Tensor LumenLiteModel::forward_ids(const std::vector<int>& ids, int batch, int seq) {
  LUMEN_CHECK(batch > 0 && seq > 0, "invalid batch/seq");
  LUMEN_CHECK(static_cast<int>(ids.size()) == batch * seq, "token count != batch*seq");
  LUMEN_CHECK(seq <= cfg.block_size, "sequence longer than block_size");
  last_ids_ = ids;
  last_batch_ = batch;
  last_seq_ = seq;

  // Position ids: 0..seq-1 repeated for every sample in the batch.
  last_pos_ids_.resize(ids.size());
  for (int b = 0; b < batch; ++b)
    for (int t = 0; t < seq; ++t) last_pos_ids_[b * seq + t] = t;

  Tensor x = tok_emb.lookup(ids);
  Tensor pos = pos_emb.lookup(last_pos_ids_);
  add_into(x, pos);
  x_cache_ = x;

  if (cfg.tie_embeddings) lm_head.W.data = tok_emb.table.data;

  Tensor h = x;
  for (TransformerBlock* blk : blocks) h = blk->forward(h, seq);
  Tensor hf = ln_f.forward(h, seq);
  return lm_head.forward(hf, seq);
}

Tensor LumenLiteModel::backward(const Tensor& dlogits) {
  Tensor dhf = lm_head.backward(dlogits);
  if (cfg.tie_embeddings) {
    // Shared weights: the embedding table receives the LM head gradient too.
    add_into(tok_emb.dtable, lm_head.dW);
    lm_head.dW.zero_();
  }
  Tensor dh = ln_f.backward(dhf);
  for (int i = static_cast<int>(blocks.size()) - 1; i >= 0; --i)
    dh = blocks[i]->backward(dh);
  pos_emb.backward(dh);
  tok_emb.backward(dh);
  return Tensor({0});
}

float LumenLiteModel::loss(const std::vector<int>& inputs, const std::vector<int>& targets,
                           int batch, int seq, Tensor* dlogits_out, float* acc_out) {
  Tensor logits = forward_ids(inputs, batch, seq);
  Tensor dlogits;
  const float l = cross_entropy_mean(logits, targets, dlogits, acc_out);
  if (dlogits_out) *dlogits_out = dlogits;
  return l;
}

void LumenLiteModel::set_training(bool t) {
  for (auto* b : blocks) b->set_training(t);
}

std::vector<Param> LumenLiteModel::params() {
  std::vector<Param> out;
  out.push_back({"tok_emb.table", &tok_emb.table, &tok_emb.dtable});
  out.push_back({"pos_emb.table", &pos_emb.table, &pos_emb.dtable});
  for (size_t i = 0; i < blocks.size(); ++i) {
    auto bp = blocks[i]->params();
    for (const Param& p : bp)
      out.push_back({"blocks." + std::to_string(i) + "." + p.name, p.value, p.grad});
  }
  out.push_back({"ln_f.gamma", &ln_f.gamma, &ln_f.dgamma});
  out.push_back({"ln_f.beta", &ln_f.beta, &ln_f.dbeta});
  if (!cfg.tie_embeddings) out.push_back({"lm_head.W", &lm_head.W, &lm_head.dW});
  return out;
}

}  // namespace lumen

// ---------------------------------------------------------------------------
// KV-cached inference
// ---------------------------------------------------------------------------
namespace lumen {

void init_kv_cache(KvCache& cache, const LumenLiteConfig& cfg, int capacity) {
  LUMEN_CHECK(capacity > 0 && capacity <= cfg.block_size,
              "cache capacity must be within (0, block_size]");
  cache.capacity = capacity;
  cache.len = 0;
  cache.k.assign(cfg.n_layers, Tensor({capacity, cfg.d_model}));
  cache.v.assign(cfg.n_layers, Tensor({capacity, cfg.d_model}));
}

Tensor MultiHeadAttention::forward_cached_1(const Tensor& x, int pos, Tensor& k_cache,
                                            Tensor& v_cache) {
  LUMEN_CHECK(x.rank() == 2 && x.rows() == 1 && x.cols() == d_model_,
              "forward_cached_1 expects a single position [1, d_model]");
  LUMEN_CHECK(k_cache.rows() > pos, "position exceeds key cache capacity");

  const Tensor qa = wq.forward(x);  // [1, D]
  const Tensor ka = wk.forward(x);
  const Tensor va = wv.forward(x);
  std::copy_n(ka.row(0), d_model_, k_cache.row(pos));
  std::copy_n(va.row(0), d_model_, v_cache.row(pos));

  const int nh = n_heads_, hd = head_dim_;
  Tensor concat({1, d_model_});
  std::vector<double> scores(static_cast<size_t>(pos + 1));
  std::vector<double> probs(static_cast<size_t>(pos + 1));

  for (int h = 0; h < nh; ++h) {
    const int hoff = h * hd;
    const float* q = qa.row(0) + hoff;
    // Scores against every cached key:  s_t = (q . k_t) / sqrt(d_k)
    for (int t = 0; t <= pos; ++t) {
      const float* k = k_cache.row(t) + hoff;
      double acc = 0.0;
      for (int j = 0; j < hd; ++j) acc += static_cast<double>(q[j]) * k[j];
      scores[static_cast<size_t>(t)] = acc * scale_;
    }
    // Stable softmax over the cached window.
    double m = scores[0];
    for (int t = 1; t <= pos; ++t) m = std::max(m, scores[static_cast<size_t>(t)]);
    double sum = 0.0;
    for (int t = 0; t <= pos; ++t) {
      const double e = std::exp(scores[static_cast<size_t>(t)] - m);
      probs[static_cast<size_t>(t)] = e;
      sum += e;
    }
    const double inv_sum = 1.0 / sum;
    float* out = concat.row(0) + hoff;
    for (int j = 0; j < hd; ++j) {
      double acc = 0.0;
      for (int t = 0; t <= pos; ++t)
        acc += probs[static_cast<size_t>(t)] * v_cache.at(t, hoff + j);
      out[j] = static_cast<float>(acc * inv_sum);
    }
  }
  return wo.forward(concat);
}

Tensor TransformerBlock::forward_cached_1(const Tensor& x, int pos, Tensor& k_cache,
                                          Tensor& v_cache) {
  const Tensor n1 = ln1.forward(x);
  const Tensor a = attn.forward_cached_1(n1, pos, k_cache, v_cache);
  Tensor h = add(x, a);  // dropout is an identity at inference time
  const Tensor n2 = ln2.forward(h);
  const Tensor f1 = fc1.forward(n2);
  Tensor g = f1;
  gelu_forward(g);
  const Tensor m = fc2.forward(g);
  return add(h, m);
}

Tensor LumenLiteModel::forward_token(int token_id, int pos, KvCache& cache) {
  LUMEN_CHECK(cache.capacity > 0, "cache not initialised");
  LUMEN_CHECK(pos >= 0 && pos < cfg.block_size, "position out of range");
  LUMEN_CHECK(cache.len == pos, "cache.len must equal the position being decoded");
  LUMEN_CHECK(static_cast<int>(cache.k.size()) == static_cast<int>(blocks.size()),
              "cache layer count does not match the model");

  Tensor x = tok_emb.lookup({token_id});   // [1, D]
  Tensor p = pos_emb.lookup({pos});        // [1, D]
  add_into(x, p);
  if (cfg.tie_embeddings) lm_head.W.data = tok_emb.table.data;

  for (size_t i = 0; i < blocks.size(); ++i)
    x = blocks[i]->forward_cached_1(x, pos, cache.k[i], cache.v[i]);

  const Tensor hf = ln_f.forward(x);
  cache.len = pos + 1;
  return lm_head.forward(hf);
}

}  // namespace lumen
