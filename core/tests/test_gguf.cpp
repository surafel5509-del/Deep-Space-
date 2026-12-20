// PROJECT LUMEN AI — core/tests/test_gguf.cpp
//
// GGUF reading, Llama inference and BPE tokenisation, checked against
// hand-constructed files and an independent reference implementation.
#include <cstdio>
#include <vector>

#include "gguf_builder.h"
#include "lumen/gguf.h"
#include "lumen/llama.h"
#include "lumen/rng.h"
#include "test_framework.h"

using namespace lumen;

namespace {

std::string temp_path(const char* name) {
  std::string p = "/tmp/lumen_test_";
  p += name;
  p += ".gguf";
  return p;
}

struct TinyModel {
  int n_vocab = 32, n_embd = 16, n_head = 4, n_head_kv = 2, n_layer = 2, n_ff = 32, n_ctx = 64;
  int head_dim() const { return n_embd / n_head; }
  int kv_dim() const { return n_head_kv * head_dim(); }
  std::vector<float> tok_emb, out_norm;
  struct Layer {
    std::vector<float> attn_norm, wq, wk, wv, wo, ffn_norm, gate, up, down;
  };
  std::vector<Layer> layers;
};

TinyModel make_tiny_model(uint32_t seed) {
  TinyModel m;
  Pcg32 rng(seed, 17);
  auto fill = [&](std::vector<float>& v, size_t n, float scale) {
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.normal(0.0f, scale);
  };
  fill(m.tok_emb, static_cast<size_t>(m.n_vocab) * m.n_embd, 0.15f);
  fill(m.out_norm, static_cast<size_t>(m.n_embd), 0.1f);
  m.layers.resize(static_cast<size_t>(m.n_layer));
  const size_t d2 = static_cast<size_t>(m.n_embd) * m.n_embd;
  const size_t kv2 = static_cast<size_t>(m.kv_dim()) * m.n_embd;
  const size_t ff2 = static_cast<size_t>(m.n_ff) * m.n_embd;
  for (auto& l : m.layers) {
    fill(l.attn_norm, static_cast<size_t>(m.n_embd), 0.05f);
    fill(l.ffn_norm, static_cast<size_t>(m.n_embd), 0.05f);
    fill(l.wq, d2, 0.08f);
    fill(l.wk, kv2, 0.08f);
    fill(l.wv, kv2, 0.08f);
    fill(l.wo, d2, 0.08f);
    fill(l.gate, ff2, 0.08f);
    fill(l.up, ff2, 0.08f);
    fill(l.down, static_cast<size_t>(m.n_ff) * m.n_embd, 0.08f);
  }
  return m;
}

void write_tiny_gguf(const TinyModel& m, const std::string& path,
                     const std::vector<std::string>& tokens = {},
                     const std::vector<int32_t>& token_types = {},
                     const std::vector<std::string>& merges = {}) {
  lumen_test::GgufWriter w;
  w.add_str("general.architecture", "llama");
  w.add_str("general.name", "lumen-tiny-test");
  w.add_u32("general.file_type", 0);
  w.add_u32("llama.vocab_size", static_cast<uint32_t>(m.n_vocab));
  w.add_u32("llama.embedding_length", static_cast<uint32_t>(m.n_embd));
  w.add_u32("llama.block_count", static_cast<uint32_t>(m.n_layer));
  w.add_u32("llama.feed_forward_length", static_cast<uint32_t>(m.n_ff));
  w.add_u32("llama.attention.head_count", static_cast<uint32_t>(m.n_head));
  w.add_u32("llama.attention.head_count_kv", static_cast<uint32_t>(m.n_head_kv));
  w.add_u32("llama.context_length", static_cast<uint32_t>(m.n_ctx));
  w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
  w.add_f32("llama.rope.freq_base", 10000.0f);
  w.add_u32("tokenizer.ggml.bos_token_id", 1);
  w.add_u32("tokenizer.ggml.eos_token_id", 2);
  if (!tokens.empty()) {
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_str_array("tokenizer.ggml.tokens", tokens);
    w.add_i32_array("tokenizer.ggml.token_type", token_types);
    if (!merges.empty()) w.add_str_array("tokenizer.ggml.merges", merges);
  }

  const std::vector<int64_t> emb_dims = {m.n_embd, m.n_vocab};
  const std::vector<int64_t> d1 = {m.n_embd};
  const std::vector<int64_t> d2 = {m.n_embd, m.n_embd};
  const std::vector<int64_t> kv2 = {m.n_embd, m.kv_dim()};
  const std::vector<int64_t> ff2 = {m.n_embd, m.n_ff};
  const std::vector<int64_t> down = {m.n_ff, m.n_embd};
  w.add_f32_tensor("token_embd.weight", emb_dims, m.tok_emb);
  w.add_f32_tensor("output_norm.weight", d1, m.out_norm);
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& L = m.layers[static_cast<size_t>(l)];
    const std::string b = "blk." + std::to_string(l) + ".";
    w.add_f32_tensor(b + "attn_norm.weight", d1, L.attn_norm);
    w.add_f32_tensor(b + "attn_q.weight", d2, L.wq);
    w.add_f32_tensor(b + "attn_k.weight", kv2, L.wk);
    w.add_f32_tensor(b + "attn_v.weight", kv2, L.wv);
    w.add_f32_tensor(b + "attn_output.weight", d2, L.wo);
    w.add_f32_tensor(b + "ffn_norm.weight", d1, L.ffn_norm);
    w.add_f32_tensor(b + "ffn_gate.weight", ff2, L.gate);
    w.add_f32_tensor(b + "ffn_up.weight", ff2, L.up);
    w.add_f32_tensor(b + "ffn_down.weight", down, L.down);
  }
  w.add_f32_tensor("output.weight", emb_dims, m.tok_emb);
  CHECK(w.write(path));
}

// ---------------------------------------------------------------------------
// Independent reference forward pass. Deliberately written as plain loops in
// double precision: if this and the engine's float implementation disagree, one
// of them is wrong about the architecture.
std::vector<double> reference_logits(const TinyModel& m, const std::vector<int>& toks) {
  const int n = m.n_embd, hd = m.head_dim(), kv = m.kv_dim();
  const int group = m.n_head / m.n_head_kv;
  std::vector<std::vector<double>> kcache(m.layers.size());
  std::vector<std::vector<double>> vcache(m.layers.size());
  std::vector<double> x;
  auto rms = [&](const std::vector<double>& in, const std::vector<float>& w) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += in[i] * in[i];
    const double s = 1.0 / std::sqrt(ss / n + 1e-5);
    std::vector<double> out(n);
    for (int i = 0; i < n; ++i) out[i] = in[i] * s * w[i];
    return out;
  };
  auto matvec = [](const std::vector<float>& w, const std::vector<double>& v, int rows, int cols) {
    std::vector<double> y(rows, 0.0);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c) y[r] += static_cast<double>(w[r * cols + c]) * v[c];
    return y;
  };

  for (size_t p = 0; p < toks.size(); ++p) {
    const int pos = static_cast<int>(p);
    std::vector<double> h(n);
    for (int i = 0; i < n; ++i) h[i] = m.tok_emb[toks[p] * n + i];
    for (size_t l = 0; l < m.layers.size(); ++l) {
      const auto& L = m.layers[l];
      auto hn = rms(h, L.attn_norm);
      auto q = matvec(L.wq, hn, n, n);
      auto k = matvec(L.wk, hn, kv, n);
      auto v = matvec(L.wv, hn, kv, n);
      auto rope = [&](std::vector<double>& vec, int heads) {
        for (int hh = 0; hh < heads; ++hh)
          for (int i = 0; i < hd / 2; ++i) {
            const double freq = std::pow(10000.0, -2.0 * i / hd);
            const double ang = pos * freq;
            const double c = std::cos(ang), s = std::sin(ang);
            const double a = vec[hh * hd + i], b = vec[hh * hd + i + hd / 2];
            vec[hh * hd + i] = a * c - b * s;
            vec[hh * hd + i + hd / 2] = a * s + b * c;
          }
      };
      rope(q, m.n_head);
      rope(k, m.n_head_kv);
      kcache[l].insert(kcache[l].end(), k.begin(), k.end());
      vcache[l].insert(vcache[l].end(), v.begin(), v.end());
      std::vector<double> ctx(static_cast<size_t>(n), 0.0);
      for (int hh = 0; hh < m.n_head; ++hh) {
        const int kvh = hh / group;
        std::vector<double> scores(p + 1);
        double mx = -1e30;
        for (size_t t = 0; t <= p; ++t) {
          double acc = 0;
          for (int i = 0; i < hd; ++i)
            acc += q[hh * hd + i] * kcache[l][t * kv + kvh * hd + i];
          scores[t] = acc / std::sqrt(static_cast<double>(hd));
          mx = std::max(mx, scores[t]);
        }
        double sum = 0;
        for (size_t t = 0; t <= p; ++t) { scores[t] = std::exp(scores[t] - mx); sum += scores[t]; }
        for (size_t t = 0; t <= p; ++t)
          for (int i = 0; i < hd; ++i)
            ctx[hh * hd + i] += scores[t] / sum * vcache[l][t * kv + kvh * hd + i];
      }
      auto attn_out = matvec(L.wo, ctx, n, n);
      for (int i = 0; i < n; ++i) h[i] += attn_out[i];

      auto hn2 = rms(h, L.ffn_norm);
      auto g = matvec(L.gate, hn2, m.n_ff, n);
      auto u = matvec(L.up, hn2, m.n_ff, n);
      std::vector<double> act(m.n_ff);
      for (int i = 0; i < m.n_ff; ++i) act[i] = (g[i] / (1.0 + std::exp(-g[i]))) * u[i];
      auto down = matvec(L.down, act, n, m.n_ff);
      for (int i = 0; i < n; ++i) h[i] += down[i];
    }
    x = rms(h, m.out_norm);
    if (p + 1 == toks.size()) break;  // logits only for the last position
  }
  return matvec(m.tok_emb, x, m.n_vocab, n);
}

}  // namespace

TEST(half_to_float_matches_known_values) {
  CHECK_NEAR(half_to_float(0x3C00), 1.0f, 0.0);
  CHECK_NEAR(half_to_float(0xBC00), -1.0f, 0.0);
  CHECK_NEAR(half_to_float(0x0000), 0.0f, 0.0);
  CHECK_NEAR(half_to_float(0x3555), 0.33325195f, 1e-7);
  CHECK(std::isinf(half_to_float(0x7C00)));
  CHECK_NEAR(half_to_float(0x0001), 5.9604645e-8f, 1e-12);  // smallest subnormal
}

TEST(gguf_reader_round_trips_metadata_and_f32_tensor) {
  const TinyModel m = make_tiny_model(3);
  const std::string path = temp_path("meta");
  write_tiny_gguf(m, path);

  const GgufFile f = GgufFile::open(path);
  CHECK(f.version() == 3);
  CHECK(f.get_str("general.architecture") == "llama");
  CHECK(f.get_int("llama.block_count") == m.n_layer);
  CHECK(f.get_int("llama.attention.head_count_kv") == m.n_head_kv);
  CHECK_NEAR(f.get_float("llama.rope.freq_base", 0.0), 10000.0, 1e-3);
  const GgufTensor* t = f.find("blk.1.attn_q.weight");
  CHECK(t != nullptr);
  CHECK(t->rows() == m.n_embd && t->cols() == m.n_embd);
  CHECK(t->byte_size() == static_cast<size_t>(m.n_embd) * m.n_embd * 4);
  const std::vector<float> w = f.dequantise(*t);
  CHECK_NEAR(w[5], m.layers[1].wq[5], 0.0);
}

TEST(gguf_q2k_dequantises_to_the_expected_indices) {
  // One Q2_K super-block: 84 bytes, 16 bytes of 4-bit scales + 64 bytes of
  // 2-bit quants + f16 d + f16 dmin. Scales are chosen so a single non-zero
  // quant identifies exactly which output index it lands on, which pins down the
  // bit packing independently of the formula's constants.
  std::vector<uint8_t> block(84, 0);
  for (int i = 0; i < 16; ++i) block[static_cast<size_t>(i)] = 0x11;  // scale 1, min 1
  const uint16_t d_one = lumen_test::GgufWriter::to_f16(1.0f);
  const uint16_t d_zero = lumen_test::GgufWriter::to_f16(0.0f);
  std::memcpy(block.data() + 80, &d_one, 2);
  std::memcpy(block.data() + 82, &d_zero, 2);  // no minimum offset

  auto run = [&](int byte_index, uint8_t value, std::vector<int>& hot) {
    std::vector<uint8_t> b = block;
    b[16 + static_cast<size_t>(byte_index)] = value;
    lumen_test::GgufWriter w;
    w.add_str("general.architecture", "llama");
    w.add_raw_tensor("w", {256, 1}, 10, b);
    const std::string p = temp_path("q2k");
    CHECK(w.write(p));
    const GgufFile f = GgufFile::open(p);
    const std::vector<float> out = f.dequantise(*f.find("w"));
    hot.clear();
    for (int i = 0; i < 256; ++i)
      if (std::fabs(out[static_cast<size_t>(i)]) > 1e-6) hot.push_back(i);
  };

  std::vector<int> hot;
  run(0, 0x01, hot);  // bits 0-1 of qs[0]  → index 0
  CHECK(hot.size() == 1 && hot[0] == 0);
  run(0, 0x04, hot);  // bits 2-3 of qs[0]  → j=1, first 16 → index 32
  CHECK(hot.size() == 1 && hot[0] == 32);
  run(1, 0x40, hot);  // bits 6-7 of qs[1]  → j=3, l=1 → index 97
  CHECK(hot.size() == 1 && hot[0] == 97);
  run(16, 0x01, hot);  // j=0, second 16  → index 16
  CHECK(hot.size() == 1 && hot[0] == 16);
  run(32, 0x01, hot);  // second 128-element half → index 128
  CHECK(hot.size() == 1 && hot[0] == 128);
}

TEST(gguf_q2k_applies_scale_and_min) {
  std::vector<uint8_t> block(84, 0);
  for (int i = 0; i < 16; ++i) block[static_cast<size_t>(i)] = 0x23;  // scale 3, min 2
  const uint16_t d_half = lumen_test::GgufWriter::to_f16(0.5f);
  const uint16_t dmin_q = lumen_test::GgufWriter::to_f16(0.25f);
  std::memcpy(block.data() + 80, &d_half, 2);
  std::memcpy(block.data() + 82, &dmin_q, 2);
  block[16] = 0x01;  // one 1-quant at index 0
  lumen_test::GgufWriter w;
  w.add_str("general.architecture", "llama");
  w.add_raw_tensor("w", {256, 1}, 10, block);
  const std::string p = temp_path("q2k_scale");
  CHECK(w.write(p));
  const GgufFile f = GgufFile::open(p);
  const std::vector<float> out = f.dequantise(*f.find("w"));
  // y = d * scale * q - dmin * min with d=0.5, scale=3, dmin=0.25, min=2
  CHECK_NEAR(out[0], 0.5 * 3 * 1 - 0.25 * 2, 1e-6);
  CHECK_NEAR(out[1], -0.25 * 2, 1e-6);  // q=0 still carries the minimum
}

TEST(llama_forward_matches_independent_reference) {
  const TinyModel m = make_tiny_model(5);
  const std::string path = temp_path("forward");
  std::vector<std::string> tokens(static_cast<size_t>(m.n_vocab), "");
  std::vector<int32_t> types(static_cast<size_t>(m.n_vocab), 1);
  const auto table = lumen_test::byte_char_table();
  for (int i = 0; i < m.n_vocab; ++i) tokens[static_cast<size_t>(i)] = table[static_cast<size_t>(i)];
  types[1] = 3;
  types[2] = 3;
  write_tiny_gguf(m, path, tokens, types);
  LlamaModel model = LlamaModel::load(path);
  CHECK(model.config().n_layer == m.n_layer);
  CHECK(model.config().head_dim == m.head_dim());

  const std::vector<int> toks = {3, 7, 11, 5};
  std::vector<float> logits;
  for (size_t i = 0; i < toks.size(); ++i) model.forward(toks[i], static_cast<int>(i), &logits);

  const std::vector<double> ref = reference_logits(m, toks);
  double max_diff = 0.0, max_abs = 0.0;
  for (int v = 0; v < m.n_vocab; ++v) {
    max_diff = std::max(max_diff, std::fabs(ref[static_cast<size_t>(v)] - logits[static_cast<size_t>(v)]));
    max_abs = std::max(max_abs, std::fabs(ref[static_cast<size_t>(v)]));
  }
  std::printf("      engine vs reference: max |Δlogit| = %.3e (max |logit| %.3f)\n", max_diff, max_abs);
  CHECK(max_diff < 2e-3);
}

TEST(llama_generation_is_deterministic_and_bounded) {
  const TinyModel m = make_tiny_model(9);
  const std::string path = temp_path("generate");
  std::vector<std::string> tokens(static_cast<size_t>(m.n_vocab), "");
  std::vector<int32_t> types(static_cast<size_t>(m.n_vocab), 1);
  const auto table = lumen_test::byte_char_table();
  for (int i = 0; i < 26; ++i) tokens[static_cast<size_t>(i)] = std::string(1, static_cast<char>('a' + i));
  for (int i = 26; i < m.n_vocab; ++i) tokens[static_cast<size_t>(i)] = table[static_cast<size_t>(i)];
  types[1] = 3;  // bos as a control token
  types[2] = 3;  // eos
  write_tiny_gguf(m, path, tokens, types);

  LlamaModel model = LlamaModel::load(path);
  CHECK(model.tokenizer().vocab_size() == m.n_vocab);
  const std::string a = model.generate("abc", 12, 0.7f, 10, 42);
  const std::string b = model.generate("abc", 12, 0.7f, 10, 42);
  CHECK(a == b);                       // same seed, same output
  CHECK(a.size() <= 12 * 4);           // bounded by max_tokens
  CHECK(model.last_generated_tokens() <= 12);
  CHECK(model.last_tokens_per_second() > 0.0);
}

TEST(bpe_tokenizer_encodes_and_decodes) {
  const TinyModel m = make_tiny_model(11);
  const std::string path = temp_path("bpe");
  // ASCII vocabulary. Note index 4: a space is NOT the identity in GPT-2's
  // byte→unicode table (printables start at '!'), it is "Ġ" — the same encoding
  // real SmolLM2 tokens use. Getting this wrong is exactly the bug this test
  // exists to catch: it silently merged the space into the wrong token.
  std::vector<std::string> tokens = {"h",    "e",  "l",   "o",    lumen_test::byte_char_table()[0x20],  "w",
                                     "r",    "d",  "he",  "ll",   "llo", "hello",
                                     "wo",   "rl", "rld", "world", "<|end|>"};
  std::vector<int32_t> types(tokens.size(), 1);
  types.back() = 3;  // control token
  std::vector<std::string> merges = {"h e",   "l l",   "ll o",  "he llo",
                                     "w o",   "r l",   "rl d",  "wo rld"};
  const int n_vocab = static_cast<int>(tokens.size());
  TinyModel small = m;
  small.n_vocab = n_vocab;
  // Rebuild embeddings for the smaller vocabulary.
  small.tok_emb.resize(static_cast<size_t>(n_vocab) * small.n_embd);
  for (size_t i = 0; i < small.tok_emb.size(); ++i)
    small.tok_emb[i] = m.tok_emb[i % m.tok_emb.size()];
  write_tiny_gguf(small, path, tokens, types, merges);

  LlamaModel model = LlamaModel::load(path);
  const Gpt2Bpe& tok = model.tokenizer();
  const auto ids = tok.encode("hello world");
  // "hello" merges fully; " world" is ' w' + o + rld → merges produce "wo" "rld"
  CHECK(ids.size() >= 3);
  CHECK(tok.decode(ids) == "hello world");
  CHECK(tok.find_special("<|end|>") >= 0);
  const auto with_special = tok.encode("he<|end|>");
  CHECK(with_special.back() == tok.find_special("<|end|>"));
  CHECK(tok.decode(with_special) == "he");  // control tokens are structural
}

TEST(gguf_honours_general_alignment) {
  // Some writers pad the data section to 64 bytes. Assuming 32 would shift every
  // weight by a constant offset and produce plausible-looking nonsense.
  const TinyModel m = make_tiny_model(21);
  lumen_test::GgufWriter w;
  w.add_str("general.architecture", "llama");
  w.set_alignment(64);
  w.add_f32_tensor("w", {4, 2}, {0.5f, -1.5f, 2.5f, -3.5f, 4.5f, -5.5f, 6.5f, -7.5f});
  const std::string path = temp_path("align64");
  CHECK(w.write(path));

  const GgufFile f = GgufFile::open(path);
  CHECK(f.get_int("general.alignment") == 64);
  const std::vector<float> out = f.dequantise(*f.find("w"));
  CHECK(out.size() == 8);
  CHECK_NEAR(out[0], 0.5, 0.0);
  CHECK_NEAR(out[7], -7.5, 0.0);
  (void)m;
}

TEST(llama_context_hint_bounds_the_cache) {
  TinyModel m = make_tiny_model(23);
  m.n_ctx = 512;  // a model that advertises a large training context
  const std::string path = temp_path("ctx");
  std::vector<std::string> tokens(static_cast<size_t>(m.n_vocab), "");
  std::vector<int32_t> types(static_cast<size_t>(m.n_vocab), 1);
  const auto table = lumen_test::byte_char_table();
  for (int i = 0; i < m.n_vocab; ++i) tokens[static_cast<size_t>(i)] = table[static_cast<size_t>(i)];
  types[1] = 3;
  types[2] = 3;
  write_tiny_gguf(m, path, tokens, types);

  LlamaModel small = LlamaModel::load(path, 64);
  CHECK(small.config().n_ctx == 64);
  LlamaModel auto_model = LlamaModel::load(path);
  CHECK(auto_model.config().n_ctx <= 512);
  // The KV cache must be proportional to the requested context, not the model's.
  CHECK(small.kv_cache_mb() < auto_model.kv_cache_mb() * 0.5);
  CHECK(small.kv_cache_mb() > 0.0);

  // A prompt longer than the window must be refused, not silently wrapped.
  std::string long_prompt(600, 'a');
  bool threw = false;
  try {
    small.generate(long_prompt, 4, 0.5f, 5, 1);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
}
