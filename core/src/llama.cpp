// PROJECT LUMEN AI — core/src/llama.cpp
#include "lumen/llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

#include "lumen/parallel.h"

namespace lumen {
namespace {

constexpr int kTensorsPerLayer = 9;

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

std::string utf8_encode(uint32_t cp) {
  std::string out;
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

/** Decodes one UTF-8 codepoint starting at i; returns length (>=1). */
size_t utf8_decode(const std::string& s, size_t i, uint32_t* cp) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  if (c < 0x80) { *cp = c; return 1; }
  if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
    *cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
    return 2;
  }
  if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
    *cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
          (static_cast<unsigned char>(s[i + 2]) & 0x3F);
    return 3;
  }
  if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
    *cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
          ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
          (static_cast<unsigned char>(s[i + 3]) & 0x3F);
    return 4;
  }
  *cp = c;
  return 1;
}

}  // namespace

// ---------------------------------------------------------------- tokenizer

Gpt2Bpe Gpt2Bpe::from_gguf(const GgufFile& f) {
  Gpt2Bpe t;
  // GPT-2's byte→unicode table: printable ranges map to themselves, the rest
  // map to 256+n. Regenerated here rather than copied as a literal.
  {
    std::vector<int> used;
    for (int b = '!'; b <= '~'; ++b) used.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) used.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) used.push_back(b);
    std::vector<bool> taken(256, false);
    for (int b : used) taken[b] = true;
    std::vector<uint32_t> cp_for_byte(256, 0);
    for (int b : used) cp_for_byte[b] = static_cast<uint32_t>(b);
    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
      if (!taken[b]) cp_for_byte[b] = 256 + extra++;
    }
    t.byte_chars_.resize(256);
    for (int b = 0; b < 256; ++b) {
      t.byte_chars_[b] = utf8_encode(cp_for_byte[b]);
      t.char_to_byte_[cp_for_byte[b]] = static_cast<uint8_t>(b);
    }
  }

  const std::vector<std::string> toks = f.get_str_array("tokenizer.ggml.tokens");
  if (toks.empty()) throw std::runtime_error("GGUF has no tokenizer.ggml.tokens");
  const std::vector<int32_t> types = f.get_i32_array("tokenizer.ggml.token_type");
  t.tokens_.reserve(toks.size());
  for (size_t i = 0; i < toks.size(); ++i) {
    Token tk;
    tk.text = toks[i];
    tk.type = i < types.size() ? types[i] : 1;
    t.tokens_.push_back(tk);
    t.vocab_.emplace(tk.text, static_cast<int32_t>(i));
    if (tk.type == 3 || tk.type == 4) t.special_.emplace(tk.text, static_cast<int32_t>(i));
  }

  const std::vector<std::string> merges = f.get_str_array("tokenizer.ggml.merges");
  for (size_t r = 0; r < merges.size(); ++r) t.ranks_.emplace(merges[r], static_cast<int32_t>(r));
  return t;
}

std::string Gpt2Bpe::token_text(int32_t id) const {
  if (id < 0 || id >= static_cast<int32_t>(tokens_.size())) return "";
  return tokens_[static_cast<size_t>(id)].text;
}

int32_t Gpt2Bpe::find_special(const std::string& literal) const {
  auto it = special_.find(literal);
  return it == special_.end() ? -1 : it->second;
}

std::vector<int32_t> Gpt2Bpe::encode_ordinary(const std::string& text) const {
  std::vector<std::string> symbols;
  symbols.reserve(text.size());
  for (unsigned char c : text) symbols.push_back(byte_chars_[c]);

  // Greedy lowest-rank merges (the standard BPE algorithm).
  while (symbols.size() > 1) {
    int32_t best_rank = INT32_MAX;
    size_t best_at = 0;
    for (size_t i = 0; i + 1 < symbols.size(); ++i) {
      auto it = ranks_.find(symbols[i] + " " + symbols[i + 1]);
      if (it != ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_at = i;
      }
    }
    if (best_rank == INT32_MAX) break;
    symbols[best_at] += symbols[best_at + 1];
    symbols.erase(symbols.begin() + static_cast<long>(best_at) + 1);
  }

  std::vector<int32_t> ids;
  ids.reserve(symbols.size());
  for (const auto& s : symbols) {
    auto it = vocab_.find(s);
    if (it != vocab_.end()) {
      ids.push_back(it->second);
      continue;
    }
    // Byte fallback: "<0xNN>" pieces, which is how llama.cpp stores raw bytes.
    if (s.size() >= 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
      auto bit = vocab_.find(s);
      if (bit != vocab_.end()) {
        ids.push_back(bit->second);
        continue;
      }
    }
    ids.push_back(0);
  }
  return ids;
}

std::vector<int32_t> Gpt2Bpe::encode(const std::string& text) const {
  std::vector<int32_t> out;
  if (special_.empty()) return encode_ordinary(text);

  size_t i = 0, plain_from = 0;
  while (i < text.size()) {
    size_t matched_len = 0;
    int32_t matched_id = -1;
    for (const auto& kv : special_) {
      if (kv.first.size() > matched_len && i + kv.first.size() <= text.size() &&
          text.compare(i, kv.first.size(), kv.first) == 0) {
        matched_len = kv.first.size();
        matched_id = kv.second;
      }
    }
    if (matched_id >= 0) {
      if (i > plain_from) {
        const auto plain = encode_ordinary(text.substr(plain_from, i - plain_from));
        out.insert(out.end(), plain.begin(), plain.end());
      }
      out.push_back(matched_id);
      i += matched_len;
      plain_from = i;
    } else {
      ++i;
    }
  }
  if (plain_from < text.size()) {
    const auto plain = encode_ordinary(text.substr(plain_from));
    out.insert(out.end(), plain.begin(), plain.end());
  }
  return out;
}

std::string Gpt2Bpe::decode(int32_t id) const {
  if (id < 0 || id >= static_cast<int32_t>(tokens_.size())) return "";
  const Token& t = tokens_[static_cast<size_t>(id)];
  if (t.type == 3) return "";  // control tokens are structural, not text
  if (t.type == 6 && t.text.size() == 6 && t.text.compare(0, 3, "<0x") == 0) {
    const int hi = std::stoi(t.text.substr(3, 1), nullptr, 16);
    const int lo = std::stoi(t.text.substr(4, 1), nullptr, 16);
    return std::string(1, static_cast<char>((hi << 4) | lo));
  }
  std::string out;
  for (size_t i = 0; i < t.text.size();) {
    uint32_t cp = 0;
    const size_t len = utf8_decode(t.text, i, &cp);
    auto it = char_to_byte_.find(cp);
    if (it != char_to_byte_.end()) out.push_back(static_cast<char>(it->second));
    else out.append(t.text, i, len);
    i += len;
  }
  return out;
}

std::string Gpt2Bpe::decode(const std::vector<int32_t>& ids) const {
  std::string out;
  for (int32_t id : ids) out += decode(id);
  return out;
}

// -------------------------------------------------------------------- model

LlamaModel LlamaModel::load(const std::string& path, int n_ctx_hint) {
  LlamaModel m;
  m.file_ = GgufFile::open(path);
  const GgufFile& f = m.file_;

  const std::string arch = f.get_str("general.architecture");
  if (arch != "llama") {
    throw std::runtime_error("unsupported architecture '" + arch + "' (this engine runs llama)");
  }
  const std::string p = arch + ".";
  auto need = [&](const std::string& key) {
    if (!f.has(key)) throw std::runtime_error("GGUF missing required key " + key);
    return f.get_int(key);
  };

  m.cfg_.n_vocab = static_cast<int32_t>(need(p + "vocab_size"));
  m.cfg_.n_embd = static_cast<int32_t>(need(p + "embedding_length"));
  m.cfg_.n_head = static_cast<int32_t>(need(p + "attention.head_count"));
  m.cfg_.n_head_kv = static_cast<int32_t>(f.get_int(p + "attention.head_count_kv", m.cfg_.n_head));
  m.cfg_.n_layer = static_cast<int32_t>(need(p + "block_count"));
  m.cfg_.n_ff = static_cast<int32_t>(need(p + "feed_forward_length"));
  m.cfg_.n_ctx_train = static_cast<int32_t>(f.get_int(p + "context_length", 2048));
  m.cfg_.rms_eps = static_cast<float>(f.get_float(p + "attention.layer_norm_rms_epsilon", 1e-5));
  m.cfg_.rope_theta = f.get_float(p + "rope.freq_base", 10000.0);
  m.cfg_.head_dim = m.cfg_.n_embd / m.cfg_.n_head;
  if (m.cfg_.head_dim * m.cfg_.n_head != m.cfg_.n_embd)
    throw std::runtime_error("embedding length is not divisible by head count");
  if (m.cfg_.n_head % m.cfg_.n_head_kv != 0)
    throw std::runtime_error("head_count is not a multiple of head_count_kv");

  m.tok_ = Gpt2Bpe::from_gguf(f);
  m.cfg_.bos = static_cast<int32_t>(f.get_int("tokenizer.ggml.bos_token_id", 1));
  m.cfg_.eos = static_cast<int32_t>(f.get_int("tokenizer.ggml.eos_token_id", 2));
  // Context policy: never more than the model was trained for, never more than
  // the caller asked for, and never the full training context by default (that
  // is where a phone runs out of memory). 512 positions is ~22 MiB of KV cache
  // for SmolLM2-135M and is plenty for a chat turn.
  {
    const int cap = n_ctx_hint > 0 ? n_ctx_hint : 512;
    m.cfg_.n_ctx = std::max(64, std::min(std::min(m.cfg_.n_ctx_train, cap), 8192));
  }

  // Validate/collect the per-layer tensors up front: a missing tensor should be
  // a load error with its name, not a crash inside the first forward pass.
  m.layer_tensor_.assign(static_cast<size_t>(m.cfg_.n_layer * kTensorsPerLayer), -1);
  const char* slots[kTensorsPerLayer] = {
      "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
      "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight",
      "ffn_down.weight"};
  const auto& all = f.tensors();
  for (int l = 0; l < m.cfg_.n_layer; ++l) {
    for (int s = 0; s < kTensorsPerLayer; ++s) {
      const std::string name = "blk." + std::to_string(l) + "." + slots[s];
      for (size_t i = 0; i < all.size(); ++i) {
        if (all[i].name == name) {
          m.layer_tensor_[static_cast<size_t>(l * kTensorsPerLayer + s)] = static_cast<int>(i);
          break;
        }
      }
      if (m.layer_tensor_[static_cast<size_t>(l * kTensorsPerLayer + s)] < 0)
        throw std::runtime_error("GGUF missing tensor " + name);
    }
  }
  for (const char* name : {"token_embd.weight", "output_norm.weight"}) {
    if (!f.find(name)) throw std::runtime_error(std::string("GGUF missing tensor ") + name);
  }

  // Allocate activation buffers and an empty KV cache.
  const int n = m.cfg_.n_embd, kv = m.cfg_.n_head_kv * m.cfg_.head_dim;
  const int ff = m.cfg_.n_ff;
  m.x_.resize(n);
  m.h_.resize(n);
  m.q_.resize(n);
  m.k_.resize(kv);
  m.v_.resize(kv);
  m.attn_out_.resize(n);
  m.ctx_.resize(n);
  m.gate_.resize(ff);
  m.up_.resize(ff);
  m.act_.resize(ff);
  m.ffn_out_.resize(n);
  m.logits_.resize(m.cfg_.n_vocab);
  const size_t per_layer = static_cast<size_t>(m.cfg_.n_ctx) * kv;
  const double kv_mb = static_cast<double>(per_layer * m.cfg_.n_layer) * sizeof(float) * 2.0 /
                       (1024.0 * 1024.0);
  try {
    m.k_cache_.assign(per_layer * m.cfg_.n_layer, 0.0f);
    m.v_cache_.assign(per_layer * m.cfg_.n_layer, 0.0f);
  } catch (const std::bad_alloc&) {
    throw std::runtime_error(
        "not enough memory for a " + std::to_string(m.cfg_.n_ctx) + "-token KV cache (" +
        std::to_string(static_cast<int>(kv_mb)) + " MiB). Close other apps or load with a " +
        "smaller context.");
  }

  // Norm weights are tiny and used every token: dequantise once.
  for (const auto& t : f.tensors()) {
    const bool is_norm = t.name.find("_norm.weight") != std::string::npos;
    if (is_norm) m.small_[t.name] = f.dequantise(t);
  }
  return m;
}

const float* LlamaModel::norm_weights(const std::string& name) {
  auto it = small_.find(name);
  if (it == small_.end()) throw std::runtime_error("missing norm tensor " + name);
  return it->second.data();
}

void LlamaModel::reset() {
  std::fill(k_cache_.begin(), k_cache_.end(), 0.0f);
  std::fill(v_cache_.begin(), v_cache_.end(), 0.0f);
}

void LlamaModel::rmsnorm(const float* x, const float* w, float* out, int n) const {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
  const float scale = 1.0f / std::sqrt(static_cast<float>(sum / n) + cfg_.rms_eps);
  for (int i = 0; i < n; ++i) out[i] = x[i] * scale * w[i];
}

void LlamaModel::matvec(const GgufTensor& w, const float* x, float* y) const {
  const int64_t rows = w.rows(), cols = w.cols();
  auto work = [&](int begin, int end) {
    std::vector<float> row(static_cast<size_t>(cols));
    for (int r = begin; r < end; ++r) {
      file_.dequantise_row(w, r, row.data());
      double acc = 0.0;
      for (int64_t c = 0; c < cols; ++c) acc += static_cast<double>(row[c]) * x[c];
      y[r] = static_cast<float>(acc);
    }
  };
  if (parallel_worth_it(static_cast<int>(rows), static_cast<double>(rows) * cols)) {
    parallel_for(static_cast<int>(rows), work);
  } else {
    work(0, static_cast<int>(rows));
  }
}

void LlamaModel::rope(float* v, int n_heads, int pos) const {
  const int hd = cfg_.head_dim;
  const int half = hd / 2;
  for (int h = 0; h < n_heads; ++h) {
    float* head = v + static_cast<size_t>(h) * hd;
    for (int i = 0; i < half; ++i) {
      const double freq =
          std::pow(cfg_.rope_theta, -2.0 * static_cast<double>(i) / static_cast<double>(hd));
      const double angle = static_cast<double>(pos) * freq;
      const float c = static_cast<float>(std::cos(angle));
      const float s = static_cast<float>(std::sin(angle));
      const float a = head[i], b = head[i + half];
      head[i] = a * c - b * s;
      head[i + half] = a * s + b * c;
    }
  }
}

void LlamaModel::attention(int layer, int pos, const float* q, float* out) const {
  const int hd = cfg_.head_dim;
  const int kv_dim = cfg_.n_head_kv * hd;
  const int group = cfg_.n_head / cfg_.n_head_kv;
  const size_t layer_stride = static_cast<size_t>(cfg_.n_ctx) * kv_dim;
  const float* kc = k_cache_.data() + static_cast<size_t>(layer) * layer_stride;
  const float* vc = v_cache_.data() + static_cast<size_t>(layer) * layer_stride;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

  std::vector<float> scores(static_cast<size_t>(pos) + 1);
  for (int h = 0; h < cfg_.n_head; ++h) {
    const int kvh = h / group;
    const float* qh = q + static_cast<size_t>(h) * hd;
    float max_score = -INFINITY;
    for (int t = 0; t <= pos; ++t) {
      const float* kt = kc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * hd;
      double acc = 0.0;
      for (int i = 0; i < hd; ++i) acc += static_cast<double>(qh[i]) * kt[i];
      scores[static_cast<size_t>(t)] = static_cast<float>(acc) * scale;
      max_score = std::max(max_score, scores[static_cast<size_t>(t)]);
    }
    double denom = 0.0;
    for (int t = 0; t <= pos; ++t) {
      const float e = std::exp(scores[static_cast<size_t>(t)] - max_score);
      scores[static_cast<size_t>(t)] = e;
      denom += e;
    }
    const float inv = static_cast<float>(1.0 / denom);
    float* oh = out + static_cast<size_t>(h) * hd;
    std::fill(oh, oh + hd, 0.0f);
    for (int t = 0; t <= pos; ++t) {
      const float wgt = scores[static_cast<size_t>(t)] * inv;
      const float* vt = vc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * hd;
      for (int i = 0; i < hd; ++i) oh[i] += wgt * vt[i];
    }
  }
}

void LlamaModel::forward(int32_t token, int32_t pos, std::vector<float>* logits) {
  if (token < 0 || token >= cfg_.n_vocab) throw std::runtime_error("token id out of range");
  if (pos < 0 || pos >= cfg_.n_ctx) throw std::runtime_error("position past context window");

  const auto& ts = file_.tensors();
  const int n = cfg_.n_embd, kv_dim = cfg_.n_head_kv * cfg_.head_dim;
  const size_t layer_stride = static_cast<size_t>(cfg_.n_ctx) * kv_dim;

  file_.dequantise_row(*file_.find("token_embd.weight"), token, x_.data());

  for (int l = 0; l < cfg_.n_layer; ++l) {
    const int* idx = layer_tensor_.data() + static_cast<size_t>(l * kTensorsPerLayer);
    const std::string prefix = "blk." + std::to_string(l) + ".";

    rmsnorm(x_.data(), norm_weights(prefix + "attn_norm.weight"), h_.data(), n);
    matvec(ts[idx[1]], h_.data(), q_.data());
    matvec(ts[idx[2]], h_.data(), k_.data());
    matvec(ts[idx[3]], h_.data(), v_.data());

    rope(q_.data(), cfg_.n_head, pos);
    rope(k_.data(), cfg_.n_head_kv, pos);

    float* kc = k_cache_.data() + static_cast<size_t>(l) * layer_stride;
    float* vc = v_cache_.data() + static_cast<size_t>(l) * layer_stride;
    std::memcpy(kc + static_cast<size_t>(pos) * kv_dim, k_.data(), sizeof(float) * kv_dim);
    std::memcpy(vc + static_cast<size_t>(pos) * kv_dim, v_.data(), sizeof(float) * kv_dim);

    attention(l, pos, q_.data(), ctx_.data());
    matvec(ts[idx[4]], ctx_.data(), attn_out_.data());
    for (int i = 0; i < n; ++i) x_[i] += attn_out_[i];

    rmsnorm(x_.data(), norm_weights(prefix + "ffn_norm.weight"), h_.data(), n);
    matvec(ts[idx[6]], h_.data(), gate_.data());
    matvec(ts[idx[7]], h_.data(), up_.data());
    for (int i = 0; i < cfg_.n_ff; ++i) act_[i] = silu(gate_[i]) * up_[i];
    matvec(ts[idx[8]], act_.data(), ffn_out_.data());
    for (int i = 0; i < n; ++i) x_[i] += ffn_out_[i];
  }

  rmsnorm(x_.data(), norm_weights("output_norm.weight"), h_.data(), n);
  const GgufTensor* head = file_.find("output.weight");
  if (!head) head = file_.find("token_embd.weight");  // tied embeddings
  matvec(*head, h_.data(), logits_.data());
  if (logits) *logits = logits_;
}

std::string LlamaModel::generate(const std::string& prompt, int max_tokens, float temperature,
                                 int top_k, uint64_t seed,
                                 const std::function<void(const std::string&)>& on_piece,
                                 const std::function<bool()>& should_stop) {
  const auto started = std::chrono::steady_clock::now();
  reset();
  std::vector<int32_t> ids = tok_.encode(prompt);
  if (ids.empty()) ids.push_back(cfg_.bos);
  last_prompt_tokens_ = static_cast<int>(ids.size());

  std::vector<float> logits;
  int pos = 0;
  for (size_t i = 0; i < ids.size(); ++i, ++pos) {
    if (pos >= cfg_.n_ctx) throw std::runtime_error("prompt exceeds the context window");
    forward(ids[i], pos, &logits);
  }

  std::mt19937_64 rng(seed);
  std::string out;
  int produced = 0;
  for (int step = 0; step < max_tokens; ++step) {
    if (should_stop && should_stop()) break;
    // top-k + temperature sampling over the current logits.
    std::vector<int32_t> order(static_cast<size_t>(cfg_.n_vocab));
    for (int i = 0; i < cfg_.n_vocab; ++i) order[static_cast<size_t>(i)] = i;
    const int k = std::max(1, std::min(top_k, cfg_.n_vocab));
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    std::vector<float> probs(static_cast<size_t>(k));
    float max_l = logits[order[0]];
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
      const float e = std::exp((logits[order[static_cast<size_t>(i)]] - max_l) /
                               std::max(temperature, 1e-3f));
      probs[static_cast<size_t>(i)] = e;
      sum += e;
    }
    std::uniform_real_distribution<double> dist(0.0, sum);
    double pick = dist(rng);
    int chosen = k - 1;
    for (int i = 0; i < k; ++i) {
      pick -= probs[static_cast<size_t>(i)];
      if (pick <= 0.0) { chosen = i; break; }
    }
    const int32_t next = order[static_cast<size_t>(chosen)];
    if (next == cfg_.eos) break;
    // Chat models end a turn with a control token (<|im_end|>, <|endoftext|>, …).
    // Emitting those as text would be wrong and would make the model ramble into
    // the next turn, so generation stops on any control token.
    if (next < static_cast<int32_t>(tok_.tokens().size()) &&
        tok_.tokens()[static_cast<size_t>(next)].type == 3) {
      break;
    }
    const std::string piece = tok_.decode(next);
    out += piece;
    if (on_piece && !piece.empty()) on_piece(piece);
    ++produced;
    if (pos >= cfg_.n_ctx - 1) break;
    forward(next, pos, &logits);
    ++pos;
  }

  last_generated_tokens_ = produced;
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  last_tok_per_sec_ = secs > 0 ? (produced + last_prompt_tokens_) / secs : 0.0;
  return out;
}

}  // namespace lumen
