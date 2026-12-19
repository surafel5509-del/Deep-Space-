// PROJECT LUMEN AI — core/src/serialize.cpp
#include "lumen/serialize.h"

#include <cstring>
#include <fstream>
#include <unordered_map>
#include <vector>

namespace lumen {
namespace {

constexpr char kMagic[4] = {'L', 'U', 'M', 'N'};
constexpr u32 kVersion = 2;

class Writer {
 public:
  explicit Writer(const std::string& path) : f_(path, std::ios::binary) {
    LUMEN_CHECK(f_.good(), "cannot open for writing: " + path);
  }
  template <typename T>
  void pod(const T& v) {
    f_.write(reinterpret_cast<const char*>(&v), sizeof(T));
  }
  void bytes(const void* p, size_t n) {
    f_.write(static_cast<const char*>(p), static_cast<std::streamsize>(n));
  }
  void str(const std::string& s) {
    pod(static_cast<u32>(s.size()));
    bytes(s.data(), s.size());
  }
  void tensor(const Tensor& t) {
    pod(static_cast<u32>(t.rank()));
    for (int d : t.shape) pod(static_cast<i32>(d));
    bytes(t.data.data(), t.data.size() * sizeof(float));
  }
  bool ok() const { return f_.good(); }

 private:
  std::ofstream f_;
};

class Reader {
 public:
  explicit Reader(const std::string& path) : f_(path, std::ios::binary) {
    LUMEN_CHECK(f_.good(), "cannot open for reading: " + path);
  }
  template <typename T>
  T pod() {
    T v{};
    f_.read(reinterpret_cast<char*>(&v), sizeof(T));
    LUMEN_CHECK(f_.gcount() == static_cast<std::streamsize>(sizeof(T)), "unexpected end of file");
    return v;
  }
  void bytes(void* p, size_t n) {
    f_.read(static_cast<char*>(p), static_cast<std::streamsize>(n));
    LUMEN_CHECK(static_cast<size_t>(f_.gcount()) == n, "unexpected end of file");
  }
  std::string str() {
    const u32 n = pod<u32>();
    LUMEN_CHECK(n < (1u << 20), "corrupt string length");
    std::string s(n, '\0');
    if (n) bytes(&s[0], n);
    return s;
  }
  Tensor tensor() {
    const u32 rank = pod<u32>();
    LUMEN_CHECK(rank > 0 && rank <= 4, "corrupt tensor rank");
    std::vector<int> shape(rank);
    int numel = 1;
    for (u32 i = 0; i < rank; ++i) {
      shape[i] = static_cast<int>(pod<i32>());
      numel *= shape[i];
    }
    Tensor t(shape);
    bytes(t.data.data(), static_cast<size_t>(numel) * sizeof(float));
    return t;
  }

 private:
  std::ifstream f_;
};

void write_config(Writer& w, const LumenLiteConfig& c) {
  w.pod(static_cast<i32>(c.vocab_size));
  w.pod(static_cast<i32>(c.d_model));
  w.pod(static_cast<i32>(c.n_heads));
  w.pod(static_cast<i32>(c.n_layers));
  w.pod(static_cast<i32>(c.block_size));
  w.pod(static_cast<i32>(c.mlp_mult));
  w.pod(c.dropout);
  w.pod(static_cast<u8>(c.tie_embeddings ? 1 : 0));
  w.pod(c.init_std);
}

LumenLiteConfig read_config(Reader& r) {
  LumenLiteConfig c;
  c.vocab_size = static_cast<int>(r.pod<i32>());
  c.d_model = static_cast<int>(r.pod<i32>());
  c.n_heads = static_cast<int>(r.pod<i32>());
  c.n_layers = static_cast<int>(r.pod<i32>());
  c.block_size = static_cast<int>(r.pod<i32>());
  c.mlp_mult = static_cast<int>(r.pod<i32>());
  c.dropout = r.pod<float>();
  c.tie_embeddings = r.pod<u8>() != 0;
  c.init_std = r.pod<float>();
  return c;
}

void write_state(Writer& w, const TrainState& s) {
  w.pod(static_cast<i32>(s.step));
  w.pod(static_cast<i64>(s.tokens_seen));
  w.pod(static_cast<u64>(s.rng_state));
  w.pod(static_cast<double>(s.best_val_loss));
  w.str(s.note);
}

TrainState read_state(Reader& r) {
  TrainState s;
  s.step = static_cast<int>(r.pod<i32>());
  s.tokens_seen = r.pod<i64>();
  s.rng_state = r.pod<u64>();
  s.best_val_loss = r.pod<double>();
  s.note = r.str();
  return s;
}

}  // namespace

void save_checkpoint(const std::string& path, LumenLiteModel& model, const Adam* optimizer,
                     const TrainState& state) {
  Writer w(path);
  w.bytes(kMagic, 4);
  w.pod(kVersion);
  write_config(w, model.cfg);
  write_state(w, state);

  auto params = model.params();
  w.pod(static_cast<u32>(params.size()));
  for (const Param& p : params) {
    w.str(p.name);
    w.tensor(*p.value);
  }

  if (optimizer) {
    const auto m = optimizer->state_m();
    const auto v = optimizer->state_v();
    const bool full = m.size() == params.size() && v.size() == params.size();
    w.pod(static_cast<u8>(full ? 1 : 0));
    if (full) {
      w.pod(static_cast<u64>(optimizer->step_count()));
      for (size_t i = 0; i < m.size(); ++i) w.tensor(m[i]);
      for (size_t i = 0; i < v.size(); ++i) w.tensor(v[i]);
    }
  } else {
    w.pod(static_cast<u8>(0));
  }
  LUMEN_CHECK(w.ok(), "write failed: " + path);
}

std::unique_ptr<LumenLiteModel> load_checkpoint(const std::string& path, LumenLiteConfig* cfg_out,
                                                TrainState* state_out, Adam* optimizer_out) {
  Reader r(path);
  char magic[4];
  r.bytes(magic, 4);
  LUMEN_CHECK(std::memcmp(magic, kMagic, 4) == 0, "not a LUMEN checkpoint");
  const u32 version = r.pod<u32>();
  LUMEN_CHECK(version == kVersion, "unsupported checkpoint version " + std::to_string(version));

  LumenLiteConfig cfg = read_config(r);
  const TrainState state = read_state(r);

  Pcg32 rng(1234, 1);  // values are overwritten below; seed only allocates
  auto model = std::make_unique<LumenLiteModel>(cfg, rng);

  std::unordered_map<std::string, Param> by_name;
  for (const Param& p : model->params()) by_name[p.name] = p;

  const u32 count = r.pod<u32>();
  LUMEN_CHECK(count == by_name.size(), "parameter count mismatch: file " +
                                           std::to_string(count) + " vs model " +
                                           std::to_string(by_name.size()));
  for (u32 i = 0; i < count; ++i) {
    const std::string name = r.str();
    Tensor t = r.tensor();
    auto it = by_name.find(name);
    LUMEN_CHECK(it != by_name.end(), "unknown parameter in checkpoint: " + name);
    LUMEN_CHECK(it->second.value->numel() == t.numel(), "shape mismatch for " + name);
    it->second.value->data = std::move(t.data);
  }

  if (optimizer_out) {
    const u8 has_opt = r.pod<u8>();
    if (has_opt) {
      const u64 step_count = r.pod<u64>();
      std::vector<Tensor> m(count), v(count);
      for (u32 i = 0; i < count; ++i) m[i] = r.tensor();
      for (u32 i = 0; i < count; ++i) v[i] = r.tensor();
      optimizer_out->load_state(m, v);
      optimizer_out->set_step_count(step_count);
    }
  }

  if (cfg_out) *cfg_out = cfg;
  if (state_out) *state_out = state;
  return model;
}

CheckpointInfo inspect_checkpoint(const std::string& path) {
  Reader r(path);
  char magic[4];
  r.bytes(magic, 4);
  LUMEN_CHECK(std::memcmp(magic, kMagic, 4) == 0, "not a LUMEN checkpoint");
  CheckpointInfo info;
  const u32 version = r.pod<u32>();
  LUMEN_CHECK(version == kVersion, "unsupported checkpoint version");
  info.cfg = read_config(r);
  info.state = read_state(r);
  const u32 count = r.pod<u32>();
  for (u32 i = 0; i < count; ++i) {
    (void)r.str();
    Tensor t = r.tensor();
    info.num_params += t.numel();
  }
  const u8 has_opt = r.pod<u8>();
  info.has_optimizer = has_opt != 0;
  return info;
}

}  // namespace lumen
