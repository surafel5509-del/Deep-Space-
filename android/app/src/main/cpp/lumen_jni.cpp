// PROJECT LUMEN AI — android/app/src/main/cpp/lumen_jni.cpp
//
// JNI bridge between the Kotlin app and the C++ engine.
//
// Design: the engine keeps one opaque native "session" per open model, held in
// a jlong. Kotlin never touches raw memory; every call is validated and
// converts to the engine's own types. Training is driven from Kotlin in
// chunks (`trainChunk`) so the UI can show live progress and can pause between
// chunks — a pause is just "stop calling trainChunk", and the checkpoint on
// disk makes it resumable.
//
// Build: the engine sources are compiled into liblumen.so by
// app/src/main/cpp/CMakeLists.txt, so there is no duplicate implementation of
// the maths between desktop and phone.
#include <android/log.h>
#include <jni.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>
#include <sstream>

#include "lumen/bench.h"
#include "lumen/dataset.h"
#include "lumen/layers.h"
#include "lumen/optim.h"
#include "lumen/quantize.h"
#include "lumen/parallel.h"
#include "lumen/gguf.h"
#include "lumen/llama.h"
#include "lumen/serialize.h"
#include "lumen/tokenizer.h"
#include "lumen/trainer.h"

#define LOG_TAG "LumenJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

using namespace lumen;

namespace {

// Keep native allocations inside what a mid-range phone can survive. The Kotlin
// side asks for a profile first and clamps its request to these limits; the
// engine enforces them again because the JNI boundary is not trusted.
// 40M parameters ~ 640 MiB of training state (16 bytes/param). The cap is a
// guard against a typo allocating the phone to death, not a target: the
// templates top out at 6.5M (~103 MiB).
constexpr i64 kMaxParams = 40'000'000;
constexpr int kMaxBatch = 64;
constexpr int kMaxSeq = 512;

struct Session {
  LumenLiteConfig cfg;
  std::unique_ptr<LumenLiteModel> model;
  std::unique_ptr<Adam> opt;
  ByteBpeTokenizer tokenizer;
  TokenDataset train, val;
  TrainState state;
  Pcg32 rng{1, 1};
  LrSchedule* schedule = nullptr;  // owned below
  std::unique_ptr<LrSchedule> sched;
  float grad_clip = 1.0f;
  int total_steps = 1000;
};

Session* session(jlong h) { return reinterpret_cast<Session*>(h); }

// A C++ exception must never cross the JNI boundary: an uncaught one calls
// std::terminate and the app dies with "LUMEN AI has stopped" -- no message, no
// trace, nothing the user can report. Every entry point below is therefore
// wrapped, the message is stored here, and Kotlin reads it via lastError().
std::mutex g_err_mutex;
std::string g_last_error;

void set_error(const std::string& msg) {
  std::lock_guard<std::mutex> lock(g_err_mutex);
  g_last_error = msg;
}
std::string get_error() {
  std::lock_guard<std::mutex> lock(g_err_mutex);
  return g_last_error;
}
void clear_error() { set_error(""); }

std::string jstr(JNIEnv* env, jstring s) {
  if (!s) return {};
  const char* c = env->GetStringUTFChars(s, nullptr);
  std::string out(c ? c : "");
  if (c) env->ReleaseStringUTFChars(s, c);
  return out;
}

jintArray to_jint_array(JNIEnv* env, const std::vector<int>& v) {
  jintArray arr = env->NewIntArray(static_cast<jsize>(v.size()));
  if (!v.empty()) env->SetIntArrayRegion(arr, 0, static_cast<jsize>(v.size()), v.data());
  return arr;
}

jdoubleArray to_jdouble_array(JNIEnv* env, const std::vector<double>& v) {
  jdoubleArray arr = env->NewDoubleArray(static_cast<jsize>(v.size()));
  if (!v.empty()) env->SetDoubleArrayRegion(arr, 0, static_cast<jsize>(v.size()), v.data());
  return arr;
}

/**
 * UTF-8 → Java string, with U+FFFD for invalid sequences.
 *
 * `NewStringUTF` expects *modified* UTF-8 and is undefined on the bytes a
 * language model can emit (byte-level BPE can produce a lone continuation byte),
 * so the conversion is done explicitly.
 */
jstring to_jstring(JNIEnv* env, const std::string& in) {
  std::vector<jchar> out;
  out.reserve(in.size());
  for (size_t i = 0; i < in.size();) {
    const unsigned char c = static_cast<unsigned char>(in[i]);
    uint32_t cp = 0xFFFD;
    size_t len = 1;
    if (c < 0x80) {
      cp = c;
    } else if ((c & 0xE0) == 0xC0 && i + 1 < in.size()) {
      cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(in[i + 1]) & 0x3Fu);
      len = 2;
      if (cp < 0x80) cp = 0xFFFD;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < in.size()) {
      cp = ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(in[i + 1]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(in[i + 2]) & 0x3Fu);
      len = 3;
      if (cp < 0x800) cp = 0xFFFD;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < in.size()) {
      cp = ((c & 0x07u) << 18) | ((static_cast<unsigned char>(in[i + 1]) & 0x3Fu) << 12) |
           ((static_cast<unsigned char>(in[i + 2]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(in[i + 3]) & 0x3Fu);
      len = 4;
      if (cp < 0x10000 || cp > 0x10FFFF) cp = 0xFFFD;
    }
    i += len;
    if (cp >= 0x10000) {  // surrogate pair
      cp -= 0x10000;
      out.push_back(static_cast<jchar>(0xD800 + (cp >> 10)));
      out.push_back(static_cast<jchar>(0xDC00 + (cp & 0x3FF)));
    } else {
      out.push_back(static_cast<jchar>(cp));
    }
  }
  return env->NewString(out.data(), static_cast<jsize>(out.size()));
}

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_ai_lumen_app_engine_NativeEngine_version(JNIEnv* env, jclass) {
  try {  // no C++ exception may escape into the JVM

  return env->NewStringUTF("LUMEN engine 0.1.0 (C++17, float32, CPU)");
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown native error");
    return nullptr;
  }
}

JNIEXPORT jstring JNICALL
Java_ai_lumen_app_engine_NativeEngine_lastError(JNIEnv* env, jclass) {
  return env->NewStringUTF(get_error().c_str());
}


// ---------------------------------------------------------------------- gguf
// Llama-architecture GGUF checkpoints, loaded on demand. The handle is the only
// state: the UI opens a model when the user generates and closes it immediately
// afterwards, because a 135M Q2_K model is ~90 MiB of native memory.

JNIEXPORT jlong JNICALL
Java_ai_lumen_app_engine_NativeEngine_ggufOpen(JNIEnv* env, jclass, jstring path, jint n_ctx) {
  try {
    const std::string p = jstr(env, path);
    // Refuse absurd files before allocating anything: a phone cannot hold a
    // multi-gigabyte checkpoint, and failing here is a message, not a crash.
    std::ifstream probe(p, std::ios::binary | std::ios::ate);
    if (!probe.good()) {
      set_error("cannot open " + p);
      return 0;
    }
    const auto size = static_cast<long long>(probe.tellg());
    probe.close();
    constexpr long long kMaxGgufBytes = 1'500LL * 1024 * 1024;
    if (size <= 0) {
      set_error("file is empty");
      return 0;
    }
    if (size > kMaxGgufBytes) {
      set_error("file is " + std::to_string(size / (1024 * 1024)) +
                " MiB; this device build runs checkpoints up to 1536 MiB");
      return 0;
    }
    auto* model = new lumen::LlamaModel(lumen::LlamaModel::load(p, static_cast<int>(n_ctx)));
    return reinterpret_cast<jlong>(model);
  } catch (const std::bad_alloc&) {
    set_error(
        "not enough memory to load this model. Close other apps, or pick a smaller "
        "quantisation (Q2_K / Q4_0).");
    LOGE("ggufOpen: out of memory");
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("ggufOpen failed: %s", e.what());
    return 0;
  } catch (...) {
    set_error("unknown native error opening GGUF");
    return 0;
  }
}

JNIEXPORT jstring JNICALL
Java_ai_lumen_app_engine_NativeEngine_ggufDescribe(JNIEnv* env, jclass, jlong h) {
  try {
    auto* m = reinterpret_cast<lumen::LlamaModel*>(h);
    if (!m) return nullptr;
    const auto& c = m->config();
    std::ostringstream os;
    os << "llama · " << c.n_layer << " layers · d" << c.n_embd << " · " << c.n_head << " heads ("
       << c.n_head_kv << " kv) · vocab " << c.n_vocab << " · ctx " << c.n_ctx << " · kv "
       << static_cast<int>(m->kv_cache_mb()) << " MiB";
    return to_jstring(env, os.str());
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

JNIEXPORT jstring JNICALL
Java_ai_lumen_app_engine_NativeEngine_ggufGenerate(JNIEnv* env, jclass, jlong h, jstring prompt,
                                                   jint max_tokens, jfloat temperature, jint top_k,
                                                   jlong seed) {
  try {
    auto* m = reinterpret_cast<lumen::LlamaModel*>(h);
    if (!m) {
      set_error("no GGUF model is open");
      return nullptr;
    }
    const std::string text = m->generate(jstr(env, prompt), max_tokens, temperature, top_k,
                                        static_cast<uint64_t>(seed));
    return to_jstring(env, text);
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("ggufGenerate failed: %s", e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown native error during GGUF generation");
    return nullptr;
  }
}

JNIEXPORT jdoubleArray JNICALL
Java_ai_lumen_app_engine_NativeEngine_ggufStats(JNIEnv* env, jclass, jlong h) {
  auto* m = reinterpret_cast<lumen::LlamaModel*>(h);
  if (!m) return nullptr;
  std::vector<double> out{static_cast<double>(m->last_prompt_tokens()),
                          static_cast<double>(m->last_generated_tokens()),
                          m->last_tokens_per_second()};
  return to_jdouble_array(env, out);
}

JNIEXPORT void JNICALL
Java_ai_lumen_app_engine_NativeEngine_ggufClose(JNIEnv*, jclass, jlong h) {
  delete reinterpret_cast<lumen::LlamaModel*>(h);
}

// ------------------------------------------------------------------ threads
// Called once at startup: leave one core for the UI thread.
JNIEXPORT void JNICALL
Java_ai_lumen_app_engine_NativeEngine_setThreads(JNIEnv*, jclass, jint n) {
  set_num_threads(n <= 0 ? 0 : static_cast<int>(n));
}

// ---------------------------------------------------------------- lifecycle
JNIEXPORT jlong JNICALL
Java_ai_lumen_app_engine_NativeEngine_create(JNIEnv* env, jclass, jint vocab, jint d_model,
                                             jint heads, jint layers, jint block, jint mlp,
                                             jfloat dropout, jboolean tie, jlong seed) {
  try {  // no C++ exception may escape into the JVM

  auto* s = new Session();
  s->cfg.vocab_size = vocab;
  s->cfg.d_model = d_model;
  s->cfg.n_heads = heads;
  s->cfg.n_layers = layers;
  s->cfg.block_size = block;
  s->cfg.mlp_mult = mlp;
  s->cfg.dropout = dropout;
  s->cfg.tie_embeddings = tie;
  s->rng = Pcg32(static_cast<u64>(seed), 1);
  s->model = std::make_unique<LumenLiteModel>(s->cfg, s->rng);
  AdamConfig ac;
  ac.lr = 3e-3f;
  ac.weight_decay = 0.01f;
  s->opt = std::make_unique<Adam>(ac);

  ScheduleConfig sc;
  sc.kind = ScheduleKind::LinearWarmupCosine;
  sc.base_lr = 3e-3f;
  sc.min_lr = 1e-4f;
  sc.warmup_frac = 0.05f;
  s->sched = std::make_unique<LrSchedule>(sc);

  if (s->model->num_params() > kMaxParams) {
    LOGE("model too large: %lld params (limit %lld)",
         static_cast<long long>(s->model->num_params()), static_cast<long long>(kMaxParams));
    delete s;
    return 0;
  }
  LOGI("session created: %s params=%lld", s->cfg.to_string().c_str(),
       static_cast<long long>(s->model->num_params()));
  return reinterpret_cast<jlong>(s);
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return 0;
  } catch (...) {
    set_error("unknown native error");
    return 0;
  }
}

JNIEXPORT void JNICALL
Java_ai_lumen_app_engine_NativeEngine_destroy(JNIEnv*, jclass, jlong h) {
  try {
    delete session(h);
  } catch (...) {  // destructors must not throw out of here either
    set_error("session destruction failed");
  }
}

JNIEXPORT jlong JNICALL
Java_ai_lumen_app_engine_NativeEngine_paramCount(JNIEnv*, jclass, jlong h) {
  try {  // no C++ exception may escape into the JVM

  auto* s = session(h);
  return s && s->model ? static_cast<jlong>(s->model->num_params()) : 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return 0;
  } catch (...) {
    set_error("unknown native error");
    return 0;
  }
}

// ------------------------------------------------------------------- corpus
// Trains the byte-level BPE tokenizer on the supplied text, encodes it, and
// builds a chronological train/validation split. Returns {train_tokens,
// val_tokens, vocab_size, bytes_per_token}.
JNIEXPORT jdoubleArray JNICALL
Java_ai_lumen_app_engine_NativeEngine_loadCorpus(JNIEnv* env, jclass, jlong h, jstring text,
                                                 jint vocab_size, jfloat val_frac) {
  try {  // no C++ exception may escape into the JVM

  auto* s = session(h);
  if (!s) return nullptr;
  const std::string corpus = jstr(env, text);
  s->tokenizer.train(corpus, vocab_size);
  s->cfg.vocab_size = s->tokenizer.vocab_size();

  // Rebuild the model if the vocabulary size changed (embeddings depend on it).
  if (s->model && s->model->cfg.vocab_size != s->cfg.vocab_size) {
    s->model = std::make_unique<LumenLiteModel>(s->cfg, s->rng);
  }
  TokenDataset full(s->tokenizer.encode(corpus));
  full.split(val_frac, s->train, s->val);

  const double bpt = s->train.size() > 0
                         ? static_cast<double>(corpus.size()) / (s->train.size() + s->val.size())
                         : 0.0;
  std::vector<double> out{static_cast<double>(s->train.size()), static_cast<double>(s->val.size()),
                          static_cast<double>(s->tokenizer.vocab_size()), bpt};
  return to_jdouble_array(env, out);
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown native error");
    return nullptr;
  }
}

// ------------------------------------------------------------------ training
// Runs `steps` optimiser steps and returns {loss, grad_norm, step, tokens}.
JNIEXPORT jdoubleArray JNICALL
Java_ai_lumen_app_engine_NativeEngine_trainChunk(JNIEnv* env, jclass, jlong h, jint steps,
                                                 jint batch, jint seq_len, jfloat lr,
                                                 jfloat grad_clip, jint total_steps) {
  try {  // no C++ exception may escape into the JVM

  auto* s = session(h);
  if (!s || !s->model || s->train.size() < seq_len + 2) return nullptr;
  batch = std::min(batch, kMaxBatch);
  seq_len = std::min(seq_len, kMaxSeq);

  s->model->set_training(true);
  s->opt->set_lr(lr);
  s->grad_clip = grad_clip;
  s->total_steps = std::max(1, total_steps);

  double last_loss = std::numeric_limits<double>::quiet_NaN();
  double gnorm = 0.0;
  for (int i = 0; i < steps; ++i) {
    const Batch b = s->train.random_batch(batch, seq_len, s->rng);
    Tensor dlogits;
    last_loss = s->model->loss(b.inputs, b.targets, b.batch, b.seq, &dlogits, nullptr);
    s->model->backward(dlogits);
    std::vector<Tensor*> grads;
    for (const Param& p : s->model->params()) grads.push_back(p.grad);
    gnorm = clip_grad_norm(grads, grad_clip);
    s->opt->step(s->model->params());
    s->model->zero_grad();
    s->state.step += 1;
    s->state.tokens_seen += b.tokens();
  }
  std::vector<double> out{last_loss, gnorm, static_cast<double>(s->state.step),
                          static_cast<double>(s->state.tokens_seen)};
  return to_jdouble_array(env, out);
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown native error");
    return nullptr;
  }
}

JNIEXPORT jdouble JNICALL
Java_ai_lumen_app_engine_NativeEngine_validate(JNIEnv*, jclass, jlong h, jint batch, jint seq_len,
                                               jint max_batches) {
  try {  // no C++ exception may escape into the JVM

  auto* s = session(h);
  if (!s || !s->model || s->val.size() < seq_len + 2) return -1.0;
  auto batches = s->val.sequential_batches(std::min(batch, kMaxBatch), std::min(seq_len, kMaxSeq));
  s->model->set_training(false);
  double total = 0.0;
  int used = 0;
  for (const Batch& b : batches) {
    if (used >= max_batches) break;
    total += s->model->loss(b.inputs, b.targets, b.batch, b.seq, nullptr, nullptr);
    ++used;
  }
  s->model->set_training(true);
  return used ? total / used : -1.0;
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return -1.0;
  } catch (...) {
    set_error("unknown native error");
    return -1.0;
  }
}

// ---------------------------------------------------------------- inference
JNIEXPORT jstring JNICALL
Java_ai_lumen_app_engine_NativeEngine_generate(JNIEnv* env, jclass, jlong h, jstring prompt,
                                               jint max_tokens, jfloat temperature, jint top_k,
                                               jlong seed) {
  try {  // no C++ exception may escape into the JVM

  auto* s = session(h);
  if (!s || !s->model) return env->NewStringUTF("");
  std::vector<int> ids = s->tokenizer.encode(jstr(env, prompt));
  if (ids.empty()) ids.push_back(10);
  // Generation is bounded by the context window; ask for at most that many.
  const int limit = std::min<int>(max_tokens, s->cfg.block_size * 4);
  Pcg32 rng(static_cast<u64>(seed), 31);
  s->model->set_training(false);
  const auto out = s->model->generate(ids, limit, temperature, top_k, rng);
  return env->NewStringUTF(s->tokenizer.decode(out).c_str());
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown native error");
    return nullptr;
  }
}

// -------------------------------------------------------------- persistence
JNIEXPORT jboolean JNICALL
Java_ai_lumen_app_engine_NativeEngine_save(JNIEnv* env, jclass, jlong h, jstring path) {
  try {  // no C++ exception may escape into the JVM

  auto* s = session(h);
  if (!s || !s->model) return JNI_FALSE;
  try {
    const std::string p = jstr(env, path);
    save_checkpoint(p, *s->model, s->opt.get(), s->state);
    s->tokenizer.save(p + ".tok");
    return JNI_TRUE;
  } catch (const std::exception& e) {
    LOGE("save failed: %s", e.what());
    return JNI_FALSE;
  }
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return JNI_FALSE;
  } catch (...) {
    set_error("unknown native error");
    return JNI_FALSE;
  }
}

JNIEXPORT jboolean JNICALL
Java_ai_lumen_app_engine_NativeEngine_load(JNIEnv* env, jclass, jlong h, jstring path) {
  try {  // no C++ exception may escape into the JVM

  auto* s = session(h);
  if (!s) return JNI_FALSE;
  try {
    const std::string p = jstr(env, path);
    LumenLiteConfig cfg;
    s->model = load_checkpoint(p, &cfg, &s->state, s->opt.get());
    s->cfg = cfg;
    s->tokenizer.load(p + ".tok");
    return JNI_TRUE;
  } catch (const std::exception& e) {
    LOGE("load failed: %s", e.what());
    return JNI_FALSE;
  }
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return JNI_FALSE;
  } catch (...) {
    set_error("unknown native error");
    return JNI_FALSE;
  }
}

// ------------------------------------------------------------ quantisation
// Post-training weight quantisation. Returns {matrices, mean rel error, max rel
// error}. The weights are replaced by their dequantised reconstruction, so the
// caller can immediately re-validate and measure the real accuracy cost.
JNIEXPORT jdoubleArray JNICALL
Java_ai_lumen_app_engine_NativeEngine_quantize(JNIEnv* env, jclass, jlong h, jint bits) {
  try {  // no C++ exception may escape into the JVM

  auto* s = session(h);
  if (!s || !s->model) return nullptr;
  const ModelQuantReport r = quantize_model_inplace(*s->model, bits);
  std::vector<double> out{static_cast<double>(r.matrices), r.mean_rel_frobenius,
                          r.max_rel_frobenius, r.f32_weight_mb, r.int8_weight_mb};
  return to_jdouble_array(env, out);
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown native error");
    return nullptr;
  }
}

// ---------------------------------------------------------- package export
// The container format lives in the core library (serialize.h) where it is
// unit-tested for bit-exact round-trips; the JNI layer only moves bytes.
JNIEXPORT jlong JNICALL
Java_ai_lumen_app_engine_NativeEngine_exportModel(JNIEnv* env, jclass, jlong h, jstring path) {
  try {  // no C++ exception may escape into the JVM

  auto* s = session(h);
  if (!s || !s->model) return -1;
  try {
    const std::string p = jstr(env, path);
    save_package(p, *s->model, s->opt.get(), s->state, s->tokenizer);
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in.good()) return -1;
    return static_cast<jlong>(in.tellg());
  } catch (const std::exception& e) {
    LOGE("export failed: %s", e.what());
    return -1;
  }
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return 0;
  } catch (...) {
    set_error("unknown native error");
    return 0;
  }
}

JNIEXPORT jboolean JNICALL
Java_ai_lumen_app_engine_NativeEngine_importModel(JNIEnv* env, jclass, jlong h, jstring path) {
  try {  // no C++ exception may escape into the JVM

  auto* s = session(h);
  if (!s) return JNI_FALSE;
  try {
    LumenLiteConfig cfg;
    TrainState st;
    ByteBpeTokenizer tok;
    auto model = load_package(jstr(env, path), &cfg, &st, s->opt.get(), &tok);
    s->model = std::move(model);
    s->cfg = cfg;
    s->state = st;
    s->tokenizer = std::move(tok);
    return JNI_TRUE;
  } catch (const std::exception& e) {
    LOGE("import failed: %s", e.what());
    return JNI_FALSE;
  }
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return JNI_FALSE;
  } catch (...) {
    set_error("unknown native error");
    return JNI_FALSE;
  }
}

// -------------------------------------------------------------- benchmarks
JNIEXPORT jdoubleArray JNICALL
Java_ai_lumen_app_engine_NativeEngine_bench(JNIEnv* env, jclass, jlong h, jint matmul_size,
                                            jint iters) {
  try {  // no C++ exception may escape into the JVM

  std::vector<double> out;
  const BenchRow m = bench_matmul(std::max(16, matmul_size), std::max(1, iters));
  out.push_back(m.ms);
  out.push_back(m.gflops);
  auto* s = session(h);
  if (s && s->model) {
    const BenchRow f = bench_forward(*s->model, 1, std::min(32, s->cfg.block_size), 2);
    out.push_back(f.ms);
    out.push_back(f.extra);  // tokens/s
    out.push_back(training_memory_mb(s->model->num_params()));
  }
  out.push_back(peak_rss_mb());
  return to_jdouble_array(env, out);
  } catch (const std::exception& e) {
    set_error(e.what());
    LOGE("%s failed: %s", __func__, e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown native error");
    return nullptr;
  }
}

}  // extern "C"
