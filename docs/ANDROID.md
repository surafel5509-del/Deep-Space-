# Android application

The app is a Kotlin/Jetpack-Compose UI over the **same** C++ engine that the CLI and tests
use — compiled to `liblumen.so` by the NDK. There is no second implementation of the maths
for mobile, which is what keeps the validated numerics and the shipped numerics identical.

> **Build status: it compiles and produces an APK — in CI.** This development container has
> no JDK and no Android SDK, so the first compile happened on a GitHub runner
> (`.github/workflows/ci.yml`, job `Android APK`): JDK 17, SDK 34, NDK from the image,
> Gradle 8.7, `gradle :app:assembleDebug`, and the APK is uploaded as the `lumen-apk`
> artifact of every run.
>
> The first real compile found a bug that four rounds of reading did not: `File(context.filesDir)`
> — `java.io.File` has no single-`File` constructor, so `PlaygroundScreen` and `ModelsScreen`
> were both broken. That is the argument for building in CI rather than trusting source review.
>
> Still **not** verified: anything that requires a device or an emulator (the app running, the
> JNI bridge executing, thermal behaviour). Compiling is not the same as working.

## 0. Getting the APK

Every push runs `.github/workflows/ci.yml`, whose `Android APK` job builds both
variants and uploads them as the `lumen-apk` artifact:

| Variant | Size | dex files | Native libs |
|---|---|---|---|
| `app-release.apk` (minified, dev-signed) | **4.2 MB** | 1 | `arm64-v8a`, `armeabi-v7a`, `x86_64` |
| `app-debug.apk` | 18 MB | 7 | same |

Download it from the repository's **Actions → CI → latest run → Artifacts → lumen-apk**
(GitHub requires a login for artifacts, so the file is not committed to the repo).

The release APK is signed with the debug key on purpose: it installs with
`adb install app-release.apk` and makes no claim to be a store build. R8 runs with
`proguard-rules.pro`, which keeps `NativeEngine` and every `native` method — renaming those
would break JNI symbol lookup at runtime while still compiling, i.e. a bug that would only
appear on a device.

## 0b. Installing on a real phone

If the installer shows the app icon and then says **"App not installed"**, the
package was parsed and then rejected. In order of likelihood:

| Cause | Symptom | Fix in this repo |
|---|---|---|
| The phone is 32-bit (`armeabi-v7a`) and the APK only had `arm64-v8a` | rejected with no explanation | **fixed**: `abiFilters` now includes `armeabi-v7a` |
| Android older than 8.0 (`minSdk 26`) | rejected | **fixed**: `minSdk 24` (Android 7.0); no API above 24 is used unguarded |
| A different LUMEN build is already installed with another signature | rejected, installer mentions an existing app | **fixed**: builds are signed with a committed development key, so every build upgrades the previous one |
| The APK is a debug build and an older debug build exists with another key | rejected | debug now uses the same committed key |

If an earlier LUMEN was installed before this change, it carries a different
signature and must be **uninstalled once**; after that, every new build installs
over the old one. From a computer: `adb install -r app-release.apk`.

The committed `android/keystore/lumen-dev.p12` (alias `lumen`, password
`android`) is a *development* key: public on purpose, never valid for a store
release.

## 0c. Crash diagnosis

A device-only crash used to be invisible: the process died and nothing was
recorded. Three mechanisms now exist, in order of usefulness:

1. **Engine self-test** (Dashboard, runs on every launch): builds a model,
   tokenizes, trains four steps and generates text. It reports "passed" with a
   time, or the engine's own error message. If the native library cannot load on
   a particular device, this is where it shows up.
2. **Previous crash**: `LumenApplication` installs an uncaught-exception handler
   that writes the trace to `filesDir/last_crash.txt`; the Dashboard displays it
   on the next launch. A screenshot is now enough to debug a device-only fault.
3. **Native errors never kill the process**: all 14 JNI entry points catch C++
   exceptions and publish the message through `lastError()`, which Kotlin turns
   into `LumenNativeException`. Before this, a perfectly ordinary check such as
   "dataset too small for requested sequence length" called `std::terminate`.

## 0d. Training out of the box

* The 1.1 MB Shakespeare corpus ships in `assets/sample_corpus.txt` and is loaded
  by default, so the Train tab works on first launch with nothing imported.
* Three model templates (`ModelTemplate`): NANO ~31k params (~1 min), LUMEN LITE
  ~137k (the reference model, ~10 min on a phone) and BASE ~391k (~40 min).
  Each shows its parameter count, training memory and expected time.
* "Start full training" runs to completion in a foreground service with a
  partial wake lock, saves the checkpoint, records it in the SQLite experiment
  store, and immediately samples the finished model so the result is visible.

## 1. Layout

```
android/
  settings.gradle.kts, build.gradle.kts, gradle.properties
  app/build.gradle.kts              compileSdk 34, minSdk 26, arm64-v8a + x86_64
  app/src/main/AndroidManifest.xml  no INTERNET permission (offline by construction)
  app/src/main/cpp/
    CMakeLists.txt                  compiles core/src/*.cpp + lumen_jni.cpp
    lumen_jni.cpp                   JNI bridge (session lifecycle, train, sample, bench)
  app/src/main/java/ai/lumen/app/
    MainActivity.kt                 Compose host + bottom navigation
    engine/NativeEngine.kt          external fun declarations (1:1 with the bridge)
    engine/LumenSession.kt          coroutine-friendly wrapper, config/profile types
    engine/HardwareProfile.kt       RAM/thermal/battery-aware limits and presets
    engine/TrainingService.kt       foreground service + TrainingController (run survives backgrounding)
    data/ExperimentStore.kt         SQLite (metrics, experiments, models)
    ui/DashboardScreen.kt           hardware profile + recommended model + memory budget
    ui/TrainScreen.kt               import corpus (file picker), start/stop, live loss
    ui/PlaygroundScreen.kt          local sampling (explicitly labelled as a sampler)
    ui/ModelsScreen.kt              checkpoints, quantise, export package, benchmark, history
    ui/Theme.kt                     Material 3 theme
```

## 2. The JNI contract

Sessions are opaque `long` handles; Kotlin never touches native memory.

| Kotlin | C++ | Returns |
|---|---|---|
| `exportModel(h, path)` | `save_package` | bytes of a single-file `.lumenpkg` |
| `importModel(h, path)` | `load_package` | true if a packaged model was loaded |
| `quantize(h, bits)` | `quantize_model_inplace` | matrices, mean/max relative error, MiB f32 vs int8 |
| `create(vocab, dModel, heads, layers, block, mlp, dropout, tie, seed)` | `Session*` | handle, or `0` if the parameter budget is exceeded |
| `loadCorpus(text, vocab, valFrac)` | BPE train + encode + split | `[trainTokens, valTokens, vocabSize, bytesPerToken]` |
| `trainChunk(steps, batch, seq, lr, clip, total)` | N optimiser steps | `[loss, gradNorm, step, tokens]` |
| `validate(batch, seq, maxBatches)` | sequential windows | mean validation loss, `-1` if not possible |
| `generate(prompt, maxTokens, temp, topK, seed)` | decode → sample → encode | generated text |
| `save(path)` / `load(path)` | checkpoint + `.tok` sidecar | boolean |
| `bench(matmulSize, iters)` | real matmul + forward timings | `[ms, GFLOP/s, fwdMs, tok/s, memMb, rssMb]` |

**Why training is chunked.** `trainChunk` returns after a handful of steps so Kotlin owns
the loop. "Stop" is a coroutine cancellation between chunks — no signals into native code,
no partially-updated weights, and the session stays alive so training can resume from the
same RNG state. Progress is reported on `Dispatchers.Main` between chunks.

**Why limits are re-checked natively.** The Kotlin side picks a preset from the device
profile, but the bridge independently rejects `> 6M` parameters, `batch > 64`, `seq > 512`.
A UI bug must not be able to trigger a native OOM kill.

## 3. Building it

On a workstation with JDK 17 and the Android SDK:

```bash
cd android
# local.properties: sdk.dir=/path/to/Android/sdk
./gradlew :app:assembleDebug
# APK: app/build/outputs/apk/debug/app-debug.apk
```

Prerequisites that this repository does **not** vendor: Android SDK platform 34, NDK
26.1.10909125, CMake 3.22.1 (all installable from Android Studio's SDK Manager).

To exercise the engine without the app, build the same sources natively:

```bash
cmake -S core -B build && cmake --build build -j && ./build/tests/lumen_tests
```

## 4. What the app does today

* Reads the device profile (RAM, cores, thermal status, battery, free storage) and shows
  the recommended model plus the exact memory budget that justified it.
* Trains a LUMEN LITE model on pasted or bundled text, on-device, with a live loss/progress
  display, and writes every logged step to SQLite.
* Saves checkpoints to app-private storage and lists them with size and timestamp.
* Samples from a trained checkpoint with temperature control.
* Benchmarks the device with the real kernels.

## 5. What it does not do yet

* Load a corpus from a file picker or SAF — the current UI takes pasted text.
* Export/share a checkpoint outside the app sandbox (part of phase 9's export manager).
* Run training in a foreground service, so Android may kill it if the app is backgrounded.
  The chunked design means at most one chunk of work is lost, but a `ForegroundService`
  with a progress notification is the correct fix.
* Quantise on-device from the UI (the CLI supports it; the JNI bridge does not expose it).

## 7. Background training

A phone is a hostile place for a 10-minute training run: the user switches apps,
the OS reclaims the process, and the run dies. `TrainingService` is a foreground
service with a low-importance notification that shows step/loss/perplexity, so
the run continues while the app is backgrounded and the notification doubles as
progress reporting.

* State lives in `TrainingController`, a process-wide object holding the
  `LumenSession`, the latest `TrainProgress`, and the result. The UI observes
  `StateFlow`s, so a configuration change (rotation) cannot corrupt a run, and a
  re-created Activity re-attaches to a run already in progress.
* Stopping is `stopService`, which cancels the coroutine; training is chunked
  (`trainChunk`), so at most one chunk of work is lost.
* The service declares `foregroundServiceType="dataSync"`; `POST_NOTIFICATIONS`
  is requested on API 33+ (notification permission denial does not stop training).

Caveat, stated plainly: this service is **not compiled** in this environment
(no JDK/SDK). It is registered in the manifest and consistent with the rest of
the app, but it has not run on a device.

## 8. Moving models on and off the device

`.lumenpkg` is a single file containing the tokenizer, the weights and the config
text (24-byte header, explicit lengths; see `core/src/serialize.cpp`). It is
produced by `lumen package` on the desktop CLI and by `exportModel` on Android,
and read back by `load_package` — the same code path on both sides, unit-tested
for a bit-exact round-trip (`package_roundtrip_preserves_logits`, max |Δlogit| =
0.000e+00).

Workflow that this enables, all offline:

1. Train on a laptop/CI: `lumen train --dir runs/micro ...`
2. `lumen package --dir runs/micro --out lumen_lite.lumenpkg` → 0.53 MiB
3. Copy to the phone; `importModel` loads it into a live session.
4. Quantise on device (`ModelsScreen` → *Quantise 8-bit*) and read the measured
   relative weight error, or re-validate to see the accuracy cost.

## 0e. UI (0.3.0)

One scroll container per screen, no exceptions. The 0.2.0 build crashed on device with
`IllegalStateException` during measure (`DecorView.onMeasure` → `performTraversals`)
because `TrainScreen` nested a `LazyColumn` inside `Modifier.verticalScroll` — a lazy list
inside an unbounded scroll parent has an infinite max-height constraint and cannot be
measured. Every screen now uses a single `verticalScroll` Column and plain loops; the
model and experiment lists are `take(n)` over a `Column`, which is correct for the tens of
items these screens ever hold. `grep -rn LazyColumn app/src/main/java` returns comments
only, and that is the check to run before adding a list.

Screens: Dashboard (device stats, engine self-test, previous-crash card, what this device
can train), Train (five templates from NANO to ULTRA, corpus import, steps, live loss
sparkline, tok/s and ETA, the saved model's own sample), Explore (checkpoint picker,
temperature/length sliders, monospace output), Models (benchmark, checkpoints with
quantise/export, GGUF download + header inspection, experiment history).

Templates and their training state (weights + grads + two Adam moments, 16 B/param):

| template | d | L | params | training state | steps |
|---|---|---|---|---|---|
| NANO | 32 | 1 | ~31k | ~0.5 MiB | 400 |
| LUMEN LITE | 64 | 2 | ~137k | ~2.1 MiB | 1500 |
| PRO | 128 | 4 | ~862k | ~13 MiB | 1000 |
| MAX | 192 | 6 | ~2.8M | ~42 MiB | 600 |
| ULTRA | 256 | 8 | 6,447,616 | **98.4 MiB = 103.2 MB** | 300 |

ULTRA is the "100 MB" case: 6,447,616 parameters, 98.4 MiB (103.2 MB in decimal
units) of float32
training state, and hours of phone time. `kMaxParams` in the JNI bridge is 40M, so the cap
is no longer what limits model size — RAM and patience are. The UI states the estimate and
the device budget before you start, and `HardwareProfile` still halves the batch on a hot
or low battery.

## 0f. GGUF / Llama runtime (0.4.0)

The Chat tab runs a real GGUF checkpoint — SmolLM2-135M-Instruct Q2_K by default — through
LUMEN's own inference engine, not through llama.cpp and not through a network call.

Flow: Models → "Download sample" (HTTP into `filesDir/gguf`, GGUF header inspected) →
Chat → "Load model" (native `ggufOpen`, ~90 MiB resident) → message → `ggufGenerate` →
answer + measured tokens/s → leaving the tab closes the model.

Getting a file onto the device is deliberately forgiving, because it is where users hit
walls: the downloader resolves a repository's real file list through the Hugging Face API
instead of assuming a filename, falls back across three repositories, resumes with a
`Range` request, supports cancel, and rejects anything whose size or `GGUF` magic does not
check out (deleting the bad partial so the next attempt is clean). A local file can be
imported through the system picker for fully offline use.

Memory discipline: the KV cache is sized from a context hint (256/512/1024, default 512)
rather than the model's training context — at SmolLM2-135M's 3 KV heads × 64 it costs
~44 KiB per position per model, so the training context would have reserved 90 MiB on top
of the 90 MiB of weights. Loading also checks free RAM first and refuses with a message;
the native side maps `std::bad_alloc` to "pick a smaller quantisation" instead of dying.

Engine facts worth knowing before judging the speed:

* Weights stay quantised. Each matrix-vector product dequantises one row into a scratch
  buffer and dots it with the activation, so the 135M model needs ~90 MiB instead of the
  ~540 MiB a float32 conversion would take. Rows are split across threads
  (`parallel_for`), so a big phone uses its cores without changing the maths.
* The KV cache holds one row per layer per position in float32: at SmolLM2's 3 KV heads
  × 64 head_dim × 30 layers that is ~1.2 MiB for a 512-token context.
* Prompt processing is token by token. Correct, but it means a long prompt costs a forward
  pass per token; batched prefill is the obvious next optimisation (ROADMAP phase 13).
* The model is a 135M-parameter instruct model. It answers briefly and imperfectly. The
  UI says so, because a chat bubble makes any model look smarter than it is.

Failure reporting: a GGUF that does not load surfaces the engine's own message ("GGUF
missing tensor blk.0.attn_q.weight", "unsupported architecture 'gptneox'"), which is why
`ggufOpen` is wrapped in the same error channel as the rest of the JNI surface.
