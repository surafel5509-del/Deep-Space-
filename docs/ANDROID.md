# Android application

The app is a Kotlin/Jetpack-Compose UI over the **same** C++ engine that the CLI and tests
use — compiled to `liblumen.so` by the NDK. There is no second implementation of the maths
for mobile, which is what keeps the validated numerics and the shipped numerics identical.

> **Build status: not compiled in this environment.** This sandbox has no JDK and no
> Android SDK, and Gradle needs `dl.google.com` / `repo.maven.apache.org`, which are not
> reachable here. Everything below is source-complete and internally consistent, but it has
> not been through a compiler. Treat "it builds" as an open item, not a claim.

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
    data/ExperimentStore.kt         SQLite (metrics, experiments, models)
    ui/DashboardScreen.kt           hardware profile + recommended model + memory budget
    ui/TrainScreen.kt               configure, start/stop, live loss, saved checkpoints
    ui/PlaygroundScreen.kt          local sampling (explicitly labelled as a sampler)
    ui/ModelsScreen.kt              checkpoints, experiment history, device benchmark
    ui/Theme.kt                     Material 3 theme
```

## 2. The JNI contract

Sessions are opaque `long` handles; Kotlin never touches native memory.

| Kotlin | C++ | Returns |
|---|---|---|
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
