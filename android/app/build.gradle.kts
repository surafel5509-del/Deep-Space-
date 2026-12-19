plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// The CI runner may ship a different NDK/CMake than the development machine,
// so both are overridable (-PlumenNdk=... or the environment) and fall back to
// the pinned versions.
val lumenNdk = (findProperty("lumenNdk") as String?) ?: System.getenv("LUMEN_NDK") ?: "26.1.10909125"
val lumenCmake = (findProperty("lumenCmake") as String?) ?: System.getenv("LUMEN_CMAKE") ?: "3.22.1"

android {
    namespace = "ai.lumen.app"
    compileSdk = 34
    ndkVersion = lumenNdk

    defaultConfig {
        applicationId = "ai.lumen.app"
        // 24 = Android 7.0. The app needs nothing newer: the thermal API is
        // guarded (29), the notification channel is guarded (26) and there is
        // no java.nio.file / java.time usage anywhere in the Kotlin sources.
        minSdk = 24
        targetSdk = 34
        versionCode = 2
        versionName = "0.2.0"

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-O2")
                // arm64 first, then 32-bit ARM: a lot of budget phones (and
                // older Tecno/Infinix/itel devices) are armeabi-v7a only, and an
                // APK without their ABI is rejected by the installer with
                // "App not installed". x86_64 stays for emulators.
                //
                // The engine is float32-heavy, so on a 32-bit device the usable
                // model size is capped by the ~3 GB address space -- the app's
                // own memory budget already accounts for that.
                abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = lumenCmake
        }
    }

    // A committed *development* key, used for both variants.
    //
    // Why this exists: AGP's automatic debug keystore is generated per machine,
    // and in CI that means per run. Two APKs from two runs then have different
    // signatures, and Android refuses to install the second one over the first
    // with "App not installed" -- which is exactly the failure this build had.
    // The key below is public on purpose (password "android"): it identifies
    // development builds, it is not a release key, and it must never sign a
    // store upload. The benefit is that every build installs over the previous
    // one.
    signingConfigs {
        create("dev") {
            // file(...) is module-relative (android/app/); the key lives in android/keystore/.
            storeFile = rootProject.file("keystore/lumen-dev.p12")
            storeType = "PKCS12"
            storePassword = "android"
            keyAlias = "lumen"
            keyPassword = "android"
        }
    }

    // Release is minified, signed with the development key so the artefact is
    // installable straight from CI -- honest about being a development build,
    // not pretending to be a store release.
    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
            signingConfig = signingConfigs.getByName("dev")
        }
        debug {
            signingConfig = signingConfigs.getByName("dev")
            applicationIdSuffix = ".debug"
            versionNameSuffix = "-debug"
        }
    }

    buildFeatures { compose = true }
    composeOptions { kotlinCompilerExtensionVersion = "1.5.14" }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    packaging { resources.excludes += "/META-INF/{AL2.0,LGPL2.1}" }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.activity:activity-compose:1.9.0")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.2")
    implementation("androidx.compose.ui:ui:1.6.8")
    implementation("androidx.compose.material3:material3:1.2.1")
    implementation("androidx.compose.material:material-icons-extended:1.6.8")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
}
