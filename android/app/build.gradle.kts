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
        minSdk = 26           // JNI + java.nio.file + Thermal API availability
        targetSdk = 34
        versionCode = 1
        versionName = "0.1.0"

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-O2")
                // 64-bit only: the engine is float32-heavy and 32-bit address
                // space caps usable models well below the phone's real RAM.
                abiFilters += listOf("arm64-v8a", "x86_64")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = lumenCmake
        }
    }

    // Release is minified. It is signed with the debug key so the artefact is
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
            signingConfig = signingConfigs.getByName("debug")
        }
        debug {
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
