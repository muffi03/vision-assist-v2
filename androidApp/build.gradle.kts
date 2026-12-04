plugins {
    id("com.android.application") version "8.5.2"
    kotlin("android") version "2.4.10"
}

android {
    namespace = "org.mitwpu.visionassist.android"
    compileSdk = 34

    defaultConfig {
        applicationId = "org.mitwpu.visionassist"
        minSdk = 29        // Android 10, per SI-1
        targetSdk = 34
        versionCode = 1
        versionName = "2.0.0"

        // Only the ABIs of devices actually targeted. Shipping all four meant
        // four copies of the TFLite native libraries, about 23 MB, and
        // profiling put 387 of a 389-second build inside packageDebug.
        //
        // armeabi-v7a is here because the test tablet needs it: the Galaxy
        // Tab A 10.1 (SM-T510) reports abilist "armeabi-v7a,armeabi" despite
        // an Exynos 7904 that is 64-bit capable, because Samsung shipped it
        // with a 32-bit build. x86 and x86_64 remain excluded; add one back
        // here if an x86 emulator is ever needed.
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a") }

        // appcompat and CameraX ship ~90 locale resource sets; the app itself
        // has no translations, so none of them reach the APK. This filters at
        // the packaging stage, not the merge — the 94 values-*.arsc.flat files
        // are still produced, they just stop there. Spoken output is a separate
        // concern (FR-D8) and is not driven by these.
        resourceConfigurations += listOf("en")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    // Model artefacts must not be compressed in the APK: TFLite memory-maps
    // them, and a compressed asset forces a full copy to storage on first load,
    // which would blow the 8-second cold-start budget (NFR-P6).
    androidResources {
        noCompress += "tflite"
    }

    sourceSets["main"].kotlin.srcDir("src/main/kotlin")
}

// compileOptions above pins only the Java tasks. Without this, Kotlin
// compiles against whatever JVM the Gradle daemon happens to be running,
// and the build fails the moment that is not 17 ("Inconsistent JVM-target
// compatibility ... Java 17 and Kotlin 26" on a daemon started under JDK 27).
// :core and :sim already declare the same toolchain; this makes all three
// agree regardless of how Gradle was launched.
kotlin {
    jvmToolchain(17)
}

dependencies {
    implementation(project(":core"))

    // Capture and low-latency audio (SI-1)
    implementation("androidx.camera:camera-camera2:1.3.4")
    implementation("androidx.camera:camera-lifecycle:1.3.4")
    implementation("com.google.oboe:oboe:1.8.1")

    // On-device inference with NNAPI and GPU delegates (SI-2)
    implementation("org.tensorflow:tensorflow-lite:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-gpu:2.16.1")
    // GpuDelegateFactory.Options lives here, not in -gpu.
    implementation("org.tensorflow:tensorflow-lite-gpu-api:2.16.1")

    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
}
