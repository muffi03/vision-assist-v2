pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "vision-assist-v2"

// `core` is a plain JVM module with no Android plugin applied. That is not an
// oversight — it is what mechanically enforces NFR-M1 and NFR-M3: Android APIs
// are not on its compile classpath, so fusion and audio policy physically
// cannot depend on them, and the Pi target can consume the same artefact.
include(":core")
include(":androidApp")
include(":piApp")

// Synthetic-input harness for :core. Depends on no platform runtime, so the
// fusion and audio logic can be exercised and regression-checked on a laptop
// with no device, no models and no Android SDK.
include(":sim")
