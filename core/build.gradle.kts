plugins {
    kotlin("jvm") version "2.4.10"
}

// No Android dependency, by design (NFR-M1, NFR-M3). If a change here needs
// `com.android.*` on the classpath, the logic belongs in :androidApp instead.
dependencies {
    testImplementation(kotlin("test"))
}

kotlin {
    // Java 11 target: high enough for modern Kotlin, low enough to remain
    // compatible with Android desugaring on the API 29 floor (SI-1).
    jvmToolchain(17)
}

tasks.test {
    useJUnitPlatform()
}
