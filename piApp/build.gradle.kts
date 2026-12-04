plugins {
    kotlin("jvm") version "2.4.10"
    application
}

// Consumes :core unchanged — that reuse is the NFR-M3 acceptance criterion.
dependencies {
    implementation(project(":core"))
}

kotlin {
    jvmToolchain(17)
}

application {
    mainClass.set("org.mitwpu.visionassist.pi.Main")
}
