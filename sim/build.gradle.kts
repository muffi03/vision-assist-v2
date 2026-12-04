plugins {
    kotlin("jvm") version "2.4.10"
    application
}

// Depends on :core only — the simulator drives the real pipeline through the
// same interfaces the Android app does. If this module ever needs something
// :core does not expose, the perception SPI is the wrong shape.
dependencies {
    implementation(project(":core"))
}

kotlin {
    jvmToolchain(17)
}

application {
    mainClass.set("org.mitwpu.visionassist.sim.VerifyKt")
}

// ./gradlew :sim:demo --args="mixed"
tasks.register<JavaExec>("demo") {
    group = "verification"
    description = "Runs the scenario trace instead of the checks."
    classpath = sourceSets["main"].runtimeClasspath
    mainClass.set("org.mitwpu.visionassist.sim.DemoKt")
}

// ./gradlew :sim:cueTiming
tasks.register<JavaExec>("cueTiming") {
    group = "verification"
    description = "Measures where the clicks actually land in the rendered buffer."
    classpath = sourceSets["main"].runtimeClasspath
    mainClass.set("org.mitwpu.visionassist.sim.CueTiming")
}
