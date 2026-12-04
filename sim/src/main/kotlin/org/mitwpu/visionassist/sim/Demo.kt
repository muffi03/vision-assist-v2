package org.mitwpu.visionassist.sim

import org.mitwpu.visionassist.core.NavigationPipeline
import org.mitwpu.visionassist.core.config.CalibrationProfile
import org.mitwpu.visionassist.core.config.ModelSelection
import org.mitwpu.visionassist.core.config.Profile
import org.mitwpu.visionassist.core.domain.CaptureTime
import org.mitwpu.visionassist.core.telemetry.LatencyRecorder

/**
 * Runs the full core pipeline against a synthetic scene and prints what the
 * user would hear.
 *
 *   kotlin -cp <classes> org.mitwpu.visionassist.sim.DemoKt [scenario] [--quiet]
 *
 * Scenarios: clear, pedestrian, overhead, market, mixed
 */

private const val FPS = 10
private const val DURATION_S = 5.0f

fun buildProfile(name: String = "sim"): Profile = Profile(
    name = name,
    models = ModelSelection("sim-detector", "sim-depth", "sim-segmenter"),
    // The simulated scene is generated with the same geometry the calibration
    // declares, so any distance error the demo shows comes from fusion, not
    // from a calibration mismatch (FR-C2).
    calibration = CalibrationProfile(
        scale = 1.0f,
        shift = 0.0f,
        cameraHeightMetres = 1.55f,
        horizontalFovDegrees = 70.0f,
    ),
)

fun runScenario(
    label: String,
    scene: Scene,
    profile: Profile = buildProfile(),
    costs: InferenceCosts = InferenceCosts(),
    verbose: Boolean = true,
    ambientDbSpl: Float = 52f,
): Pair<ConsoleAudioSink, LatencyRecorder> {
    val clock = VirtualClock()
    val sink = ConsoleAudioSink(out = if (verbose) null else StringBuilder())

    val pipeline = NavigationPipeline(
        profile = profile,
        detector = SimulatedDetector(scene, clock, costs),
        depthEstimator = SimulatedDepthEstimator(scene, clock, costs),
        segmenter = SimulatedSegmenter(scene, clock, costs),
        audioSink = sink,
        clockNanos = clock::now,
    )

    if (verbose) {
        println("\n=== $label ===")
        println("  ambient ${ambientDbSpl.toInt()} dB SPL, ${FPS} fps, ${DURATION_S}s\n")
    }

    val frameCount = (DURATION_S * FPS).toInt()
    val frameIntervalNanos = 1_000_000_000L / FPS

    for (i in 0 until frameCount) {
        val tSeconds = i.toFloat() / FPS

        // The frame is captured at the start of its interval; the clock then
        // advances as each stage does its simulated work, so glass-to-audio
        // reflects the real schedule.
        val captureNanos = i * frameIntervalNanos
        if (clock.nowNanos < captureNanos) clock.advanceMillis((captureNanos - clock.nowNanos) / 1e6)

        pipeline.onAmbientSample(ambientDbSpl)

        if (verbose) {
            val truth = scene.trueDistances(tSeconds)
                .entries.joinToString(", ") { "${it.key.name.lowercase()} ${"%.1f".format(it.value)}m" }
            println("  t=${"%.1f".format(tSeconds)}s  ${if (truth.isEmpty()) "(empty scene)" else truth}")
        }

        pipeline.onFrame(
            SimFrame(
                capturedAt = CaptureTime(captureNanos),
                width = profile.capture.inputWidth,
                height = profile.capture.inputHeight,
                timeSeconds = tSeconds,
            )
        )
    }

    return sink to pipeline.snapshot()
}

private fun printLatency(telemetry: LatencyRecorder) {
    println("\n  latency (simulated per-stage costs, NOT measured on device)")
    println("  ${"stage".padEnd(16)} ${"n".padStart(4)} ${"p50".padStart(8)} ${"p95".padStart(8)}")
    for (stage in LatencyRecorder.Stage.entries) {
        val p50 = telemetry.p50(stage) ?: continue
        val p95 = telemetry.p95(stage) ?: continue
        println(
            "  ${stage.name.lowercase().padEnd(16)} ${telemetry.count(stage).toString().padStart(4)} " +
                "${"%8.1f".format(p50)} ${"%8.1f".format(p95)}"
        )
    }
    val e2e = telemetry.p95(LatencyRecorder.Stage.GLASS_TO_AUDIO)
    if (e2e != null) {
        val verdict = if (e2e <= 250.0) "within" else "OVER"
        println("\n  glass-to-audio p95 = ${"%.1f".format(e2e)} ms  ($verdict the 250 ms NFR-P1 budget)")
    }
}

fun main(args: Array<String>) {
    val requested = args.firstOrNull { !it.startsWith("--") }
    val scenarios = if (requested != null) {
        val scene = Scenarios.all[requested]
            ?: run {
                System.err.println("unknown scenario '$requested'; known: ${Scenarios.all.keys.joinToString(", ")}")
                return
            }
        mapOf(requested to scene)
    } else {
        Scenarios.all
    }

    println("Vision Assist v2 — core pipeline simulation")
    println("Synthetic perception. Validates fusion and audio decisions only;")
    println("says nothing about real detector accuracy or audio localisability.")

    for ((label, scene) in scenarios) {
        val (sink, telemetry) = runScenario(label, scene)
        printLatency(telemetry)
        println(
            "\n  spoken: ${if (sink.spoken.isEmpty()) "(none)" else sink.spoken.joinToString(", ")}" +
                "   pre-emptions: ${sink.preemptions}   faults: ${sink.faults.size}"
        )
    }
}
