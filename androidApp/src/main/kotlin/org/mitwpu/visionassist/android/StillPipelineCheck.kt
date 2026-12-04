package org.mitwpu.visionassist.android

import android.content.Context
import android.graphics.BitmapFactory
import org.mitwpu.visionassist.core.audio.CueSynth
import org.mitwpu.visionassist.android.audio.DiagnosticAudioSink
import org.mitwpu.visionassist.android.perception.BitmapFrame
import org.mitwpu.visionassist.android.perception.ModelStore
import org.mitwpu.visionassist.android.perception.PriorityAcceleratorArbiter
import org.mitwpu.visionassist.android.perception.TfLiteDepthEstimator
import org.mitwpu.visionassist.android.perception.TfLiteGroundSegmenter
import org.mitwpu.visionassist.android.perception.TfLiteObstacleDetector
import org.mitwpu.visionassist.core.NavigationPipeline
import org.mitwpu.visionassist.core.config.AudioConfig
import org.mitwpu.visionassist.core.config.CalibrationProfile
import org.mitwpu.visionassist.core.config.CaptureConfig
import org.mitwpu.visionassist.core.config.DepthCalibrator
import org.mitwpu.visionassist.core.config.ModelSelection
import org.mitwpu.visionassist.core.config.Profile
import org.mitwpu.visionassist.core.config.ScheduleRates
import org.mitwpu.visionassist.core.domain.CaptureTime

/**
 * Drives the whole pipeline over a fixed photograph, end to end (SRS 6.1).
 *
 * The live camera path is the product; this is the one that can be *checked*.
 * A virtual-scene emulator contains nothing COCO maps onto the FR-B8
 * vocabulary, and a borderline detection that appears in one run and not the
 * next cannot support a claim about fusion, tracking or cue policy. The same
 * photograph every time gives a result that either reproduces or is a
 * regression.
 *
 * It calibrates from the image's own walkable ground (FR-F5) rather than
 * assuming a profile, so the distances below are derived, not asserted.
 */
class StillPipelineCheck(private val context: Context) {

    fun run(sample: String): String = buildString {
        val bmp = context.assets.open(sample).use { BitmapFactory.decodeStream(it) }
        if (bmp == null) {
            appendLine("  could not decode $sample")
            return@buildString
        }

        val store = ModelStore(context)
        val arbiter = PriorityAcceleratorArbiter()
        val sink = DiagnosticAudioSink()

        val detector = TfLiteObstacleDetector("yolov8n-fp32", store.map(YOLO), arbiter)
        val depth = TfLiteDepthEstimator("midas-small-fp32", store.map(MIDAS), arbiter)
        val segmenter = TfLiteGroundSegmenter("segformer-b0-ade-fp32", store.map(SEGFORMER), arbiter)

        try {
            val frame0 = BitmapFrame(bmp, CaptureTime(0L))

            // --- FR-F5: fit scale from the ground in this very image ---
            val fit = DepthCalibrator.calibrate(
                depth = depth.estimate(frame0),
                walkable = segmenter.segment(frame0),
                cameraHeightMetres = 1.55f,
                // A photograph does not report its lens. The live path reads
                // focal length and sensor size from the camera; here 70 deg is
                // a stand-in, so these distances are self-consistent and
                // reproducible rather than true for this particular image.
                horizontalFovDegrees = 70f,
                sourceAspect = bmp.width.toFloat() / bmp.height,
            )
            appendLine("[FR-F5] calibration from the image's own ground plane")
            appendLine("        samples    ${fit.samples}")
            appendLine("        scale      %.6f".format(fit.profile.scale))
            appendLine("        shift      %.6f".format(fit.profile.shift))
            appendLine("        fit error  %.0f%% (median)".format(fit.medianRelativeError * 100))
            appendLine("        STATUS     ${if (fit.usable) "USABLE" else "REJECTED — ${fit.reason}"}")
            appendLine()

            val calibration = if (fit.usable) fit.profile else CalibrationProfile.UNCALIBRATED
            appendLine("        1 m, 3 m, 5 m map to inverse depth " + listOf(1f, 3f, 5f).joinToString(", ") {
                "%.0f".format((1f / it - calibration.shift) / calibration.scale)
            })
            appendLine()

            // --- the loop, on the same frame, long enough to age tracks ---
            val pipeline = NavigationPipeline(
                profile = Profile(
                    name = "still-" + sample.substringBefore('.'),
                    models = ModelSelection("yolov8n-fp32", "midas-small-fp32", "segformer-b0-ade-fp32"),
                    rates = ScheduleRates(1, 1, 1),
                    capture = CaptureConfig(stalenessThresholdMillis = 60_000),
                    calibration = calibration,
                ),
                detector = detector,
                depthEstimator = depth,
                segmenter = segmenter,
                audioSink = sink,
            )

            // FR-C5 holds a track back until it has been seen minTrackAgeFrames
            // times, so a single pass can never produce a cue by construction.
            val passes = 5
            for (i in 1..passes) {
                pipeline.onFrame(BitmapFrame(bmp, CaptureTime(i * 100_000_000L)))
            }

            val stats = pipeline.lastFrameStats()
            appendLine("[pipeline] after $passes passes over the same frame")
            appendLine("        detections ${stats?.detections ?: 0}  (after FR-B8 mapping)")
            appendLine("        depth/mask ${if (stats?.hadDepth == true) "fresh" else "stale"} / ${if (stats?.hadMask == true) "fresh" else "stale"}")
            appendLine()
            appendLine("        tracked obstacles before the relevance filter:")
            pipeline.lastScoredObstacles().forEach { o ->
                appendLine(
                    "          %-8s %6.2f m  %-8s age=%d  az=%+.0f  risk=%.2f".format(
                        o.cls.name, o.distanceMetres, o.depthConfidence.name,
                        o.ageFrames, o.azimuthDegrees, o.risk,
                    )
                )
            }
            appendLine()

            val snap = sink.snapshot()
            appendLine("[FR-D*] cues the audio layer would render: ${snap.cues.size}")
            snap.cues.forEach { c ->
                appendLine(
                    "          %-13s az=%+.0f deg  %.1f Hz  %.0f dB  %s".format(
                        c.priority.name, c.azimuthDegrees, c.repetitionRate,
                        snap.levels[c.trackId] ?: 0f, c.spokenLabel ?: "",
                    )
                )
            }
            if (snap.spoken.isNotEmpty()) appendLine("        spoken: ${snap.spoken.joinToString(", ")}")
            appendLine()

            // Render the cues to a file so the sound can be measured here and
            // listened to off-device. A sink that only plays live can only be
            // checked by ear, on hardware that does not exist yet.
            val synth = CueSynth(AudioConfig())
            val voices = synth.voicesFor(snap.cues, snap.levels)
            val seconds = 4
            val total = CueSynth.SAMPLE_RATE * seconds
            val pcm = FloatArray(total * 2)
            val block = FloatArray(1024 * 2)
            var at = 0
            while (at < total) {
                synth.fill(block, voices)
                val n = minOf(block.size, pcm.size - at * 2)
                System.arraycopy(block, 0, pcm, at * 2, n)
                at += n / 2
            }

            val out = java.io.File(context.getExternalFilesDir(null), "cues.wav")
            writeWav(out, pcm)

            var peakL = 0f; var peakR = 0f; var clicks = 0
            var prev = 0f
            for (i in 0 until total) {
                val l = kotlin.math.abs(pcm[i * 2]); val r = kotlin.math.abs(pcm[i * 2 + 1])
                if (l > peakL) peakL = l
                if (r > peakR) peakR = r
                val m = maxOf(l, r)
                if (prev < 0.02f && m >= 0.02f) clicks++
                prev = m
            }
            appendLine("[FR-D1] rendered ${seconds}s of cue audio to ${out.name}")
            appendLine("        click onsets  $clicks  (%.1f per second)".format(clicks / seconds.toFloat()))
            appendLine("        peak L/R      %.3f / %.3f".format(peakL, peakR))
            appendLine("        balance       " + when {
                peakL > peakR * 1.1f -> "left of centre"
                peakR > peakL * 1.1f -> "right of centre"
                else -> "centred"
            } + " — cues sit at " + snap.cues.joinToString(", ") { "%+.0f deg".format(it.azimuthDegrees) })
            appendLine()
            appendLine("        audible on device via LiveActivity; speech (SI-3) is still not wired")
        } catch (t: Throwable) {
            appendLine("  FAILED  ${t::class.java.simpleName}: ${t.message?.take(400)}")
        } finally {
            detector.close(); depth.close(); segmenter.close()
        }
    }

    /** Minimal 32-bit float WAV, so the result can be played anywhere. */
    private fun writeWav(file: java.io.File, pcm: FloatArray) {
        val bytes = java.nio.ByteBuffer.allocate(pcm.size * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        pcm.forEach { bytes.putFloat(it) }
        val data = bytes.array()
        val hdr = java.nio.ByteBuffer.allocate(44).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        hdr.put("RIFF".toByteArray()); hdr.putInt(36 + data.size); hdr.put("WAVE".toByteArray())
        hdr.put("fmt ".toByteArray()); hdr.putInt(16); hdr.putShort(3); hdr.putShort(2)
        hdr.putInt(CueSynth.SAMPLE_RATE); hdr.putInt(CueSynth.SAMPLE_RATE * 2 * 4)
        hdr.putShort((2 * 4).toShort()); hdr.putShort(32)
        hdr.put("data".toByteArray()); hdr.putInt(data.size)
        java.io.FileOutputStream(file).use { it.write(hdr.array()); it.write(data) }
    }

    private companion object {
        const val YOLO = "yolov8n_fp32.tflite"
        const val MIDAS = "midas_small_fp32.tflite"
        const val SEGFORMER = "segformer_b0_ade_fp32.tflite"
    }
}
