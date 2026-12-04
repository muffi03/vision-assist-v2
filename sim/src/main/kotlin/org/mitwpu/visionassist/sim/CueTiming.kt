package org.mitwpu.visionassist.sim

import org.mitwpu.visionassist.core.audio.CueSynth
import org.mitwpu.visionassist.core.config.AudioConfig
import org.mitwpu.visionassist.core.config.FusionConfig
import org.mitwpu.visionassist.core.audio.CuePolicy
import org.mitwpu.visionassist.core.domain.Cue
import org.mitwpu.visionassist.core.domain.CuePriority
import kotlin.math.abs
import kotlin.random.Random

/**
 * Measures the rhythm the user actually hears.
 *
 * The cue layer encodes distance as click *rate* (FR-D2), so the thing being
 * claimed is a rhythm. A rhythm cannot be verified by asserting on the
 * parameters that were requested — only by looking at where the clicks landed
 * in the rendered buffer. This harness does that: it drives [CueSynth]
 * exactly as the live pipeline does — parameter updates arriving at the
 * measured frame rate, carrying noisy per-frame distances — while consuming
 * blocks at the audio clock, and then reports the inter-click intervals.
 *
 * The figure of merit is jitter against the interval the rate in force at that
 * moment asks for. A train whose tempo glides as the obstacle closes is
 * correct; one whose individual gaps scatter is the "uneven sound" a listener
 * complains about, and the two are indistinguishable in the parameters.
 *
 *     ./gradlew :sim:cueTiming
 */
object CueTiming {

    private const val BLOCK_FRAMES = 256
    private val audio = AudioConfig()
    private val fusion = FusionConfig()

    /** One rendered click: where its onset landed, and the rate then in force. */
    private data class Onset(val sample: Long, val rateHz: Float)

    private class Run(val name: String, val onsets: List<Onset>, val seconds: Double)

    @JvmStatic
    fun main(args: Array<String>) {
        val runs = listOf(
            drive("steady 5 m, no noise", noiseFraction = 0f, blinkEvery = 0, closing = false),
            drive("steady 5 m, 6% depth noise", noiseFraction = 0.06f, blinkEvery = 0, closing = false),
            drive("closing 5 m to 1 m, no noise", noiseFraction = 0f, blinkEvery = 0, closing = true),
            drive("closing, 6% depth noise", noiseFraction = 0.06f, blinkEvery = 0, closing = true),
            drive("closing, 6% noise + track blink", noiseFraction = 0.06f, blinkEvery = 14, closing = true),
        )

        println("Cue rhythm, as rendered. ${BLOCK_FRAMES}-frame blocks at ${CueSynth.SAMPLE_RATE} Hz.")
        println()
        println(
            "%-34s %7s %8s %8s %8s %7s %7s".format(
                "scenario", "clicks", "med err", "p95 err", "max err", "double", "missed"
            )
        )
        for (r in runs) report(r)
        println()
        println("err = |measured gap - gap the rate then in force asks for|, as a percentage of the asked gap.")
        println("double = gaps under half the asked gap (a click fired early); missed = over 1.5x (a click was skipped).")
    }

    /**
     * Renders one scenario.
     *
     * @param noiseFraction per-frame relative error on the reported distance
     * @param blinkEvery drop the cue for one frame every n frames; 0 never
     * @param closing whether the obstacle approaches or holds station
     */
    private fun drive(
        name: String,
        noiseFraction: Float,
        blinkEvery: Int,
        closing: Boolean,
        seconds: Double = 12.0,
        fps: Double = 9.70,
    ): Run {
        // One Random per scenario, seeded, so a change in the synth is visible
        // as a change in the numbers rather than drowned in fresh noise.
        val rng = Random(20261127)
        val synth = CueSynth(audio)
        val policy = CuePolicy(audio, fusion)

        val buf = FloatArray(BLOCK_FRAMES * 2)
        val totalFrames = (seconds * CueSynth.SAMPLE_RATE).toLong()
        val blocks = totalFrames / BLOCK_FRAMES

        var voices: List<CueSynth.Voice> = emptyList()
        var rateInForce = 0f
        var amplitudeInForce = 0f
        var nextFrameAt = 0L
        var frameIndex = 0
        val onsets = ArrayList<Onset>()
        // Samples since the signal was last above the burst threshold. A click
        // is a 2 kHz tone under an envelope, so it crosses zero about fifty
        // times; counting edges would count those. A burst is what matters.
        var quietFor = Long.MAX_VALUE / 2

        for (b in 0 until blocks) {
            val blockStart = b * BLOCK_FRAMES

            // A parameter update lands between blocks, which is what happens on
            // the device: the capture thread swaps the voice list while the
            // audio thread is between writes.
            if (blockStart >= nextFrameAt) {
                // Jitter the arrival the way a camera does, then advance.
                val period = CueSynth.SAMPLE_RATE / fps
                nextFrameAt += (period * (0.8 + 0.4 * rng.nextDouble())).toLong()

                val blink = blinkEvery > 0 && frameIndex % blinkEvery == blinkEvery - 1
                frameIndex++

                if (blink) {
                    voices = emptyList()
                } else {
                    val t = blockStart.toDouble() / CueSynth.SAMPLE_RATE / seconds
                    val trueDistance = if (closing) (5.0 - 4.0 * t).toFloat() else 5.0f
                    val reported = trueDistance * (1f + noiseFraction * (2f * rng.nextFloat() - 1f))
                    val cue = Cue(
                        trackId = 1L,
                        priority = CuePriority.ROUTINE,
                        azimuthDegrees = 0f,
                        repetitionRate = rateFor(reported),
                        vocabularyId = audio.vocabularyId,
                        distanceMetres = reported,
                    )
                    voices = synth.voicesFor(listOf(cue), mapOf(1L to 60f))
                    rateInForce = voices.first().rateHz
                    amplitudeInForce = voices.first().amplitude
                }
            }

            synth.fill(buf, voices)

            // A click onset is the first loud sample of a burst on the left
            // channel. Reading the buffer rather than the parameters is the
            // whole point: the parameters are what was asked for.
            val threshold = amplitudeInForce * BURST_FRACTION
            for (i in 0 until BLOCK_FRAMES) {
                val s = abs(buf[i * 2])
                if (threshold > 0f && s > threshold) {
                    if (quietFor >= RETRIGGER_SAMPLES) onsets.add(Onset(blockStart + i, rateInForce))
                    quietFor = 0
                } else {
                    quietFor++
                }
            }
        }
        return Run(name, onsets, seconds)
    }

    /**
     * The rate the policy asks for at a distance.
     *
     * Duplicated from [CuePolicy] deliberately: the harness needs the mapping
     * without a whole fusion pass behind it, and if the two ever disagree the
     * scenarios stop describing the shipped policy, which the comparison
     * against the measured gap would then hide.
     */
    private fun rateFor(distanceMetres: Float): Float {
        val normalised = (distanceMetres / fusion.maxRangeMetres).coerceIn(0.05f, 1f)
        val rate = audio.maxRepetitionRateHz * (1f / (1f + 3f * normalised))
        return rate.coerceIn(audio.minRepetitionRateHz, audio.maxRepetitionRateHz)
    }

    private fun report(run: Run) {
        if (run.onsets.size < 3) {
            println("%-34s %7d   (too few clicks to measure)".format(run.name, run.onsets.size))
            return
        }
        val errors = ArrayList<Double>()
        var doubles = 0
        var missed = 0
        for (i in 1 until run.onsets.size) {
            val gap = (run.onsets[i].sample - run.onsets[i - 1].sample).toDouble()
            // The rate in force when the *earlier* click sounded is the one that
            // set the gap that followed it.
            val asked = CueSynth.SAMPLE_RATE / run.onsets[i - 1].rateHz.toDouble()
            if (asked <= 0) continue
            errors.add(abs(gap - asked) / asked * 100.0)
            if (gap < asked * 0.5) doubles++
            if (gap > asked * 1.5) missed++
        }
        errors.sort()
        println(
            "%-34s %7d %7.1f%% %7.1f%% %7.1f%% %7d %7d".format(
                run.name,
                run.onsets.size,
                errors[errors.size / 2],
                errors[(errors.size * 95 / 100).coerceAtMost(errors.size - 1)],
                errors.last(),
                doubles,
                missed,
            )
        )
    }

    /**
     * Fraction of the voice's own amplitude that counts as "in a burst".
     *
     * Relative, not absolute, because the level follows ambient noise: a fixed
     * threshold would find every click in a loud scene and none in a quiet one.
     */
    private const val BURST_FRACTION = 0.3f

    /** Minimum quiet run before the next loud sample counts as a new click. */
    private val RETRIGGER_SAMPLES = (CueSynth.CLICK_SECONDS * CueSynth.SAMPLE_RATE / 2).toLong()
}
