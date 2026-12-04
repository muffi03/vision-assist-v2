package org.mitwpu.visionassist.core.audio

import org.mitwpu.visionassist.core.config.AudioConfig
import org.mitwpu.visionassist.core.domain.Cue
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Turns cues into stereo samples.
 *
 * Kept apart from any output API so the same samples can be written to a live
 * [android.media.AudioTrack] or to a file. That matters for verification: a
 * sink that only plays can be checked by ear on hardware nobody has yet,
 * whereas a buffer can be measured — click rate, channel balance and peak
 * level are all assertions about an array.
 *
 * ## Why the timing is kept in a fraction of a cycle
 *
 * Distance reaches the ear as repetition rate (FR-D2), so the rate moves on
 * every detection frame as the depth estimate does — ten times a second, by a
 * few percent. That makes the *stability of the beat* a property this class
 * has to defend, and the representation of phase is what decides whether it
 * can.
 *
 * Holding phase as a sample counter and comparing it against a period that
 * moves with the rate means a shrinking period can leave the counter past the
 * click window when it wraps. The click is then eaten and the listener hears
 * the beat drop. The laptop harness (`./build.sh timing`) measured that at
 * about one click in twenty, with individual gaps twice as long as the rate
 * asked for, at the depth noise the device actually has.
 *
 * Holding phase as a fraction of a cycle instead means a rate change alters
 * only how fast the phase advances from that point on. The position within the
 * cycle is untouched, so no click is skipped or fired early, and a closing
 * obstacle reads as a tempo that glides rather than one that stumbles.
 */
class CueSynth(private val cfg: AudioConfig) {

    data class Voice(
        val trackId: Long,
        val rateHz: Float,
        /** -1 hard left, +1 hard right. */
        val pan: Float,
        val amplitude: Float,
    )

    /**
     * Per-track rhythm state, so a persistent obstacle keeps a steady beat.
     *
     * @param phase position within the current click cycle, in [0, 1)
     * @param sinceHead samples since the cycle began, which shapes the click
     *   itself. Kept apart from [phase] so the burst is the same 12 ms at
     *   every rate: deriving its envelope from the phase fraction would
     *   stretch and squash it as the rate moved, and a click whose timbre
     *   changes with distance is a second, unintended channel competing with
     *   the rhythm meant to carry it
     * @param rateHz the rate last asked for, used to keep the beat grid
     *   advancing while the track is briefly silent
     * @param idleSamples how long the track has been silent
     */
    private class Tracked(
        var phase: Float,
        var sinceHead: Int,
        var rateHz: Float,
        var idleSamples: Int,
    )

    private val tracked = HashMap<Long, Tracked>()

    fun voicesFor(cues: List<Cue>, levelsDbSpl: Map<Long, Float>): List<Voice> =
        cues.map { c ->
            Voice(
                trackId = c.trackId,
                rateHz = c.repetitionRate.coerceIn(cfg.minRepetitionRateHz, cfg.maxRepetitionRateHz),
                pan = (c.azimuthDegrees / 90f).coerceIn(-1f, 1f),
                amplitude = dbToAmplitude(levelsDbSpl[c.trackId] ?: 50f),
            )
        }

    /** Fills [buf] (interleaved stereo) with one block of the active mix. */
    fun fill(buf: FloatArray, active: List<Voice>) {
        java.util.Arrays.fill(buf, 0f)
        val frames = buf.size / 2

        for (v in active) {
            // A track heard for the first time starts at the head of a cycle,
            // so a newly seen obstacle clicks at once rather than waiting out
            // a period it was not present for.
            val state = tracked.getOrPut(v.trackId) { Tracked(0f, 0, v.rateHz, 0) }
            state.rateHz = v.rateHz
            state.idleSamples = 0

            var p = state.phase
            var head = state.sinceHead
            val step = v.rateHz / SAMPLE_RATE
            // Constant-power pan keeps perceived loudness even across the arc.
            val angle = (v.pan + 1f) * (PI / 4).toFloat()
            val gl = cos(angle)
            val gr = sin(angle)
            val amplitude = v.amplitude

            for (i in 0 until frames) {
                p += step
                if (p >= 1f) {
                    p -= 1f
                    head = 0
                }
                val t = head / SAMPLE_RATE.toFloat()
                head++
                // A click is a short enveloped burst at the head of each
                // period. The silence after it is what makes the rate audible
                // as rhythm rather than as a tone.
                val s = if (t < CLICK_SECONDS) {
                    val env = exp(-t / (CLICK_SECONDS / 4f))
                    sin(2.0 * PI * CLICK_HZ * t).toFloat() * env * amplitude
                } else 0f
                buf[i * 2] += s * gl
                buf[i * 2 + 1] += s * gr
            }
            state.phase = p
            state.sinceHead = head
        }

        advanceSilentTracks(active, frames)

        for (i in buf.indices) buf[i] = buf[i].coerceIn(-CLAMP, CLAMP)
    }

    /**
     * Keeps the beat grid running for tracks that did not sound this block.
     *
     * The detector misses a track for a frame now and then — occlusion, a
     * confidence dip — and the cue list comes back a frame later. Two things
     * must not happen on its return. It must not restart from the head of a
     * cycle, which fires a click immediately and out of step with the train
     * the listener is following; and the beat must not simply resume where it
     * paused, because that slides every later click by the length of the gap.
     *
     * So the phase keeps advancing, silently, at the rate last asked for. The
     * blink then costs a missed beat on a grid that still holds, which is what
     * a listener can follow through. After [PHASE_GRACE_SAMPLES] the track is
     * taken to have genuinely gone and is forgotten, so a fresh encounter with
     * it is announced properly.
     */
    private fun advanceSilentTracks(active: List<Voice>, frames: Int) {
        if (tracked.size == active.size) return
        val live = active.mapTo(HashSet()) { it.trackId }
        val iterator = tracked.entries.iterator()
        while (iterator.hasNext()) {
            val entry = iterator.next()
            if (entry.key in live) continue
            val state = entry.value
            state.idleSamples += frames
            if (state.idleSamples > PHASE_GRACE_SAMPLES) {
                iterator.remove()
                continue
            }
            var p = state.phase + state.rateHz / SAMPLE_RATE * frames
            // A whole cycle may elapse inside one block at a high rate, so the
            // wrap has to be a modulus, not a single subtraction.
            if (p >= 1f) {
                p -= p.toInt().toFloat()
                state.sinceHead = 0
            }
            state.phase = p
        }
    }

    /**
     * Maps a requested level in dB SPL onto digital amplitude.
     *
     * Assumes [REFERENCE_DB] is full scale on the output device, which is an
     * assumption, not a measurement. Monotonic and bounded is all the cue
     * logic needs; it is not a calibration, and NFR-S1's ceiling is not
     * established by it.
     */
    fun dbToAmplitude(db: Float): Float {
        val bounded = db.coerceAtMost(cfg.maxOutputDbSpl)
        return sqrt(exp(((bounded - REFERENCE_DB) / 10f) * LN10)).coerceIn(0f, CLAMP)
    }

    companion object {
        const val SAMPLE_RATE = 48_000
        const val CLICK_HZ = 2_000.0
        const val CLICK_SECONDS = 0.012f
        const val REFERENCE_DB = 85f
        const val CLAMP = 0.9f

        /** How long a silent track keeps its place in the rhythm. */
        const val PHASE_GRACE_SAMPLES = SAMPLE_RATE

        private const val LN10 = 2.302585f
    }
}
