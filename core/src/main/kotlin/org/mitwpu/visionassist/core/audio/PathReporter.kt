package org.mitwpu.visionassist.core.audio

import org.mitwpu.visionassist.core.config.AudioConfig
import kotlin.math.roundToInt

/**
 * Speaks how much of the path ahead is walkable (FR-D8).
 *
 * The click train says where obstacles are. It cannot say that the way ahead
 * is open, because silence already means "no cue" — which is the same sound
 * as a device that has stopped working, a camera facing a wall, and a clear
 * corridor. A user cannot act on that ambiguity, so the walkable fraction is
 * worth saying out loud.
 *
 * ## Why this is not simply announced every frame
 *
 * At five frames a second a per-frame readout would be continuous talking,
 * and the number itself jitters: segmentation is per-pixel and the fraction
 * moves by a few percent frame to frame with no change in the world. So it
 * speaks on a change of *state*, and the states carry hysteresis — the
 * fraction has to cross back past a separate exit threshold before the state
 * reverts, which is what stops a corridor that measures 0.69, 0.71, 0.69
 * from narrating itself.
 *
 * Blocked is re-announced on a timer, unlike the other states. A path that is
 * still blocked ten seconds later is the one case where repeating is more
 * useful than staying quiet.
 */
class PathReporter(private val audio: AudioConfig) {

    enum class State { UNKNOWN, CLEAR, NARROW, BLOCKED }

    var state: State = State.UNKNOWN
        private set

    /** Null until the first announcement; 0 is a legitimate clock reading. */
    private var lastSpokenNanos: Long? = null

    /**
     * The sentence to speak, or null to stay quiet.
     *
     * @param walkableFraction share of the corridor ahead that is walkable
     * @param samples ground pixels behind the fraction; too few means the
     *   segmenter had nothing to say, which is not the same as "blocked"
     * @param ambientDbSpl current ambient level, for the FR-D6 speech gate
     */
    fun update(
        walkableFraction: Float,
        samples: Int,
        ambientDbSpl: Float,
        nowNanos: Long,
    ): String? {
        if (audio.speechVerbosity <= 0) return null

        // Not enough ground to judge. The state is reset rather than held, so
        // the next real reading is announced instead of being swallowed as
        // "no change" after the camera comes back off a wall.
        if (samples < MIN_SAMPLES || !walkableFraction.isFinite()) {
            state = State.UNKNOWN
            return null
        }

        val next = classify(walkableFraction)
        val changed = next != state
        val since = lastSpokenNanos?.let { nowNanos - it }
        val blockedDue = next == State.BLOCKED && (since == null || since >= BLOCKED_REPEAT_NANOS)
        state = next
        if (!changed && !blockedDue) return null

        // FR-D6: the gate is applied after the state is updated, so speech
        // suppressed by noise does not leave the reporter thinking it still
        // has something to announce once the noise passes.
        if (ambientDbSpl >= audio.speechSuppressionDbSpl) return null
        if (changed && since != null && since < MIN_GAP_NANOS) return null

        lastSpokenNanos = nowNanos
        // Rounded to five, because the underlying number does not carry
        // single-percent precision and reading it out would imply it does.
        val pct = (walkableFraction * 100f / 5f).roundToInt() * 5
        return when (next) {
            State.CLEAR -> "path clear, $pct percent"
            State.NARROW -> "path narrow, $pct percent"
            State.BLOCKED -> "path blocked, $pct percent"
            State.UNKNOWN -> null
        }
    }

    private fun classify(f: Float): State = when (state) {
        // Hysteresis: leaving a state needs a wider move than entering it.
        State.CLEAR -> if (f < CLEAR_EXIT) narrowOrBlocked(f) else State.CLEAR
        State.BLOCKED -> if (f >= BLOCKED_EXIT) narrowOrClear(f) else State.BLOCKED
        else -> when {
            f >= CLEAR_ENTER -> State.CLEAR
            f < BLOCKED_ENTER -> State.BLOCKED
            else -> State.NARROW
        }
    }

    private fun narrowOrBlocked(f: Float) =
        if (f < BLOCKED_ENTER) State.BLOCKED else State.NARROW

    private fun narrowOrClear(f: Float) =
        if (f >= CLEAR_ENTER) State.CLEAR else State.NARROW

    private companion object {
        /** Ground pixels below which the fraction is not worth speaking. */
        const val MIN_SAMPLES = 150

        const val CLEAR_ENTER = 0.70f
        const val CLEAR_EXIT = 0.62f

        /** Matches GroundAnalyser.BLOCKED_FRACTION, with an exit band above it. */
        const val BLOCKED_ENTER = 0.35f
        const val BLOCKED_EXIT = 0.43f

        /** Minimum gap between announcements, so a boundary cannot chatter. */
        const val MIN_GAP_NANOS = 3_000_000_000L

        /** A path still blocked after this long is worth saying again. */
        const val BLOCKED_REPEAT_NANOS = 10_000_000_000L
    }
}
