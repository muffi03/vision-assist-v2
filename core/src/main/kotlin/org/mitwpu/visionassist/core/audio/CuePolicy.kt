package org.mitwpu.visionassist.core.audio

import org.mitwpu.visionassist.core.config.AudioConfig
import org.mitwpu.visionassist.core.config.FusionConfig
import org.mitwpu.visionassist.core.domain.Cue
import org.mitwpu.visionassist.core.domain.CuePriority
import org.mitwpu.visionassist.core.domain.DepthConfidence
import org.mitwpu.visionassist.core.domain.HazardKind
import org.mitwpu.visionassist.core.domain.Obstacle
import org.mitwpu.visionassist.core.domain.ObstacleClass
import kotlin.math.roundToInt

/**
 * Module D policy — decides what the user hears (FR-D1, FR-D2, FR-D3, FR-D6,
 * FR-D8, FR-D9).
 *
 * Deliberately contains no synthesis, no threading and no platform types, so
 * the same source runs on Android and on the Raspberry Pi target (NFR-M3).
 * Rendering belongs to [AudioSink].
 */
class CuePolicy(
    private val audio: AudioConfig,
    private val fusion: FusionConfig,
) {

    /**
     * Maps ranked obstacles to cues.
     *
     * @param ambientDbSpl most recent ambient level (FR-D4), used to gate speech
     */
    /** Last priority emitted per track, for de-escalation hysteresis. */
    private val lastPriority = HashMap<Long, CuePriority>()

    fun cuesFor(obstacles: List<Obstacle>, ambientDbSpl: Float): List<Cue> {
        val speechAllowed = ambientDbSpl < audio.speechSuppressionDbSpl &&
            audio.speechVerbosity > 0

        val live = obstacles.mapTo(HashSet()) { it.trackId }
        lastPriority.keys.retainAll(live)

        return obstacles.map { o ->
            val priority = stabilise(o, priorityOf(o))
            Cue(
                trackId = o.trackId,
                priority = priority,
                azimuthDegrees = o.azimuthDegrees,
                repetitionRate = repetitionRateFor(o),
                vocabularyId = audio.vocabularyId,
                spokenLabel = if (speechAllowed) spokenLabelFor(o, priority) else null,
                spokenSubject = subjectFor(o, priority),
                distanceMetres = o.distanceMetres,
            )
        }
    }

    /**
     * Distance encoded as cue rate (FR-D2).
     *
     * Inverse rather than linear in distance: perceived urgency should rise
     * sharply in the last two metres, where the user still has time to stop
     * but not to gently redirect.
     */
    private fun repetitionRateFor(o: Obstacle): Float {
        if (!o.distanceMetres.isFinite()) return audio.minRepetitionRateHz
        val normalised = (o.distanceMetres / fusion.maxRangeMetres).coerceIn(0.05f, 1f)
        val rate = audio.maxRepetitionRateHz * (1f / (1f + 3f * normalised))
        return rate.coerceIn(audio.minRepetitionRateHz, audio.maxRepetitionRateHz)
    }

    /**
     * Damps priority flapping across frames.
     *
     * Risk sits near a band edge for long stretches as a pedestrian closes, and
     * with per-frame depth noise the raw banding oscillates — the user hears the
     * cue change character several times a second, which reads as malfunction
     * and costs exactly the trust NFR-S3 is protecting.
     *
     * The asymmetry is deliberate and is a safety property: escalation applies
     * immediately, while de-escalation must persist for
     * [DEESCALATE_FRAMES] consecutive frames. A cue may become urgent
     * instantly; it may only relax slowly.
     */
    private fun stabilise(o: Obstacle, raw: CuePriority): CuePriority {
        val previous = lastPriority[o.trackId]
        if (previous == null || raw.ordinal <= previous.ordinal) {
            // Lower ordinal means more urgent; escalate without delay.
            lastPriority[o.trackId] = raw
            pendingDowngrade.remove(o.trackId)
            return raw
        }

        val streak = (pendingDowngrade[o.trackId] ?: 0) + 1
        return if (streak >= DEESCALATE_FRAMES) {
            pendingDowngrade.remove(o.trackId)
            lastPriority[o.trackId] = raw
            raw
        } else {
            pendingDowngrade[o.trackId] = streak
            previous
        }
    }

    /** Consecutive frames a lower priority has been requested, per track. */
    private val pendingDowngrade = HashMap<Long, Int>()

    /**
     * Urgency banding (FR-D9).
     *
     * NFR-S3 is enforced here as well as in the risk model: an obstacle whose
     * distance is only weakly known can never reach CRITICAL, because a false
     * critical alert costs more trust than several missed routine ones.
     */
    private fun priorityOf(o: Obstacle): CuePriority {
        if (o.depthConfidence == DepthConfidence.LOW) {
            return if (o.risk >= 0.5f) CuePriority.ELEVATED else CuePriority.ROUTINE
        }
        return when {
            o.hazard != HazardKind.NONE && o.risk >= 0.6f -> CuePriority.CRITICAL
            o.risk >= 0.75f -> CuePriority.CRITICAL
            o.risk >= 0.45f -> CuePriority.ELEVATED
            o.risk >= 0.2f -> CuePriority.ROUTINE
            else -> CuePriority.INFORMATIONAL
        }
    }

    /**
     * What this obstacle is, in one or two words, or null to stay silent.
     *
     * Separated from the phrasing in [spokenLabelFor] so the session report
     * can group by subject, and so the decision about *whether* to speak sits
     * in one place.
     *
     * A click already conveys "obstacle, there, this close", and the original
     * policy spent speech only on hazards whose correct response differs from
     * steering around them. That is still the principle for the ground
     * hazards; what has been added is identity, because identity changes what
     * the user does:
     *
     *  - a door is the one obstacle a user may want to walk *towards*
     *  - a stairway is a decision, not an obstruction
     *  - a person will usually move, and may be spoken to
     *  - a vehicle will not move out of the way, and a closing one sets a
     *    deadline rather than a distance
     */
    private fun subjectFor(o: Obstacle, priority: CuePriority): String? = when {
        o.hazard == HazardKind.STEP_DOWN -> "step down"
        o.hazard == HazardKind.STEP_UP -> "step up"
        o.hazard == HazardKind.DESCENDING_STAIRS -> "stairs down"
        o.hazard == HazardKind.OVERHEAD -> "overhead obstacle"
        o.hazard == HazardKind.ROUGH_SURFACE -> "uneven ground"
        // Everything below is identity rather than hazard, so it is held to a
        // relevance bar: INFORMATIONAL obstacles are ones the fusion layer
        // already judged not worth a cue, and naming them would be chatter.
        priority == CuePriority.INFORMATIONAL -> null
        o.cls == ObstacleClass.DOOR -> "door"
        o.cls == ObstacleClass.STAIRS -> "stairs"
        o.cls == ObstacleClass.PERSON -> "person"
        // "approaching" rather than a distance is the useful word for
        // traffic: a car four metres away and closing at 8 m/s is a
        // half-second problem, and the number alone reads as reassuring.
        o.cls == ObstacleClass.VEHICLE ->
            if (o.approachRate <= CLOSING_MPS) "vehicle approaching" else "vehicle"
        o.cls == ObstacleClass.BICYCLE ->
            if (o.approachRate <= CLOSING_MPS) "bike approaching" else "bike"
        o.cls == ObstacleClass.ANIMAL -> "animal"
        audio.speechVerbosity >= 2 -> o.cls.name.lowercase().replace('_', ' ')
        else -> null
    }

    /**
     * The sentence to speak: subject, direction, then range.
     *
     * Direction comes before distance because it is what the user acts on
     * first — you turn before you decide how far to go — and because a
     * listener who stops attending after two words still gets the useful
     * half.
     */
    private fun spokenLabelFor(o: Obstacle, priority: CuePriority): String? {
        val what = subjectFor(o, priority) ?: return null
        val where = bearingWord(o.azimuthDegrees)
        val range = distanceWord(o.distanceMetres)
        return if (range == null) "$what $where" else "$what $where, $range"
    }

    /**
     * Range as a spoken quantity, or null when there is no usable one.
     *
     * Rounded to whole metres. Monocular depth carries about 20% error
     * (NFR-A3), so "three point four metres" would be announcing precision
     * the device does not have, and at walking pace the half-metre does not
     * change what anyone does.
     */
    private fun distanceWord(metres: Float): String? {
        if (!metres.isFinite() || metres <= 0f) return null
        val whole = metres.roundToInt().coerceAtLeast(1)
        return if (whole == 1) "1 metre" else "$whole metres"
    }

    private fun bearingWord(azimuthDegrees: Float): String = when {
        azimuthDegrees <= -AHEAD_BAND_DEGREES -> "on your left"
        azimuthDegrees >= AHEAD_BAND_DEGREES -> "on your right"
        else -> "ahead"
    }

    private companion object {
        /** Frames a downgrade must persist before it is applied. */
        const val DEESCALATE_FRAMES = 5

        /** Half-width of the "ahead" band, matching NFR-A4's bearing claim. */
        const val AHEAD_BAND_DEGREES = 15f

        /**
         * Closing speed, metres per second, past which a vehicle is called
         * "approaching" instead of being given a range. Negative is closing.
         */
        const val CLOSING_MPS = -0.5f
    }
}
