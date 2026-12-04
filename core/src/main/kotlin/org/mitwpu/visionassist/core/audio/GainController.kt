package org.mitwpu.visionassist.core.audio

import org.mitwpu.visionassist.core.config.AudioConfig
import org.mitwpu.visionassist.core.domain.Cue

/**
 * Adaptive gain and the hearing-safety ceiling (FR-D5, FR-D7, NFR-S1).
 *
 * Open-ear drivers buy unobstructed natural hearing (NFR-U4) at the cost of
 * vulnerability to masking (C-6). This class is the compensation, and it is
 * also the last line of defence on output level: [maxOutputDbSpl] is a
 * hearing-safety limit, so no code path may exceed it regardless of ambient
 * level, profile, or fault state.
 */
class GainController(private val cfg: AudioConfig) {

    private var smoothedAmbient = QUIET_ROOM_DB

    /** Ingests an ambient measurement (FR-D4, sampled at >= 2 Hz per NFR-P5). */
    fun observeAmbient(dbSpl: Float) {
        // Slow attack, slower release: gain that chases every passing vehicle
        // is more distracting than one that tracks the general noise floor.
        val alpha = if (dbSpl > smoothedAmbient) 0.3f else 0.1f
        smoothedAmbient = alpha * dbSpl + (1 - alpha) * smoothedAmbient
    }

    val ambientDbSpl: Float get() = smoothedAmbient

    /**
     * Target output level for a cue, in dB SPL at the ear.
     *
     * Holds a roughly constant signal-to-noise margin above the ambient floor
     * so cues stay audible in traffic without becoming painful indoors, then
     * clamps hard at the safety ceiling.
     */
    fun targetLevelFor(cue: Cue): Float {
        val margin = when (cue.priority) {
            org.mitwpu.visionassist.core.domain.CuePriority.CRITICAL -> 12f
            org.mitwpu.visionassist.core.domain.CuePriority.ELEVATED -> 9f
            org.mitwpu.visionassist.core.domain.CuePriority.ROUTINE -> 6f
            org.mitwpu.visionassist.core.domain.CuePriority.INFORMATIONAL -> 4f
        }
        val desired = smoothedAmbient + margin
        return desired.coerceIn(MIN_OUTPUT_DB, cfg.maxOutputDbSpl)
    }

    /** True when ambient noise warrants dropping non-urgent speech (FR-D6). */
    val speechSuppressed: Boolean
        get() = smoothedAmbient >= cfg.speechSuppressionDbSpl

    private companion object {
        const val QUIET_ROOM_DB = 40f
        const val MIN_OUTPUT_DB = 45f
    }
}
