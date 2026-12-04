package org.mitwpu.visionassist.core.audio

import org.mitwpu.visionassist.core.domain.Cue
import org.mitwpu.visionassist.core.domain.Fault

/**
 * Platform audio boundary (PF-6, PF-8).
 *
 * Android implements this over AAudio/Oboe (SI-1); the Pi target implements it
 * over ALSA. Core policy code depends only on this interface, which is what
 * lets Modules C and D ship unchanged to both (NFR-M3).
 */
interface AudioSink : AutoCloseable {

    /**
     * Renders or updates the active cue set. Implementations must diff against
     * the currently sounding cues by [Cue.trackId] rather than restarting
     * playback, so a persistent obstacle produces a steady rhythm.
     *
     * @param levelsDbSpl per-cue target level from [GainController]
     */
    fun render(cues: List<Cue>, levelsDbSpl: Map<Long, Float>)

    /**
     * Pre-empts everything currently sounding for an urgent hazard (FR-D9).
     * Must take effect within the NFR-P1 latency budget.
     */
    fun preempt(cue: Cue, levelDbSpl: Float)

    /** Speaks a label via platform TTS (SI-3, FR-D8). Offline voice data only. */
    fun speak(text: String)

    /**
     * Announces a fault with a distinct non-speech tone (FR-F2, UI-5, NFR-R3).
     *
     * "Fail loudly" is a product principle: a device that stops working
     * silently is more dangerous than no device, so this must never be
     * suppressed by the adaptive-gain or verbosity logic.
     */
    fun announceFault(fault: Fault)

    /** Silences all output. Used on stop and on critical failure (NFR-S4). */
    fun silence()
}
