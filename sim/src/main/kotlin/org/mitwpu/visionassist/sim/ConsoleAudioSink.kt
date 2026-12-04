package org.mitwpu.visionassist.sim

import org.mitwpu.visionassist.core.audio.AudioSink
import org.mitwpu.visionassist.core.domain.Cue
import org.mitwpu.visionassist.core.domain.CuePriority
import org.mitwpu.visionassist.core.domain.Fault
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Renders cues as text instead of sound, so the audio *decisions* can be read
 * and asserted on without a device.
 *
 * What this verifies: which obstacles are cued, from what bearing, at what
 * rate, at what priority and level, and when speech is emitted or suppressed.
 * What it cannot verify: whether the resulting sound is actually localisable
 * by a listener. NFR-U5's 80% left/centre/right target is a user-study
 * question and cannot be answered here.
 */
class ConsoleAudioSink(
    private val out: StringBuilder? = null,
) : AudioSink {

    val spoken = mutableListOf<String>()
    val faults = mutableListOf<Fault>()

    /** Every cue set rendered, one entry per frame, for assertions. */
    val rendered = mutableListOf<List<Cue>>()

    /** Peak output level seen, to assert the safety ceiling (FR-D7, NFR-S1). */
    var peakLevelDbSpl = 0f
        private set

    var preemptions = 0
        private set
    var silenced = 0
        private set

    private fun emit(line: String) {
        if (out != null) out.appendLine(line) else println(line)
    }

    override fun render(cues: List<Cue>, levelsDbSpl: Map<Long, Float>) {
        rendered.add(cues)
        levelsDbSpl.values.forEach { if (it > peakLevelDbSpl) peakLevelDbSpl = it }
        if (cues.isEmpty()) {
            emit("        (silence)")
            return
        }
        for (cue in cues) {
            val level = levelsDbSpl[cue.trackId] ?: 0f
            emit(
                "        ${panBar(cue.azimuthDegrees)} " +
                    "${cue.priority.name.padEnd(13)} " +
                    "${format(cue.repetitionRate)} Hz  " +
                    "${format(level)} dB  " +
                    "az ${format(cue.azimuthDegrees)}°"
            )
        }
    }

    override fun preempt(cue: Cue, levelDbSpl: Float) {
        preemptions++
        emit("        !! PRE-EMPT ${cue.priority} at az ${format(cue.azimuthDegrees)}°")
    }

    override fun speak(text: String) {
        spoken.add(text)
        emit("        🗣  \"$text\"")
    }

    override fun announceFault(fault: Fault) {
        faults.add(fault)
        emit("        ** FAULT ${fault.kind}${fault.detail?.let { ": $it" } ?: ""}")
    }

    override fun silence() {
        silenced++
        emit("        (all output silenced)")
    }

    override fun close() = Unit

    /**
     * A left-to-right bar showing where the cue is panned, so a reader can see
     * the directionality the user is meant to hear.
     */
    private fun panBar(azimuthDeg: Float, width: Int = 21): String {
        val clamped = azimuthDeg.coerceIn(-35f, 35f)
        val idx = (((clamped + 35f) / 70f) * (width - 1)).roundToInt().coerceIn(0, width - 1)
        val chars = CharArray(width) { '.' }
        chars[width / 2] = '|'
        chars[idx] = if (abs(azimuthDeg) < 3f) 'O' else if (azimuthDeg < 0) '<' else '>'
        return "[${String(chars)}]"
    }

    private fun format(v: Float): String = String.format("%5.1f", v)
}
