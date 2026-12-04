package org.mitwpu.visionassist.android.audio

import org.mitwpu.visionassist.core.audio.AudioSink
import org.mitwpu.visionassist.core.domain.Cue
import org.mitwpu.visionassist.core.domain.Fault
import java.util.concurrent.atomic.AtomicReference

/**
 * An [AudioSink] that records what would have been played, and plays nothing.
 *
 * This is **not** Module D. Oboe synthesis, spatialisation and TTS are still
 * unimplemented; this exists so the live pipeline can be driven and observed
 * before any of that lands. Keeping it deliberately silent also keeps it
 * honest — a sink that beeped would invite the conclusion that FR-D* works.
 *
 * [render] is called from the capture thread and read from the UI thread, so
 * the snapshot is swapped atomically rather than mutated in place.
 */
class DiagnosticAudioSink : AudioSink {

    data class Snapshot(
        val cues: List<Cue> = emptyList(),
        val levels: Map<Long, Float> = emptyMap(),
        val preempted: List<Long> = emptyList(),
        val spoken: List<String> = emptyList(),
        val faults: List<Fault> = emptyList(),
        val renders: Long = 0,
    )

    private val state = AtomicReference(Snapshot())

    fun snapshot(): Snapshot = state.get()

    override fun render(cues: List<Cue>, levelsDbSpl: Map<Long, Float>) {
        state.updateAndGet {
            it.copy(cues = cues, levels = levelsDbSpl, renders = it.renders + 1)
        }
    }

    override fun preempt(cue: Cue, levelDbSpl: Float) {
        state.updateAndGet { it.copy(preempted = (it.preempted + cue.trackId).takeLast(8)) }
    }

    override fun speak(text: String) {
        state.updateAndGet { it.copy(spoken = (it.spoken + text).takeLast(6)) }
    }

    override fun announceFault(fault: Fault) {
        state.updateAndGet { it.copy(faults = (it.faults + fault).takeLast(6)) }
    }

    override fun silence() {
        state.updateAndGet { it.copy(cues = emptyList(), levels = emptyMap()) }
    }

    override fun close() = Unit
}
