package org.mitwpu.visionassist.android.audio

import org.mitwpu.visionassist.core.audio.AudioSink
import org.mitwpu.visionassist.core.domain.Cue
import org.mitwpu.visionassist.core.domain.Fault

/**
 * Fans every call out to several sinks.
 *
 * Lets the device sound and report at once: the audible sink makes the cue,
 * the diagnostic sink keeps the record the readout and the benchmark harness
 * read. A failure in one must not silence the other, so each call is
 * isolated — losing the on-screen trace is a nuisance, losing the cue is the
 * product.
 */
class TeeAudioSink(private vararg val sinks: AudioSink) : AudioSink {

    private inline fun each(what: String, body: (AudioSink) -> Unit) {
        for (s in sinks) {
            try {
                body(s)
            } catch (t: Throwable) {
                android.util.Log.w("TeeAudio", "$what failed in ${s::class.java.simpleName}: ${t.message}")
            }
        }
    }

    override fun render(cues: List<Cue>, levelsDbSpl: Map<Long, Float>) = each("render") { it.render(cues, levelsDbSpl) }
    override fun preempt(cue: Cue, levelDbSpl: Float) = each("preempt") { it.preempt(cue, levelDbSpl) }
    override fun speak(text: String) = each("speak") { it.speak(text) }
    override fun announceFault(fault: Fault) = each("fault") { it.announceFault(fault) }
    override fun silence() = each("silence") { it.silence() }
    override fun close() = each("close") { it.close() }
}
