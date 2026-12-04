package org.mitwpu.visionassist.android.audio

import android.content.Context
import android.media.AudioAttributes
import android.speech.tts.TextToSpeech
import android.util.Log
import org.mitwpu.visionassist.core.audio.AudioSink
import org.mitwpu.visionassist.core.domain.Cue
import org.mitwpu.visionassist.core.domain.Fault
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Spoken output over the platform TTS engine (SI-3, FR-D8).
 *
 * Only [speak] and [announceFault] do anything here. Cue rendering stays in
 * [ClickTrainAudioSink]: the click train carries direction and distance
 * continuously, and speech carries the handful of things a click cannot say.
 * Both sinks sit behind [TeeAudioSink], so this adds a voice without taking
 * the clicks away.
 *
 * ## Why an offline voice matters
 *
 * A network voice would put an HTTP round trip on the path between seeing a
 * step and saying "step down", which NFR-P1 has no room for and a basement
 * or a street with no signal has no answer for. The engine is asked for a
 * voice that declares no network requirement, and [status] records what it
 * settled on so the readout can admit it when only a network voice exists
 * rather than quietly depending on one.
 *
 * ## Queueing
 *
 * Utterances queue rather than interrupt. The pipeline already speaks a given
 * track at most once every four seconds, so the queue stays short, and
 * flushing instead would clip a warning halfway through the word that
 * identifies it — "step" and "stairs" are three phonemes apart.
 */
class TtsAudioSink(context: Context) : AudioSink {

    @Volatile
    private var engine: TextToSpeech? = null

    private val ready = AtomicBoolean(false)

    /** What the engine settled on, for the on-screen readout. */
    @Volatile
    var status: String = "starting"
        private set

    /** Utterances dropped because the engine was not up yet. */
    @Volatile
    var dropped: Int = 0
        private set

    /** Last announcement per fault kind; keyed by name, pipeline thread only. */
    private val lastFaultNanos = HashMap<String, Long>()

    private var counter = 0L

    init {
        // The listener fires later, on the main thread, so `engine` is already
        // assigned by the time configure() runs. Guarded anyway.
        engine = TextToSpeech(context.applicationContext) { code ->
            if (code == TextToSpeech.SUCCESS) {
                engine?.let { configure(it) }
            } else {
                status = "unavailable (init code $code)"
                Log.w(TAG, "TTS init failed with $code; speech is off")
            }
        }
    }

    private fun configure(tts: TextToSpeech) {
        // Prefer the device's own locale, then English, so an installed
        // en-IN or en-GB voice is used before a US one is forced.
        val locale = listOf(Locale.getDefault(), Locale.UK, Locale.US).firstOrNull {
            runCatching { tts.isLanguageAvailable(it) >= TextToSpeech.LANG_AVAILABLE }
                .getOrDefault(false)
        }
        if (locale != null) runCatching { tts.language = locale }

        // USAGE_ASSISTANCE_ACCESSIBILITY, not USAGE_MEDIA: it tells the
        // platform this is navigation the user depends on, so it ducks music
        // instead of being ducked by it, and it survives Do Not Disturb.
        runCatching {
            tts.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
        }

        val offline = runCatching {
            tts.voices
                ?.filter { !it.isNetworkConnectionRequired }
                ?.filter { locale == null || it.locale.language == locale.language }
                ?.minByOrNull { it.latency }
        }.getOrNull()

        status = if (offline != null) {
            runCatching { tts.voice = offline }
            "ready — ${offline.name}, offline"
        } else {
            Log.w(TAG, "no offline voice for $locale; speech may need a network")
            "ready — ${locale ?: "default"}, NO OFFLINE VOICE"
        }
        ready.set(true)
        Log.i(TAG, "TTS $status")
    }

    /** Clicks are not this sink's job. */
    override fun render(cues: List<Cue>, levelsDbSpl: Map<Long, Float>) = Unit

    override fun preempt(cue: Cue, levelDbSpl: Float) = Unit

    override fun speak(text: String) {
        val tts = engine
        if (tts == null || !ready.get()) {
            // Dropped rather than queued: by the time an engine that was not
            // ready becomes ready, the hazard that prompted this may be
            // behind the user, and a late warning is worse than none.
            dropped++
            Log.i(TAG, "dropped (engine not ready): $text")
            return
        }
        runCatching { tts.speak(text, TextToSpeech.QUEUE_ADD, null, "va-${counter++}") }
            .onFailure { Log.w(TAG, "speak failed: ${it.message}") }
    }

    /**
     * Names the fault as well as sounding it.
     *
     * [ClickTrainAudioSink] already plays the non-speech tone FR-F2 requires;
     * this says which fault it was, which is the difference between "something
     * is wrong" and "depth is gone, so distances are not to be trusted".
     * Rate-limited per kind, because a fault that recurs every frame would
     * otherwise talk over everything else.
     */
    override fun announceFault(fault: Fault) {
        val now = System.nanoTime()
        val key = fault.kind.name
        val last = lastFaultNanos[key]
        if (last != null && now - last < FAULT_REPEAT_NANOS) return
        lastFaultNanos[key] = now
        speak(fault.kind.name.lowercase().replace('_', ' '))
    }

    override fun silence() {
        runCatching { engine?.stop() }
    }

    override fun close() {
        runCatching { engine?.stop() }
        runCatching { engine?.shutdown() }
        engine = null
        ready.set(false)
        status = "closed"
    }

    private companion object {
        const val TAG = "TtsAudio"

        /** Minimum gap before the same fault kind is spoken again. */
        const val FAULT_REPEAT_NANOS = 15_000_000_000L
    }
}
