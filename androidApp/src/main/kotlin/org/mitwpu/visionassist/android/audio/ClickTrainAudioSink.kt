package org.mitwpu.visionassist.android.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.os.Build
import android.util.Log
import org.mitwpu.visionassist.core.audio.AudioSink
import org.mitwpu.visionassist.core.audio.CueSynth
import org.mitwpu.visionassist.core.config.AudioConfig
import org.mitwpu.visionassist.core.domain.Cue
import org.mitwpu.visionassist.core.domain.CuePriority
import org.mitwpu.visionassist.core.domain.Fault
import kotlin.math.PI
import kotlin.math.sin

/**
 * Audible cue rendering over [AudioTrack] (FR-D1, FR-D2, FR-D3).
 *
 * SI-1 specifies Oboe. Oboe is C++ and would pull in the NDK, a CMake build
 * and a JNI layer; AudioTrack in [AudioTrack.PERFORMANCE_MODE_LOW_LATENCY]
 * is routed through AAudio by the platform on Android 8.1 and later, which
 * reaches the same driver by a shorter path for this amount of work. The
 * synthesis below is deliberately independent of the output API, so moving to
 * Oboe later is a change of sink, not of sound.
 *
 * Distance is carried by repetition rate, not pitch (FR-D2): a faster click
 * train reads as nearer without the alarm quality a rising pitch gives, and
 * it stays legible when several cues sound at once.
 *
 * ## What this does not do
 *
 * Spatialisation here is constant-power amplitude panning, not binaural. It
 * places a cue on the left-right axis and nothing more: no elevation, no
 * front-back distinction, no HRTF. NFR-A4's 15-degree bearing accuracy is
 * about what the *pipeline* computes, and panning cannot be assumed to convey
 * it — that needs a listening test (FR-D3 is not verified by this class).
 *
 * The level in dB SPL cannot be honoured in software. [AudioTrack] controls
 * digital amplitude; actual level at the ear depends on the headphone, the
 * volume setting and the fit. [dbToAmplitude] maps the requested level onto
 * digital gain against an assumed reference, and the hard clamp below bounds
 * *digital* output only. NFR-S1's 85 dB ceiling is a hearing-safety limit and
 * remains unverified until measured with a calibrated meter on the real
 * hardware — nothing in this file may be read as establishing it.
 *
 * ## Output buffer, and why it is sized from the device
 *
 * The buffer is the last term in NFR-P1 and the easiest one to overlook. A
 * cue the pipeline has already computed is not audible until the samples
 * carrying it reach the driver, so whatever is queued ahead of them is added
 * to glass-to-audio in full. This class asks for
 * [AudioTrack.PERFORMANCE_MODE_LOW_LATENCY], and an earlier revision then
 * forced a floor of a tenth of a second of samples — which both contradicted
 * that request and spent 100 ms of a 250 ms budget on nothing, on top of
 * making every change of rate or level arrive that much later than the frame
 * it came from.
 *
 * It is now sized from what the device reports: [BURSTS] times the native
 * burst in [AudioManager.PROPERTY_OUTPUT_FRAMES_PER_BUFFER], falling back to
 * the platform's stated minimum only if the shorter buffer will not open.
 * Blocks are written one burst at a time, so the producer wakes on the same
 * cadence the mixer consumes on. On the Exynos 2500 the platform grants 40 ms
 * rather than the 16 ms asked for, which is still a 60 ms saving.
 *
 * [status] carries the achieved figure and [underruns] is the check that pays
 * for it: a buffer short enough to glitch would trade uneven timing for
 * crackle, which is not a trade, so the count is on screen rather than
 * assumed to be zero.
 */
class ClickTrainAudioSink(context: Context, private val cfg: AudioConfig) : AudioSink {

    private val synth = CueSynth(cfg)
    @Volatile private var voices: List<CueSynth.Voice> = emptyList()
    @Volatile private var running = true

    /** The cue that pre-empted, and how many samples it holds the floor for. */
    @Volatile private var urgent: CueSynth.Voice? = null
    @Volatile private var urgentSamples: Int = 0
    @Volatile private var fault: Long = 0

    private val track: AudioTrack
    private val thread: Thread

    /** Frames per write, matched to the device's native burst. */
    private val blockFrames: Int

    /** Output buffer and routing, as resolved on this device, for the readout. */
    @Volatile
    var status: String = "starting"
        private set

    /**
     * Times the mixer ran out of samples, or -1 where the platform cannot say.
     *
     * The honest counterweight to a small buffer. Non-zero means the buffer is
     * too short for this device and the clicks are being interrupted by the
     * output stage rather than by the policy.
     */
    val underruns: Int
        get() = if (Build.VERSION.SDK_INT >= 24) runCatching { track.underrunCount }.getOrDefault(-1) else -1

    init {
        val manager = context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
        val nativeBurst = manager
            ?.getProperty(AudioManager.PROPERTY_OUTPUT_FRAMES_PER_BUFFER)
            ?.toIntOrNull()
            ?.takeIf { it in 16..4096 }
        val nativeRate = manager
            ?.getProperty(AudioManager.PROPERTY_OUTPUT_SAMPLE_RATE)
            ?.toIntOrNull()
        blockFrames = nativeBurst ?: FALLBACK_BLOCK_FRAMES

        // Ask for a few bursts, and only fall back to the platform's stated
        // minimum if that will not open.
        //
        // getMinBufferSize is sized for an ordinary streaming track and on
        // this device returns 80 ms for stereo float at 48 kHz, which is more
        // than six times the burst. Clamping up to it is what the previous
        // revision did — under a request for
        // PERFORMANCE_MODE_LOW_LATENCY, which exists precisely so a buffer
        // may be shorter than that. The builder accepts the smaller request
        // when the fast mixer can serve it and refuses when it cannot, so the
        // refusal is the thing to handle, not a figure to pre-empt.
        //
        // On the Exynos 2500 that halves it: 768 frames asked, 1920 granted,
        // 40 ms against the 100 ms this used to force. The fast path itself is
        // declined — the track reports `default mode` — and two likely causes
        // were tested on the device and ruled out: 16-bit output in place of
        // float, and USAGE_MEDIA in place of USAGE_ASSISTANCE_ACCESSIBILITY.
        // Both returned the same 1920 frames in default mode, so 40 ms is this
        // device's floor for a track of this shape, not something the
        // configuration here is giving away. The accessibility usage is kept,
        // because ducking music and surviving Do Not Disturb are worth more to
        // this product than 24 ms would be even if they were on offer.
        val wanted = blockFrames * BURSTS * CHANNELS * BYTES_PER_SAMPLE
        val platformMin = AudioTrack.getMinBufferSize(
            CueSynth.SAMPLE_RATE, AudioFormat.CHANNEL_OUT_STEREO, AudioFormat.ENCODING_PCM_FLOAT,
        )
        var fellBack = false
        track = openTrack(wanted) ?: run {
            fellBack = true
            openTrack(maxOf(wanted, platformMin))
                ?: error("AudioTrack would not open at $wanted or $platformMin bytes")
        }

        track.play()

        // Reported rather than assumed: the platform may hand back a different
        // buffer than the one asked for, and a figure nobody reads is a figure
        // nobody notices is wrong.
        val frames = runCatching { track.bufferSizeInFrames }.getOrDefault(-1)
        val millis = if (frames > 0) frames * 1000f / CueSynth.SAMPLE_RATE else Float.NaN
        val rateNote = when {
            nativeRate == null -> "device rate unreported"
            nativeRate != CueSynth.SAMPLE_RATE -> "RESAMPLED from ${CueSynth.SAMPLE_RATE} to $nativeRate"
            else -> "native $nativeRate Hz"
        }
        // Low latency is granted, not requested: say which was given.
        val granted = if (Build.VERSION.SDK_INT >= 26) {
            when (runCatching { track.performanceMode }.getOrNull()) {
                AudioTrack.PERFORMANCE_MODE_LOW_LATENCY -> "low-latency"
                AudioTrack.PERFORMANCE_MODE_POWER_SAVING -> "POWER SAVING"
                else -> "default mode"
            }
        } else "mode unreported"
        status = "%.1f ms (%d frames), %s".format(millis, frames, granted)
        Log.i(
            TAG,
            "output buffer: $status, $rateNote; device burst ${nativeBurst ?: "unreported"}, " +
                "asked ${wanted / (CHANNELS * BYTES_PER_SAMPLE)} frames, " +
                "platform minimum ${platformMin / (CHANNELS * BYTES_PER_SAMPLE)} frames" +
                if (fellBack) " — FELL BACK to the platform minimum" else "",
        )

        thread = Thread({ renderLoop() }, "cue-audio").apply {
            priority = Thread.MAX_PRIORITY
            start()
        }
    }

    /**
     * Opens a track with the given buffer, or null if the platform refuses it.
     *
     * A builder that returns an object in a state other than INITIALIZED has
     * still allocated one, so it is released before the caller tries a larger
     * buffer — otherwise a fallback leaks the track it was falling back from.
     */
    private fun openTrack(bufferBytes: Int): AudioTrack? {
        val built = runCatching { buildTrack(bufferBytes) }.getOrNull() ?: return null
        if (built.state == AudioTrack.STATE_INITIALIZED) return built
        built.release()
        return null
    }

    private fun buildTrack(bufferBytes: Int): AudioTrack =
        AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    // Assistance, not media: this must duck music rather than
                    // be ducked by it, and must survive Do Not Disturb.
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .setSampleRate(CueSynth.SAMPLE_RATE)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                    .build()
            )
            .setBufferSizeInBytes(bufferBytes)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
            .build()

    // ---- AudioSink ----

    override fun render(cues: List<Cue>, levelsDbSpl: Map<Long, Float>) {
        voices = synth.voicesFor(cues, levelsDbSpl)
    }

    /**
     * Holds the floor for an urgent hazard (FR-D9).
     *
     * An earlier revision replaced the mix with the urgent voice for exactly
     * one block and then released it. At a 256-frame block that is 5.3 ms,
     * which at the 12 Hz pre-emption rate is a one-in-sixteen
     * chance of containing a click at all: the alert was usually inaudible,
     * and what the listener did get was a hole punched in the cues that were
     * already sounding. So it latches for [PREEMPT_MILLIS] — several clicks,
     * long enough to read as an alert — and the rest of the scene is ducked
     * rather than cut, because a user being warned about one hazard still
     * needs to know the others are there.
     *
     * [org.mitwpu.visionassist.core.NavigationPipeline] re-arms this only on
     * the transition into CRITICAL, so a hazard that stays critical does not
     * retrigger it and chop the train it is trying to deliver.
     */
    override fun preempt(cue: Cue, levelDbSpl: Float) {
        urgent = CueSynth.Voice(
            trackId = cue.trackId,
            rateHz = cfg.maxRepetitionRateHz,
            pan = (cue.azimuthDegrees / 90f).coerceIn(-1f, 1f),
            amplitude = synth.dbToAmplitude(levelDbSpl),
        )
        urgentSamples = CueSynth.SAMPLE_RATE * PREEMPT_MILLIS / 1000
    }

    override fun speak(text: String) {
        // TTS is a separate concern (SI-3) and is not wired here; saying so is
        // better than a silent no-op that reads as working.
        Log.i(TAG, "speak (not implemented): $text")
    }

    override fun announceFault(fault: Fault) {
        // "Fail loudly" — never suppressed by adaptive gain (FR-F2, NFR-R3).
        this.fault = CueSynth.SAMPLE_RATE.toLong() / 2
        Log.w(TAG, "fault: ${fault.kind}")
    }

    override fun silence() {
        voices = emptyList()
        urgent = null
        urgentSamples = 0
    }

    override fun close() {
        running = false
        thread.join(500)
        runCatching { track.stop() }
        track.release()
    }

    // ---- synthesis ----

    private var faultPhase = 0.0

    private fun renderLoop() {
        val buf = FloatArray(blockFrames * CHANNELS)
        val frames = blockFrames
        while (running) {
            synth.fill(buf, activeVoices(frames))

            if (fault > 0) {
                for (i in 0 until buf.size / 2) {
                    faultPhase += 2.0 * PI * FAULT_HZ / CueSynth.SAMPLE_RATE
                    val s = sin(faultPhase).toFloat() * FAULT_AMPLITUDE
                    buf[i * 2] += s
                    buf[i * 2 + 1] += s
                }
                fault -= buf.size / 2
                for (i in buf.indices) buf[i] = buf[i].coerceIn(-CueSynth.CLAMP, CueSynth.CLAMP)
            }
            track.write(buf, 0, buf.size, AudioTrack.WRITE_BLOCKING)
        }
    }

    /**
     * The mix for one block: the pre-empting cue over a ducked scene, or the
     * scene alone.
     *
     * The pre-empting track is removed from the ducked set rather than left in
     * it. Both entries carry the same [Cue.trackId], and the synth keeps one
     * rhythm per track id, so rendering both would advance that track's phase
     * twice in a block and tear the beat the pre-emption is meant to deliver.
     * Dropping the quiet copy also hands the urgent voice the same phase the
     * ordinary one had, so the handoff changes the tempo and nothing else.
     */
    private fun activeVoices(frames: Int): List<CueSynth.Voice> {
        val u = urgent
        if (u == null || urgentSamples <= 0) return voices
        urgentSamples -= frames
        if (urgentSamples <= 0) urgent = null
        val scene = voices.asSequence()
            .filter { it.trackId != u.trackId }
            .map { it.copy(amplitude = it.amplitude * DUCK) }
        return listOf(u) + scene
    }

    private companion object {
        const val TAG = "CueAudio"
        const val FAULT_HZ = 440.0
        const val FAULT_AMPLITUDE = 0.25f

        const val CHANNELS = 2
        const val BYTES_PER_SAMPLE = 4

        /**
         * Bursts held in the output buffer.
         *
         * Two is the theoretical floor and leaves no slack for a producer that
         * is not a realtime thread. Four, at this device's 192-frame burst, is
         * 16 ms: enough that an ordinary thread scheduled late still arrives
         * before the mixer runs dry, and short enough that the buffer stops
         * being a term worth arguing about in a 250 ms budget. [underruns] is
         * what says whether that held.
         */
        const val BURSTS = 4

        /** Used when the device does not report its native burst. */
        const val FALLBACK_BLOCK_FRAMES = 256

        /** How long a pre-emption holds the floor. */
        const val PREEMPT_MILLIS = 400

        /** Level the rest of the scene drops to under a pre-emption, about -10 dB. */
        const val DUCK = 0.3f
    }
}
