package org.mitwpu.visionassist.android.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import kotlin.math.log10
import kotlin.math.sqrt

/**
 * Estimates ambient sound level for adaptive gain (FR-D4, HI-3).
 *
 * Without this, [org.mitwpu.visionassist.core.audio.GainController] sits at
 * its quiet-room default forever, so cues stay at roughly 49 dB whether the
 * user is indoors or beside traffic — and C-6 is precisely that open-ear
 * audio gets masked by environmental noise. Speech suppression (FR-D6) is
 * gated on the same reading and is equally inert without it.
 *
 * ## The number this produces is not calibrated SPL
 *
 * A phone microphone reports digital full-scale, not pressure. Converting to
 * dB SPL needs the microphone's sensitivity, which Android does not expose
 * and which varies by device. [REFERENCE_OFFSET_DB] maps RMS onto a plausible
 * range so the adaptive logic has something monotonic to work with; it is an
 * assumption and not a measurement, and an absolute claim about ambient dB
 * SPL cannot rest on it. What it does support is relative behaviour: louder
 * surroundings raise the cue level, quieter ones lower it.
 *
 * HI-3 specifies a frame-mounted MEMS microphone. This uses whatever the
 * platform offers as the default source, which on a phone is its own mic.
 */
class AmbientMonitor(private val onSample: (Float) -> Unit) {

    @Volatile private var running = false
    private var thread: Thread? = null

    /** Latest estimate, for display. NaN until the first sample. */
    @Volatile var lastDb: Float = Float.NaN
        private set

    @Volatile var state: String = "not started"
        private set

    /** Requires RECORD_AUDIO; the caller is expected to have obtained it. */
    @SuppressLint("MissingPermission")
    fun start() {
        if (running) return
        val minBytes = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT,
        )
        if (minBytes <= 0) {
            state = "unavailable: AudioRecord reports no usable buffer size"
            return
        }

        val record = try {
            AudioRecord.Builder()
                // UNPROCESSED where available: automatic gain control would
                // flatten exactly the loudness differences being measured.
                .setAudioSource(MediaRecorder.AudioSource.UNPROCESSED)
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                        .setSampleRate(SAMPLE_RATE)
                        .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                        .build()
                )
                .setBufferSizeInBytes(minBytes * 2)
                .build()
                .takeIf { it.state == AudioRecord.STATE_INITIALIZED }
                ?: error("UNPROCESSED source not initialised")
        } catch (t: Throwable) {
            // Not every device offers UNPROCESSED; the default mic still
            // tracks relative loudness, which is what the gain logic needs.
            try {
                AudioRecord.Builder()
                    .setAudioSource(MediaRecorder.AudioSource.MIC)
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                            .setSampleRate(SAMPLE_RATE)
                            .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                            .build()
                    )
                    .setBufferSizeInBytes(minBytes * 2)
                    .build()
                    .takeIf { it.state == AudioRecord.STATE_INITIALIZED }
                    ?: error("microphone not initialised")
            } catch (t2: Throwable) {
                state = "unavailable: ${t2::class.java.simpleName}: ${t2.message?.take(90)}"
                Log.w(TAG, "ambient monitor unavailable", t2)
                return
            }
        }

        running = true
        state = "running (${if (record.audioSource == MediaRecorder.AudioSource.UNPROCESSED) "unprocessed" else "default mic"})"
        thread = Thread({ loop(record) }, "ambient").apply { start() }
    }

    private fun loop(record: AudioRecord) {
        val buf = FloatArray(SAMPLE_RATE / 10)
        try {
            record.startRecording()
            while (running) {
                val n = record.read(buf, 0, buf.size, AudioRecord.READ_BLOCKING)
                if (n <= 0) continue
                var sum = 0.0
                for (i in 0 until n) sum += buf[i].toDouble() * buf[i]
                val rms = sqrt(sum / n).toFloat()
                if (rms <= 1e-7f) continue
                val db = (20f * log10(rms) + REFERENCE_OFFSET_DB).coerceIn(MIN_DB, MAX_DB)
                lastDb = db
                onSample(db)
            }
        } catch (t: Throwable) {
            state = "stopped: ${t::class.java.simpleName}: ${t.message?.take(90)}"
            Log.w(TAG, "ambient loop failed", t)
        } finally {
            runCatching { record.stop() }
            record.release()
        }
    }

    fun stop() {
        running = false
        thread?.join(300)
        thread = null
    }

    private companion object {
        const val TAG = "Ambient"
        const val SAMPLE_RATE = 16_000
        /** Places full-scale RMS near a loud environment; see the class note. */
        const val REFERENCE_OFFSET_DB = 94f
        const val MIN_DB = 30f
        const val MAX_DB = 100f
    }
}
