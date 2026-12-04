package org.mitwpu.visionassist.android.capture

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.hardware.camera2.CameraCharacteristics
import android.os.SystemClock
import android.util.Log
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import org.mitwpu.visionassist.android.perception.BitmapFrame
import org.mitwpu.visionassist.core.config.CaptureConfig
import org.mitwpu.visionassist.core.domain.CaptureTime
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.atan
import kotlin.math.max

/**
 * Module A: turns the rear camera into a stream of [BitmapFrame] (FR-A1, FR-A5).
 *
 * Backpressure is the whole design problem here. One fp32 detector pass is
 * hundreds of milliseconds, so frames arrive far faster than the pipeline can
 * consume them. STRATEGY_KEEP_ONLY_LATEST plus a single-thread executor means
 * a frame that cannot be served is dropped rather than queued: a stale cue is
 * worse than no cue, because it describes a world the user has already walked
 * into.
 */
class CameraFrameSource(
    private val context: Context,
    private val capture: CaptureConfig,
    /** Invoked on the analysis thread, one frame at a time. */
    private val onFrame: (BitmapFrame) -> Unit,
) {

    private val executor = Executors.newSingleThreadExecutor { r -> Thread(r, "capture") }
    private var provider: ProcessCameraProvider? = null

    val delivered = AtomicLong()

    /**
     * Frames that reached the analyzer and then failed to convert.
     *
     * This is NOT the number of frames the camera discarded: under
     * KEEP_ONLY_LATEST, CameraX drops frames before the analyzer ever sees
     * them and does not report how many. Calling this "dropped" invited
     * reading "0" as "the pipeline kept up", which at 0.6 fps it plainly
     * does not.
     */
    val conversionFailures = AtomicLong()

    /** How camera timestamps were reconciled with [System.nanoTime]; shown in the UI. */
    var timebase: String = "unresolved"
        private set

    /**
     * Horizontal field of view of the bound camera, in degrees, or null until
     * it has been read.
     *
     * Calibration turns image rows into distances using the focal length this
     * implies (FR-F5). A guessed FOV therefore scales every distance the
     * device reports: assume 70 degrees on a 60-degree lens and everything
     * reads nearer than it is. The lens knows its own geometry, so ask it
     * rather than carrying a constant that is right for one device.
     */
    var horizontalFovDegrees: Float? = null
        private set

    /** Where [horizontalFovDegrees] came from, for the readout. */
    var fovSource: String = "unread"
        private set

    /**
     * Offset to add to a camera timestamp to put it on the [System.nanoTime]
     * clock.
     *
     * This is not pedantry. [org.mitwpu.visionassist.core.telemetry.LatencyRecorder]
     * subtracts the frame's capture time from a `System.nanoTime` reading to get
     * glass-to-audio (NFR-P1), the headline figure for the whole project. On a
     * device whose SENSOR_INFO_TIMESTAMP_SOURCE is REALTIME, camera timestamps
     * come from [SystemClock.elapsedRealtimeNanos], which runs during deep
     * sleep while `nanoTime` does not — so mixing the two silently reports a
     * latency inflated by however long the device has been asleep. Measuring
     * the offset once is cheaper than disbelieving every number later.
     */
    private var timestampOffsetNanos = 0L

    @SuppressLint("UnsafeOptInUsageError")
    @OptIn(ExperimentalCamera2Interop::class)
    fun start(owner: LifecycleOwner, onReady: () -> Unit = {}) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            val p = future.get().also { provider = it }

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            analysis.setAnalyzer(executor) { image -> handle(image) }

            p.unbindAll()
            val camera = p.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, analysis)

            // Resolve the timebase from the camera that was actually bound,
            // not from an assumption about the platform.
            timestampOffsetNanos = runCatching {
                val source = Camera2CameraInfo.from(camera.cameraInfo)
                    .getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)
                when (source) {
                    CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME -> {
                        timebase = "REALTIME, offset applied"
                        System.nanoTime() - SystemClock.elapsedRealtimeNanos()
                    }
                    else -> {
                        timebase = "UNKNOWN/uptime, comparable"
                        0L
                    }
                }
            }.getOrElse {
                // Better to say the number is unanchored than to publish a
                // latency that quietly includes however long the device slept.
                timebase = "unreadable — glass-to-audio unanchored"
                0L
            }
            readFov(camera.cameraInfo)
            Log.i(TAG, "camera timestamp source: $timebase; fov $horizontalFovDegrees ($fovSource)")
            onReady()
        }, ContextCompat.getMainExecutor(context))
    }

    /**
     * Derives horizontal FOV from focal length and physical sensor size.
     *
     * This is the full-sensor figure. A stream that is cropped rather than
     * scaled from the active array sees less than this, so the value is an
     * upper bound; it is still far closer than a hard-coded constant. The
     * axis matters: after [upright] rotates the frame, the image's horizontal
     * axis is the sensor's short side on a portrait device, so the sensor
     * dimensions are swapped to match.
     */
    @SuppressLint("UnsafeOptInUsageError")
    @OptIn(ExperimentalCamera2Interop::class)
    private fun readFov(info: androidx.camera.core.CameraInfo) {
        runCatching {
            val c = Camera2CameraInfo.from(info)
            val focal = c.getCameraCharacteristic(
                CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS
            )?.firstOrNull() ?: error("no focal length reported")
            val size = c.getCameraCharacteristic(
                CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE
            ) ?: error("no physical sensor size reported")

            val rotated = info.sensorRotationDegrees % 180 != 0
            val acrossMm = if (rotated) size.height else size.width
            val fov = 2.0 * atan((acrossMm / (2.0 * focal))) * 180.0 / Math.PI

            horizontalFovDegrees = fov.toFloat()
            fovSource = "lens: %.1fmm on %.1fmm sensor".format(focal, acrossMm)
        }.onFailure {
            horizontalFovDegrees = null
            fovSource = "unavailable (${it.message}); falling back to the profile default"
        }
    }

    private fun handle(image: ImageProxy) {
        try {
            val bmp = image.toBitmap().let { upright(it, image.imageInfo.rotationDegrees) }
            val at = CaptureTime(image.imageInfo.timestamp + timestampOffsetNanos)
            delivered.incrementAndGet()
            onFrame(BitmapFrame(bmp, at))
        } catch (t: Throwable) {
            conversionFailures.incrementAndGet()
            Log.w(TAG, "frame dropped: ${t::class.java.simpleName}: ${t.message}")
        } finally {
            // Not closing starves the camera after `imageQueueDepth` frames and
            // the stream stops with no error.
            image.close()
        }
    }

    /**
     * Rotates the frame so gravity points down the image.
     *
     * Everything downstream assumes it: depth treats the lower band as the
     * ground underfoot, and the walkable mask is sanity-checked against the
     * horizon. A sideways frame passes every shape check and produces
     * confidently wrong cues.
     */
    private fun upright(bmp: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return bmp
        val m = Matrix().apply { postRotate(degrees.toFloat()) }
        // Unfiltered. A rotation by a multiple of 90 degrees is a permutation
        // of pixels onto exact pixel centres, so there is nothing for a
        // bilinear filter to interpolate — it costs a resample of every pixel
        // and returns the same image. Camera rotations are always multiples
        // of 90, and the guard below keeps that true.
        val exact = degrees % 90 == 0
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, !exact)
    }

    fun stop() {
        provider?.unbindAll()
        executor.shutdown()
    }

    private companion object { const val TAG = "Capture" }
}
