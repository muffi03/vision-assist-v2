package org.mitwpu.visionassist.android.capture

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.util.Log
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.sqrt

/**
 * Reports how far the camera is tilted toward the ground (FR-C8).
 *
 * Ground geometry is measured from the horizon: [org.mitwpu.visionassist.core.fusion.GroundAnalyser]
 * turns an image row into a distance as 1/dv below the horizon, so the
 * horizon's position in the frame sets every ground distance the device
 * reports. The profile carries a fixed mount pitch, which is the right answer
 * for something bolted to a harness and the wrong one for a hand: a couple of
 * degrees of tilt away from the calibrated pose biases every row the same way,
 * and the step detector reads a flat corridor as a step down.
 *
 * ## Why the rotation vector rather than the accelerometer
 *
 * Raw acceleration is gravity plus whatever the walker is doing, and walking
 * is a 1-2 Hz vertical bounce of a good fraction of g. TYPE_ROTATION_VECTOR
 * is the platform's fused estimate — gyroscope for the fast changes,
 * accelerometer and magnetometer to stop it drifting — so it stays usable
 * while the user moves, which is the only time any of this matters. The
 * accelerometer is the fallback, low-passed, for a device without the fused
 * sensor.
 *
 * ## Convention
 *
 * Positive is the optical axis looking toward the ground, matching
 * [org.mitwpu.visionassist.core.config.CalibrationProfile.mountPitchDegrees].
 * The angle is taken from the rear camera's optical axis directly rather than
 * from `getOrientation`, whose pitch describes the screen and is 90 degrees
 * away from the camera in a convention that is easy to get backwards.
 */
class PitchMonitor(
    private val context: Context,
    private val onPitch: (Float) -> Unit,
) {

    /**
     * Resolved on first use, not at construction.
     *
     * An Activity cannot answer getSystemService until onCreate has run, so
     * resolving this eagerly crashed the launch when the monitor was held as
     * an Activity field. Deferring it keeps the monitor safe to construct
     * wherever it is convenient to declare.
     */
    private val sensors: SensorManager? by lazy {
        context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    }

    /** Smoothed pitch, degrees, positive toward the ground. */
    @Volatile
    var pitchDegrees: Float = Float.NaN
        private set

    /** Which sensor is supplying it, for the readout. */
    @Volatile
    var source: String = "not started"
        private set

    private val matrix = FloatArray(9)

    private val listener = object : SensorEventListener {
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

        override fun onSensorChanged(e: SensorEvent) {
            val raw = when (e.sensor.type) {
                Sensor.TYPE_ROTATION_VECTOR -> fromRotationVector(e.values)
                Sensor.TYPE_ACCELEROMETER -> fromGravity(e.values)
                else -> return
            } ?: return

            // Light low-pass. The fused sensor is already smooth; this mostly
            // takes the walking bounce out of the accelerometer fallback, and
            // costs about a frame of lag at the rate these arrive.
            val prev = pitchDegrees
            val next = if (prev.isNaN()) raw else prev + SMOOTHING * (raw - prev)
            pitchDegrees = next
            onPitch(next)
        }
    }

    /**
     * Pitch of the rear camera's optical axis.
     *
     * The rotation matrix maps device coordinates to world coordinates, where
     * +Z is up. The rear camera looks along device -Z, so its world direction
     * is the negated third column, and that vector's up-component is the sine
     * of its elevation. Negated once more because this returns downward tilt.
     */
    private fun fromRotationVector(values: FloatArray): Float? {
        if (!runCatching {
                SensorManager.getRotationMatrixFromVector(matrix, values)
            }.isSuccess
        ) return null
        val up = -matrix[8]
        return -Math.toDegrees(asin(up.coerceIn(-1f, 1f)).toDouble()).toFloat()
    }

    /**
     * Fallback from gravity alone.
     *
     * At rest the accelerometer reads the upward reaction to gravity, so the
     * device's own +Z axis (out of the screen) has an up-component of
     * `az/|a|`. The camera looks the other way along that axis, so its
     * downward tilt is the elevation of +Z.
     */
    private fun fromGravity(a: FloatArray): Float? {
        val norm = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
        if (norm < 1e-3f) return null
        // Reject samples taken during a real acceleration; gravity alone has
        // a magnitude of g, and a stride impact does not.
        if (abs(norm - SensorManager.GRAVITY_EARTH) > GRAVITY_TOLERANCE) return null
        return Math.toDegrees(asin((a[2] / norm).coerceIn(-1f, 1f)).toDouble()).toFloat()
    }

    fun start() {
        val sm = sensors
        if (sm == null) {
            source = "no sensor service"
            return
        }
        val fused = sm.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        val accel = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        val use = fused ?: accel
        if (use == null) {
            source = "no rotation or accelerometer sensor"
            Log.w(TAG, "$source; ground geometry will assume the mount pitch")
            return
        }
        // SENSOR_DELAY_GAME is ~50 Hz: well above the frame rate, cheap, and
        // it means the pitch used by a frame was sampled during that frame.
        sm.registerListener(listener, use, SensorManager.SENSOR_DELAY_GAME)
        source = if (use === fused) "rotation vector" else "accelerometer (no fused sensor)"
        Log.i(TAG, "pitch from $source")
    }

    fun stop() {
        sensors?.unregisterListener(listener)
        source = "stopped"
    }

    private companion object {
        const val TAG = "PitchMonitor"
        const val SMOOTHING = 0.2f

        /** How far from g a sample may be and still be treated as gravity. */
        const val GRAVITY_TOLERANCE = 1.5f
    }
}
