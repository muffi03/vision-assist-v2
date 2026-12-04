package org.mitwpu.visionassist.android

import android.content.Context
import org.mitwpu.visionassist.core.config.CalibrationProfile

/**
 * Persists the fitted depth calibration across runs (FR-F5).
 *
 * Calibration is a property of how the camera is mounted, not of a session,
 * so it must outlive the process. Re-running it on every launch would also
 * mean the first seconds after every start are spent refusing to cue.
 *
 * The stored geometry is kept alongside the fit: a profile fitted at one
 * camera height says nothing about another, so a changed mount must invalidate
 * the old numbers rather than silently reuse them.
 */
class CalibrationStore(context: Context) {

    private val prefs = context.getSharedPreferences("calibration", Context.MODE_PRIVATE)

    fun load(cameraHeightMetres: Float, horizontalFovDegrees: Float): CalibrationProfile? {
        if (!prefs.contains(SCALE)) return null
        val storedHeight = prefs.getFloat(HEIGHT, -1f)
        val storedFov = prefs.getFloat(FOV, -1f)
        // Mount geometry changed since the fit; the old scale no longer applies.
        if (storedHeight != cameraHeightMetres || storedFov != horizontalFovDegrees) return null
        return CalibrationProfile(
            scale = prefs.getFloat(SCALE, 1f),
            shift = prefs.getFloat(SHIFT, 0f),
            cameraHeightMetres = storedHeight,
            horizontalFovDegrees = storedFov,
        )
    }

    fun save(p: CalibrationProfile, medianRelativeError: Float) {
        prefs.edit()
            .putFloat(SCALE, p.scale)
            .putFloat(SHIFT, p.shift)
            .putFloat(HEIGHT, p.cameraHeightMetres)
            .putFloat(FOV, p.horizontalFovDegrees)
            .putFloat(ERROR, medianRelativeError)
            .apply()
    }

    fun storedError(): Float = prefs.getFloat(ERROR, Float.NaN)

    fun clear() = prefs.edit().clear().apply()

    private companion object {
        const val SCALE = "scale"
        const val SHIFT = "shift"
        const val HEIGHT = "height_m"
        const val FOV = "fov_deg"
        const val ERROR = "median_rel_error"
    }
}
