package org.mitwpu.visionassist.core.config

import org.mitwpu.visionassist.core.domain.DepthMap
import org.mitwpu.visionassist.core.domain.WalkableMask
import kotlin.math.abs
import kotlin.math.tan

/**
 * Recovers metric scale from relative inverse depth (FR-F5).
 *
 * MiDaS output is relative: it orders surfaces correctly but carries no unit.
 * [CalibrationProfile.toMetres] models the missing piece as an affine map,
 * `1/Z = scale * inverseDepth + shift`, which needs two unknowns and therefore
 * at least two correspondences between a known distance and a measured
 * inverse depth.
 *
 * The ground supplies them for free. Every walkable pixel below the horizon
 * lies on a plane whose distance follows from the mount geometry alone — the
 * camera's height and pitch — so the walkable mask the segmenter already
 * produces yields thousands of (distance, inverseDepth) pairs from a single
 * frame. No tape measure, no reference object, and nothing for the user to
 * stand next to, which matters because the person calibrating is often the
 * one who cannot see.
 *
 * The method inherits the flat-ground assumption. A slope, a stairway or a
 * kerb inside the sampled region biases the fit, which is why [Result] carries
 * residual error and the caller is expected to refuse a bad fit rather than
 * quietly adopt it. C-5 and NFR-A3 set the bar at 20% relative error over
 * 1-5 m, not precision.
 */
object DepthCalibrator {

    /**
     * @param profile the fitted profile; only meaningful when [usable]
     * @param samples ground correspondences the fit was built from
     * @param medianRelativeError median |predicted - geometric| / geometric
     * @param usable whether the fit meets [MAX_RELATIVE_ERROR] and is physical
     * @param reason why the fit was rejected, null when [usable]
     */
    data class Result(
        val profile: CalibrationProfile,
        val samples: Int,
        val medianRelativeError: Float,
        val usable: Boolean,
        val reason: String? = null,
    )

    /**
     * Fits [depth] against the ground plane implied by the mount geometry.
     *
     * [depth] and [walkable] may differ in resolution — they come from models
     * with different input sizes — so both are addressed in normalised image
     * coordinates rather than pixels.
     *
     * @param sourceAspect width/height of the *captured frame*, not of either
     *   model's input. Both models squash the frame to a fixed square-ish
     *   input, so their own dimensions say nothing about the lens.
     * @param pitchDegrees downward tilt of the optical axis; positive looks
     *   toward the ground. Shifts the horizon off centre.
     */
    fun calibrate(
        depth: DepthMap,
        walkable: WalkableMask,
        cameraHeightMetres: Float,
        horizontalFovDegrees: Float,
        sourceAspect: Float,
        pitchDegrees: Float = 0f,
    ): Result {
        val unusable = { why: String ->
            Result(CalibrationProfile.UNCALIBRATED, 0, Float.NaN, false, why)
        }

        if (cameraHeightMetres <= 0f) return unusable("camera height must be positive")
        if (horizontalFovDegrees <= 0f || horizontalFovDegrees >= 180f) {
            return unusable("horizontal FOV out of range")
        }

        // Vertical FOV follows from the horizontal one and the frame's aspect.
        val halfH = tan(Math.toRadians(horizontalFovDegrees / 2.0)).toFloat()
        val halfV = halfH / sourceAspect
        // Focal length expressed in image heights, so it pairs with normalised v.
        val focalNorm = 0.5f / halfV
        // A downward pitch moves the horizon up the frame.
        val horizonV = 0.5f - focalNorm * tan(Math.toRadians(pitchDegrees.toDouble())).toFloat()

        val inv = ArrayList<Float>(MAX_SAMPLES)
        val recipZ = ArrayList<Float>(MAX_SAMPLES)

        val step = maxOf(1, (walkable.width * walkable.height) / MAX_SAMPLES)
        var i = 0
        while (i < walkable.width * walkable.height) {
            val mx = i % walkable.width
            val my = i / walkable.width
            i += step
            if (!walkable.isWalkable(mx, my)) continue

            val v = (my + 0.5f) / walkable.height
            val dv = v - horizonV
            // At and above the horizon the ground is at infinity, and just
            // below it the distance explodes — a pixel's worth of error there
            // swamps the fit, so the near-horizon band is excluded entirely.
            if (dv < MIN_BELOW_HORIZON) continue

            val z = cameraHeightMetres * focalNorm / dv
            if (z < MIN_RANGE_M || z > MAX_RANGE_M) continue

            val u = (mx + 0.5f) / walkable.width
            val dx = (u * depth.width).toInt().coerceIn(0, depth.width - 1)
            val dy = (v * depth.height).toInt().coerceIn(0, depth.height - 1)
            val d = depth.at(dx, dy)
            if (!d.isFinite()) continue

            inv.add(d)
            recipZ.add(1f / z)
        }

        if (inv.size < MIN_SAMPLES) {
            return unusable("only ${inv.size} ground samples; need $MIN_SAMPLES")
        }

        val (scale, shift) = leastSquares(inv, recipZ)
        if (!scale.isFinite() || !shift.isFinite()) return unusable("fit did not converge")
        // Inverse depth must rise as things get nearer. A non-positive slope
        // means the mask was not ground, or the depth map is inverted.
        if (scale <= 0f) return unusable("non-physical fit: scale $scale <= 0")

        val fitted = CalibrationProfile(
            scale = scale,
            shift = shift,
            cameraHeightMetres = cameraHeightMetres,
            horizontalFovDegrees = horizontalFovDegrees,
        )

        val errors = FloatArray(inv.size) { k ->
            val geometric = 1f / recipZ[k]
            val predicted = fitted.toMetres(inv[k])
            if (!predicted.isFinite()) Float.MAX_VALUE
            else abs(predicted - geometric) / geometric
        }
        errors.sort()
        val median = errors[errors.size / 2]

        return Result(
            profile = fitted,
            samples = inv.size,
            medianRelativeError = median,
            usable = median <= MAX_RELATIVE_ERROR,
            reason = if (median <= MAX_RELATIVE_ERROR) null
            else "median error %.0f%% exceeds %.0f%%".format(median * 100, MAX_RELATIVE_ERROR * 100),
        )
    }

    /** Ordinary least squares for y = a*x + b. */
    private fun leastSquares(x: List<Float>, y: List<Float>): Pair<Float, Float> {
        val n = x.size
        var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
        for (k in 0 until n) {
            sx += x[k]; sy += y[k]
            sxx += x[k].toDouble() * x[k]
            sxy += x[k].toDouble() * y[k]
        }
        val denom = n * sxx - sx * sx
        if (abs(denom) < 1e-12) return Float.NaN to Float.NaN
        val a = (n * sxy - sx * sy) / denom
        val b = (sy - a * sx) / n
        return a.toFloat() to b.toFloat()
    }

    /** Below this fraction of a frame height under the horizon, range explodes. */
    private const val MIN_BELOW_HORIZON = 0.02f
    private const val MIN_RANGE_M = 0.5f
    private const val MAX_RANGE_M = 15.0f
    private const val MIN_SAMPLES = 200
    private const val MAX_SAMPLES = 8000

    /** NFR-A3 allows 20%; a fit worse than this is not worth adopting. */
    const val MAX_RELATIVE_ERROR = 0.20f
}
