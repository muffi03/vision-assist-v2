package org.mitwpu.visionassist.core.fusion

import org.mitwpu.visionassist.core.config.CalibrationProfile
import org.mitwpu.visionassist.core.domain.DepthMap
import org.mitwpu.visionassist.core.domain.HazardKind
import org.mitwpu.visionassist.core.domain.WalkableMask
import kotlin.math.abs
import kotlin.math.tan

/**
 * Finds steps, kerbs and broken ground by comparing the surface ahead against
 * the flat plane the calibration implies (FR-C8).
 *
 * No detector can supply this. COCO has no stairs, no kerb and no pothole,
 * and a classifier trained for them would still only answer "stairs are
 * somewhere in this image" — not how far away the edge is, which is the only
 * part that changes what the user does.
 *
 * The geometry answers it directly. [CalibrationProfile] already states what
 * depth a ground pixel at a given image row must have if the ground is flat.
 * Measured depth that disagrees means the surface is not where the floor
 * should be:
 *
 *  - further than expected — the ground has dropped away: a step down, a kerb
 *    edge, or the top of a descending stairway
 *  - nearer than expected — something rises out of the floor: a step up or a
 *    raised obstruction
 *  - neither, but inconsistent from sample to sample — the surface is intact
 *    but uneven: broken paving, rubble, a rutted verge
 *
 * All three fall out of one residual, so one pass yields the hazard and the
 * surface quality together.
 *
 * This inherits the calibration's flat-ground assumption, which is exactly
 * what it is testing, so the result is only as good as the fit behind it. A
 * profile fitted on a slope will read the slope as a permanent step.
 */
class GroundAnalyser(
    private val calibration: CalibrationProfile,
    private val corridorHalfWidthFraction: Float = 0.22f,
) {

    /**
     * @param hazard what the surface ahead is doing, NONE when it behaves
     * @param distanceMetres range to the hazard edge, NaN when there is none
     * @param azimuthDegrees bearing of the hazard, 0 straight ahead
     * @param roughness robust spread of the residual; 0 is a flat plane, and
     *   values above [ROUGH_SURFACE] mean the ground is intact but broken
     * @param walkableFraction how much of the corridor ahead is walkable at
     *   all; low means the path is blocked rather than merely rough
     * @param samples ground pixels the verdict rests on
     */
    data class Report(
        val hazard: HazardKind,
        val distanceMetres: Float,
        val azimuthDegrees: Float,
        val roughness: Float,
        val walkableFraction: Float,
        val samples: Int,
        /**
         * Why a candidate step was not reported, null when none was found or
         * when one was reported. A silent rejection is indistinguishable from
         * flat ground, and these two differ in what the user should do about
         * the device.
         */
        val rejected: String? = null,
    ) {
        val isRough: Boolean get() = roughness >= ROUGH_SURFACE
        val isBlocked: Boolean get() = walkableFraction < BLOCKED_FRACTION
    }

    fun analyse(
        depth: DepthMap,
        walkable: WalkableMask,
        sourceAspect: Float,
        pitchDegrees: Float = 0f,
    ): Report {
        val halfH = tan(Math.toRadians(calibration.horizontalFovDegrees / 2.0)).toFloat()
        val focalNorm = 0.5f / (halfH / sourceAspect)
        val horizonV = 0.5f - focalNorm * tan(Math.toRadians(pitchDegrees.toDouble())).toFloat()

        // Residual per image row, averaged across the corridor, so a step —
        // which spans the width of the path — survives while a single noisy
        // pixel does not.
        val rowResidual = HashMap<Int, MutableList<Float>>()
        var corridorPixels = 0
        var walkablePixels = 0
        val allResiduals = ArrayList<Float>()

        val xFrom = ((0.5f - corridorHalfWidthFraction) * walkable.width).toInt().coerceAtLeast(0)
        val xTo = ((0.5f + corridorHalfWidthFraction) * walkable.width).toInt().coerceAtMost(walkable.width - 1)

        for (my in 0 until walkable.height) {
            val v = (my + 0.5f) / walkable.height
            val dv = v - horizonV
            if (dv < MIN_BELOW_HORIZON) continue
            val expected = calibration.cameraHeightMetres * focalNorm / dv
            if (expected < MIN_RANGE_M || expected > MAX_RANGE_M) continue

            for (mx in xFrom..xTo) {
                corridorPixels++
                if (!walkable.isWalkable(mx, my)) continue
                walkablePixels++

                val dx = (((mx + 0.5f) / walkable.width) * depth.width).toInt().coerceIn(0, depth.width - 1)
                val dy = (v * depth.height).toInt().coerceIn(0, depth.height - 1)
                val measured = calibration.toMetres(depth.at(dx, dy))
                if (!measured.isFinite()) continue

                val residual = (measured - expected) / expected
                rowResidual.getOrPut(my) { ArrayList() }.add(residual)
                allResiduals.add(residual)
            }
        }

        val walkableFraction = if (corridorPixels == 0) 0f else walkablePixels.toFloat() / corridorPixels
        if (allResiduals.size < MIN_SAMPLES) {
            return Report(HazardKind.NONE, Float.NaN, 0f, 0f, walkableFraction, allResiduals.size)
        }

        // Robust spread rather than variance: a single step would otherwise
        // read as roughness across the whole frame.
        allResiduals.sort()
        val q1 = allResiduals[allResiduals.size / 4]
        val q3 = allResiduals[(allResiduals.size * 3) / 4]
        val roughness = (q3 - q1).coerceAtLeast(0f)
        val overallMedian = allResiduals[allResiduals.size / 2]

        // The plane itself is the measurement here, so a plane that disagrees
        // with the surface *everywhere* is a broken plane, not a broken floor.
        //
        // This is the failure mode of a handheld or head-worn camera. The
        // expected depth of a ground row goes as 1/dv, so a couple of degrees
        // of pitch away from the pitch the profile was fitted at moves the
        // horizon enough to bias every row's residual the same way. The
        // run-length test below would then find an arbitrarily long run of
        // one sign and report a confident step down a corridor that is flat.
        // Rejecting it names the real problem: recalibrate, or hold the
        // camera where it was calibrated.
        if (abs(overallMedian) > PLANE_BIAS) {
            return Report(
                HazardKind.NONE, Float.NaN, 0f, roughness, walkableFraction,
                allResiduals.size,
                rejected = "ground plane is biased %+.0f%% over the whole frame; ".format(
                    overallMedian * 100f
                ) + "camera pitch has moved off the calibrated %.0f deg".format(pitchDegrees),
            )
        }

        // Walk outward from the nearest row. The first sustained departure
        // from the plane is the edge the user will reach first, and reporting
        // a nearer hazard late is the failure that matters.
        val rows = rowResidual.keys.sortedDescending()
        var hazard = HazardKind.NONE
        var hazardRow = -1
        var run = 0
        var runSign = 0

        // Rows nearer than the candidate whose depth matched the plane. A
        // step is a *departure* from a surface, so there has to be a surface
        // to depart from: the ground between the user's feet and the edge
        // must read flat. Without that there is no edge, only a plane that
        // does not describe the floor.
        var flatRowsAhead = 0
        var nearestCandidate = -1

        for (my in rows) {
            val samples = rowResidual[my] ?: continue
            if (samples.size < MIN_ROW_SAMPLES) continue
            samples.sort()
            val median = samples[samples.size / 2]
            val sign = when {
                median > STEP_RESIDUAL -> 1
                median < -STEP_RESIDUAL -> -1
                else -> 0
            }
            if (sign == 0 && abs(median) <= FLAT_RESIDUAL) flatRowsAhead++
            if (sign != 0 && sign == runSign) {
                run++
            } else {
                run = if (sign != 0) 1 else 0
                runSign = sign
                if (sign != 0) nearestCandidate = my
            }
            if (run >= STEP_ROWS) {
                if (flatRowsAhead < MIN_FLAT_ROWS_AHEAD) {
                    return Report(
                        HazardKind.NONE, Float.NaN, 0f, roughness, walkableFraction,
                        allResiduals.size,
                        rejected = "a %s was indicated but only %d flat row(s) lie in front of it; ".format(
                            if (runSign > 0) "step down" else "step up", flatRowsAhead
                        ) + "need $MIN_FLAT_ROWS_AHEAD to establish the floor it departs from",
                    )
                }
                hazardRow = my + (run - 1)  // the near edge of the run
                hazard = if (runSign > 0) HazardKind.STEP_DOWN else HazardKind.STEP_UP
                break
            }
        }

        if (hazard == HazardKind.NONE) {
            return Report(HazardKind.NONE, Float.NaN, 0f, roughness, walkableFraction, allResiduals.size)
        }

        val v = (hazardRow + 0.5f) / walkable.height
        val dv = (v - horizonV).coerceAtLeast(MIN_BELOW_HORIZON)
        val distance = calibration.cameraHeightMetres * focalNorm / dv

        // A drop that keeps dropping over a long run is a stairway rather than
        // a single kerb, and warrants the distinct cue FR-C8 asks for.
        if (hazard == HazardKind.STEP_DOWN && run >= STAIRS_ROWS) {
            hazard = HazardKind.DESCENDING_STAIRS
        }

        return Report(hazard, distance, 0f, roughness, walkableFraction, allResiduals.size)
    }

    private companion object {
        const val MIN_BELOW_HORIZON = 0.02f
        const val MIN_RANGE_M = 0.5f
        const val MAX_RANGE_M = 8.0f
        const val MIN_SAMPLES = 150
        const val MIN_ROW_SAMPLES = 4

        /** Fractional depth error that counts as the floor not being there. */
        const val STEP_RESIDUAL = 0.18f
        /** Consecutive rows that must agree before a step is believed. */
        const val STEP_ROWS = 3
        /** A drop sustained this long is a flight of steps, not an edge. */
        const val STAIRS_ROWS = 8

        /**
         * Residual a row must stay inside to count as flat ground.
         *
         * Tighter than [STEP_RESIDUAL] deliberately: the band between the two
         * is "neither clearly flat nor clearly a step", and letting it count
         * as flat would hand a step the floor it needs on the strength of
         * ambiguous rows.
         */
        const val FLAT_RESIDUAL = 0.09f

        /** Flat rows that must lie between the user and a believed step. */
        const val MIN_FLAT_ROWS_AHEAD = 3

        /**
         * Whole-frame residual median beyond which the plane, not the floor,
         * is what disagrees. Half the step threshold: a real step shifts only
         * the rows past its edge, so it cannot move the median this far
         * without also failing the flat-ground test above.
         */
        const val PLANE_BIAS = 0.09f

        /**
         * Residual spread above which intact ground counts as broken.
         *
         * This catches gross defects — a missing slab, a pothole, rubble —
         * and not a centimetre of lipped paving. Relative monocular depth is
         * itself noisy at several percent, so a threshold tight enough for
         * minor unevenness would fire on flat ground. The honest claim is
         * that it finds surfaces nobody would call intact. The value wants
         * field tuning against real pavement before it is trusted.
         */
        const val ROUGH_SURFACE = 0.20f
        /** Corridor walkability below which the path is blocked, not rough. */
        const val BLOCKED_FRACTION = 0.35f
    }
}
