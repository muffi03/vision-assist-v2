package org.mitwpu.visionassist.sim

import org.mitwpu.visionassist.core.domain.BoundingBox
import org.mitwpu.visionassist.core.domain.Detection
import org.mitwpu.visionassist.core.domain.DepthMap
import org.mitwpu.visionassist.core.domain.ObstacleClass
import org.mitwpu.visionassist.core.domain.WalkableMask
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.tan
import kotlin.random.Random

/**
 * A scripted synthetic world, rendered to the same tensors the real perception
 * models produce.
 *
 * This exists so the fusion and audio logic can be exercised end to end with no
 * models, no camera and no phone. It is a test fixture, not a substitute for
 * on-device evaluation: it validates that the pipeline reasons correctly about
 * geometry it is given, and says nothing about whether YOLOv8 would have found
 * the obstacle in the first place.
 */

/** One object in the world, moving along a straight line toward the walker. */
data class SimObstacle(
    val cls: ObstacleClass,
    val startDistanceM: Float,
    /** Positive closes with the walker; zero is static. */
    val closingSpeedMps: Float,
    val azimuthDeg: Float,
    val widthM: Float,
    /** Height of the object's base above the ground. Non-zero means overhead. */
    val baseHeightM: Float = 0f,
    val heightM: Float = 1.7f,
    val appearsAtS: Float = 0f,
    val confidence: Float = 0.85f,
) {
    fun distanceAt(tSeconds: Float): Float =
        startDistanceM - closingSpeedMps * (tSeconds - appearsAtS)

    fun isVisibleAt(tSeconds: Float): Boolean =
        tSeconds >= appearsAtS && distanceAt(tSeconds) > MIN_VISIBLE_M

    private companion object {
        const val MIN_VISIBLE_M = 0.4f
    }
}

/**
 * Projects the world into image space and renders detector, depth and
 * segmentation outputs consistent with each other.
 */
class Scene(
    val obstacles: List<SimObstacle>,
    val cameraHeightM: Float = 1.55f,
    val horizontalFovDeg: Float = 70f,
    val verticalFovDeg: Float = 52f,
    private val depthWidth: Int = 160,
    private val depthHeight: Int = 120,
    private val seed: Int = 42,
) {
    private val vFovRad = Math.toRadians(verticalFovDeg.toDouble()).toFloat()

    /** Image row for a point at [heightM] above ground, [distM] away. */
    private fun yFor(heightM: Float, distM: Float): Float {
        val angle = atan(((heightM - cameraHeightM) / distM).toDouble()).toFloat()
        return 0.5f - angle / vFovRad
    }

    /** Image column for a bearing. Inverse of FusionEngine's azimuth mapping. */
    private fun xFor(azimuthDeg: Float): Float = 0.5f + azimuthDeg / horizontalFovDeg

    private fun boxFor(o: SimObstacle, t: Float): BoundingBox {
        val d = o.distanceAt(t)
        val halfAngleDeg =
            Math.toDegrees(atan(((o.widthM / 2f) / d).toDouble())).toFloat()
        val cx = xFor(o.azimuthDeg)
        return BoundingBox(
            left = (cx - halfAngleDeg / horizontalFovDeg).coerceIn(0f, 1f),
            top = yFor(o.baseHeightM + o.heightM, d).coerceIn(0f, 1f),
            right = (cx + halfAngleDeg / horizontalFovDeg).coerceIn(0f, 1f),
            bottom = yFor(o.baseHeightM, d).coerceIn(0f, 1f),
        )
    }

    fun detectionsAt(t: Float): List<Detection> =
        obstacles.filter { it.isVisibleAt(t) }
            .map { Detection(cls = it.cls, box = boxFor(it, t), confidence = it.confidence) }

    /**
     * Renders inverse depth. The ground plane gets a proper distance gradient
     * with row, and obstacles are painted far-to-near so nearer ones occlude.
     */
    fun depthAt(t: Float): DepthMap {
        val rng = Random(seed + (t * 1000).toInt())
        val inv = FloatArray(depthWidth * depthHeight)

        for (py in 0 until depthHeight) {
            val ny = (py + 0.5f) / depthHeight
            // Angle below the horizon for this row; ground distance follows.
            val angleBelow = (ny - 0.5f) * vFovRad
            val groundDist = if (angleBelow > 1e-3f) {
                (cameraHeightM / tan(angleBelow.toDouble())).toFloat()
            } else {
                BACKGROUND_DIST_M
            }
            val d = groundDist.coerceIn(0.5f, BACKGROUND_DIST_M)
            for (px in 0 until depthWidth) {
                inv[py * depthWidth + px] = 1f / d
            }
        }

        obstacles.filter { it.isVisibleAt(t) }
            .sortedByDescending { it.distanceAt(t) }
            .forEach { o ->
                val d = o.distanceAt(t)
                val box = boxFor(o, t)
                val x0 = (box.left * depthWidth).toInt().coerceIn(0, depthWidth - 1)
                val x1 = (box.right * depthWidth).toInt().coerceIn(0, depthWidth - 1)
                val y0 = (box.top * depthHeight).toInt().coerceIn(0, depthHeight - 1)
                val y1 = (box.bottom * depthHeight).toInt().coerceIn(0, depthHeight - 1)
                for (py in y0..y1) {
                    for (px in x0..x1) {
                        // Small multiplicative noise, so the quartile spread the
                        // confidence test relies on is non-degenerate.
                        val noise = 1f + (rng.nextFloat() - 0.5f) * 2f * DEPTH_NOISE
                        inv[py * depthWidth + px] = (1f / d) * noise
                    }
                }
            }

        return DepthMap(depthWidth, depthHeight, inv)
    }

    /** Ground is walkable below the horizon wherever no obstacle stands. */
    fun walkableAt(t: Float): WalkableMask {
        val mask = BooleanArray(depthWidth * depthHeight)
        val horizonRow = (0.5f * depthHeight).toInt()
        for (py in horizonRow until depthHeight) {
            for (px in 0 until depthWidth) {
                mask[py * depthWidth + px] = true
            }
        }
        obstacles.filter { it.isVisibleAt(t) }.forEach { o ->
            val box = boxFor(o, t)
            val x0 = (box.left * depthWidth).toInt().coerceIn(0, depthWidth - 1)
            val x1 = (box.right * depthWidth).toInt().coerceIn(0, depthWidth - 1)
            val y0 = (box.top * depthHeight).toInt().coerceIn(0, depthHeight - 1)
            val y1 = (box.bottom * depthHeight).toInt().coerceIn(0, depthHeight - 1)
            for (py in y0..y1) {
                for (px in x0..x1) {
                    mask[py * depthWidth + px] = false
                }
            }
        }
        return WalkableMask(depthWidth, depthHeight, mask)
    }

    /** Ground-truth distance, for checking what fusion recovered (NFR-A3). */
    fun trueDistances(t: Float): Map<ObstacleClass, Float> =
        obstacles.filter { it.isVisibleAt(t) }.associate { it.cls to it.distanceAt(t) }

    private companion object {
        const val BACKGROUND_DIST_M = 25f
        const val DEPTH_NOISE = 0.02f
    }
}

/** Scenarios drawn from the key-scenario table in the PRD. */
object Scenarios {

    /** "Walking a clear corridor" — expected behaviour is silence. */
    val clearCorridor = Scene(emptyList())

    /** "Person approaching from the left", closing steadily. */
    val approachingPedestrian = Scene(
        listOf(
            SimObstacle(
                cls = ObstacleClass.PERSON,
                startDistanceM = 7.0f,
                closingSpeedMps = 1.4f,
                azimuthDeg = -12f,
                widthM = 0.5f,
            )
        )
    )

    /** "Head-height obstruction such as a low sign." */
    val overheadSign = Scene(
        listOf(
            SimObstacle(
                cls = ObstacleClass.POLE,
                startDistanceM = 5.0f,
                closingSpeedMps = 1.2f,
                azimuthDeg = 4f,
                widthM = 0.6f,
                baseHeightM = 1.85f,
                heightM = 0.4f,
            )
        )
    )

    /** "Crowded market" — cue count must stay capped at the configured N. */
    val crowdedMarket = Scene(
        listOf(
            SimObstacle(ObstacleClass.PERSON, 6.0f, 1.2f, -20f, 0.5f),
            SimObstacle(ObstacleClass.PERSON, 5.0f, 0.9f, -6f, 0.5f),
            SimObstacle(ObstacleClass.PERSON, 4.5f, 1.5f, 8f, 0.5f),
            SimObstacle(ObstacleClass.BICYCLE, 7.0f, 2.0f, 16f, 0.7f),
            SimObstacle(ObstacleClass.POLE, 3.0f, 0f, 22f, 0.2f, heightM = 2.5f),
        )
    )

    /** Mixed walk: static pole, a closing pedestrian, then stairs appear. */
    val mixedWalk = Scene(
        listOf(
            SimObstacle(ObstacleClass.POLE, 4.5f, 0f, 14f, 0.15f, heightM = 2.4f),
            SimObstacle(ObstacleClass.PERSON, 7.5f, 1.5f, -8f, 0.5f),
            SimObstacle(
                cls = ObstacleClass.STAIRS,
                startDistanceM = 5.0f,
                closingSpeedMps = 1.3f,
                azimuthDeg = 0f,
                widthM = 2.0f,
                heightM = 0.2f,
                appearsAtS = 2.0f,
            ),
        )
    )

    val all: Map<String, Scene> = mapOf(
        "clear" to clearCorridor,
        "pedestrian" to approachingPedestrian,
        "overhead" to overheadSign,
        "market" to crowdedMarket,
        "mixed" to mixedWalk,
    )
}
