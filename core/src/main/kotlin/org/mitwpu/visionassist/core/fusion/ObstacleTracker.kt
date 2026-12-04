package org.mitwpu.visionassist.core.fusion

import org.mitwpu.visionassist.core.domain.BoundingBox
import org.mitwpu.visionassist.core.domain.CaptureTime
import org.mitwpu.visionassist.core.domain.DepthConfidence
import org.mitwpu.visionassist.core.domain.HazardKind
import org.mitwpu.visionassist.core.domain.Obstacle
import org.mitwpu.visionassist.core.domain.ObstacleClass

/**
 * Cross-frame association and temporal smoothing (FR-C5).
 *
 * Two jobs, both in service of NFR-A2's two-false-alerts-per-minute budget:
 *
 *  1. Stable identity, so a cue does not restart every frame and so approach
 *     rate can be differentiated at all.
 *  2. Transient rejection — a single-frame detection must never reach the
 *     user. `FusionConfig.minTrackAgeFrames` is the confirmation gate.
 *
 * Approach rate is the input the risk model is most sensitive to and the
 * noisiest quantity available, so smoothing here directly determines whether
 * the false-alert target is reachable.
 */
class ObstacleTracker {

    private data class Track(
        val id: Long,
        val cls: ObstacleClass,
        var smoothedDistance: Float,
        var smoothedAzimuth: Float,
        var approachRate: Float,
        var lastSeen: CaptureTime,
        val firstSeen: CaptureTime,
        var ageFrames: Int,
    )

    private val tracks = mutableMapOf<Long, Track>()
    private var nextId = 1L

    /**
     * Associates one detection with an existing track or opens a new one, and
     * returns the smoothed obstacle.
     *
     * TODO(FR-C5): replace nearest-neighbour matching with IoU-gated Hungarian
     *   assignment, and the exponential smoothing below with a constant-velocity
     *   Kalman filter. The EMA here is adequate to exercise the pipeline but
     *   will lag on fast lateral motion, which is exactly the crossing-pedestrian
     *   case the risk model cares most about.
     */
    fun observe(
        cls: ObstacleClass,
        box: BoundingBox,
        distanceMetres: Float,
        depthConfidence: DepthConfidence,
        azimuthDegrees: Float,
        at: CaptureTime,
    ): Obstacle {
        val match = tracks.values.firstOrNull { t ->
            t.cls == cls && kotlin.math.abs(t.smoothedAzimuth - azimuthDegrees) < 12f
        }

        val track = if (match != null) {
            val dtSeconds = (at.nanos - match.lastSeen.nanos) / 1_000_000_000f
            if (dtSeconds > 0f && distanceMetres.isFinite() && match.smoothedDistance.isFinite()) {
                val instantaneous = (distanceMetres - match.smoothedDistance) / dtSeconds
                match.approachRate = ALPHA * instantaneous + (1 - ALPHA) * match.approachRate
            }
            if (distanceMetres.isFinite()) {
                match.smoothedDistance = ALPHA * distanceMetres + (1 - ALPHA) * match.smoothedDistance
            }
            match.smoothedAzimuth = ALPHA * azimuthDegrees + (1 - ALPHA) * match.smoothedAzimuth
            match.lastSeen = at
            match.ageFrames++
            match
        } else {
            val fresh = Track(
                id = nextId++,
                cls = cls,
                smoothedDistance = distanceMetres,
                smoothedAzimuth = azimuthDegrees,
                approachRate = 0f,
                lastSeen = at,
                firstSeen = at,
                ageFrames = 1,
            )
            tracks[fresh.id] = fresh
            fresh
        }

        return Obstacle(
            trackId = track.id,
            cls = track.cls,
            distanceMetres = track.smoothedDistance,
            depthConfidence = depthConfidence,
            azimuthDegrees = track.smoothedAzimuth,
            approachRate = track.approachRate,
            hazard = HazardKind.NONE,
            risk = 0f, // assigned by RiskModel downstream
            firstSeen = track.firstSeen,
            ageFrames = track.ageFrames,
        )
    }

    /** Drops tracks not seen recently, so stale obstacles cannot linger. */
    fun evict(now: CaptureTime, maxAgeMillis: Long = 500) {
        val cutoff = now.nanos - maxAgeMillis * 1_000_000
        tracks.values.removeIf { it.lastSeen.nanos < cutoff }
    }

    private companion object {
        /** EMA weight on the newest observation. Higher is more responsive, noisier. */
        const val ALPHA = 0.4f
    }
}
