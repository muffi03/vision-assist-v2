package org.mitwpu.visionassist.core.fusion

import org.mitwpu.visionassist.core.config.FusionConfig
import org.mitwpu.visionassist.core.domain.DepthConfidence
import org.mitwpu.visionassist.core.domain.HazardKind
import org.mitwpu.visionassist.core.domain.Obstacle
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.tan

/**
 * Collision-risk scoring and cue selection (FR-C4, FR-C6, FR-C7).
 *
 * This is where the product principles become arithmetic. Two of them bind
 * directly:
 *
 *  - "Silence is a feature" — an obstacle that is not on a collision course
 *    scores zero and is never spoken about, however large or close it is.
 *  - "Trust is the scarcest resource" (NFR-S3) — a missed low-risk obstacle
 *    is preferred over a false high-urgency alert, so low-confidence depth
 *    caps the achievable priority rather than being scored optimistically.
 */
object RiskModel {

    /**
     * Half-width of the walking corridor at a given distance.
     *
     * The corridor widens with distance because bearing error grows with
     * range and because the user's own path drifts. A fixed-width corridor
     * either misses obstacles at range or floods the user at close range.
     */
    fun corridorHalfWidthAt(distanceMetres: Float, cfg: FusionConfig): Float =
        cfg.corridorHalfWidthMetres * max(1f, distanceMetres)

    /** Lateral offset in metres implied by a bearing at a given distance. */
    fun lateralOffsetMetres(azimuthDegrees: Float, distanceMetres: Float): Float =
        distanceMetres * tan(Math.toRadians(azimuthDegrees.toDouble())).toFloat()

    /**
     * True when the obstacle intrudes on the corridor and is in range.
     * Everything else is suppressed before it can ever raise a cue (FR-C6).
     */
    fun isRelevant(o: Obstacle, cfg: FusionConfig): Boolean {
        // Transient rejection (FR-C5). A track seen for only one or two frames
        // is as likely to be a detector flicker as an obstacle, and NFR-A2
        // allows just two false alerts per minute — so unconfirmed tracks are
        // never allowed to reach the user.
        if (o.ageFrames < cfg.minTrackAgeFrames) return false
        if (!o.distanceMetres.isFinite()) return false
        if (o.distanceMetres > cfg.maxRangeMetres) return false
        if (o.depthConfidence == DepthConfidence.UNUSABLE) return false
        val lateral = abs(lateralOffsetMetres(o.azimuthDegrees, o.distanceMetres))
        return lateral <= corridorHalfWidthAt(o.distanceMetres, cfg)
    }

    /**
     * Scores collision risk in [0,1] from distance, approach rate, and how
     * centrally the obstacle sits in the corridor.
     *
     * Time-to-contact dominates when the obstacle is closing, because a
     * pedestrian walking toward the user at 1.5 m/s from 4 m is more urgent
     * than a static bollard at 2.5 m. When approach rate is non-negative the
     * score falls back to proximity alone.
     */
    fun score(o: Obstacle, cfg: FusionConfig): Float {
        if (!isRelevant(o, cfg)) return 0f

        val proximity = 1f - (o.distanceMetres / cfg.maxRangeMetres).coerceIn(0f, 1f)

        val closing = -o.approachRate
        val ttcUrgency = if (closing > 0.05f) {
            val ttc = o.distanceMetres / closing
            // Four seconds is roughly the window in which a walking user can
            // still alter course comfortably; below that urgency ramps hard.
            (1f - (ttc / 4f)).coerceIn(0f, 1f)
        } else 0f

        // Centrality: something dead ahead is more dangerous than something
        // at the corridor edge at the same range.
        val lateral = abs(lateralOffsetMetres(o.azimuthDegrees, o.distanceMetres))
        val centrality = 1f - (lateral / corridorHalfWidthAt(o.distanceMetres, cfg)).coerceIn(0f, 1f)

        val base = max(proximity, ttcUrgency) * (0.6f + 0.4f * centrality)

        val hazardBoost = when (o.hazard) {
            // A step down is the failure mode the cane is worst at warning
            // about early, and the one with the highest injury cost.
            HazardKind.STEP_DOWN, HazardKind.DESCENDING_STAIRS -> 0.25f
            HazardKind.OVERHEAD -> 0.20f
            HazardKind.STEP_UP -> 0.10f
            // Broken ground is a reason to slow down, not to act at a
            // particular moment, and it persists over a stretch rather than
            // arriving. Boosting it like an edge would crowd out the hazards
            // that do need a response now.
            HazardKind.ROUGH_SURFACE -> 0.05f
            HazardKind.NONE -> 0f
        }

        val scored = min(1f, base + hazardBoost)

        // NFR-S3: low depth confidence must not produce a high-urgency alert.
        // Cap rather than discard, so the obstacle can still raise a routine cue.
        return if (o.depthConfidence == DepthConfidence.LOW) min(scored, 0.6f) else scored
    }

    /**
     * Selects the obstacles that may sound this cycle (FR-C7).
     *
     * Capping is not a performance measure — it is the core attention budget.
     * A crowded market must not produce a wall of clicks, so only the highest
     * scoring [FusionConfig.maxConcurrentCues] survive.
     */
    fun select(obstacles: List<Obstacle>, cfg: FusionConfig): List<Obstacle> =
        obstacles.asSequence()
            .filter { isRelevant(it, cfg) }
            .sortedByDescending { it.risk }
            .take(cfg.maxConcurrentCues)
            .toList()
}
