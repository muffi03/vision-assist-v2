package org.mitwpu.visionassist.core.fusion

import org.mitwpu.visionassist.core.config.CalibrationProfile
import org.mitwpu.visionassist.core.config.FusionConfig
import org.mitwpu.visionassist.core.domain.BoundingBox
import org.mitwpu.visionassist.core.domain.CaptureTime
import org.mitwpu.visionassist.core.domain.DepthConfidence
import org.mitwpu.visionassist.core.domain.DepthMap
import org.mitwpu.visionassist.core.domain.Detection
import org.mitwpu.visionassist.core.domain.HazardKind
import org.mitwpu.visionassist.core.domain.Obstacle
import org.mitwpu.visionassist.core.domain.ObstacleClass
import org.mitwpu.visionassist.core.domain.WalkableMask

/**
 * Module C — fuses detection, depth and segmentation into a ranked obstacle
 * map (PF-5, FR-C1 to FR-C9).
 *
 * Runs at detector rate. Depth and segmentation arrive less often under the
 * multi-rate schedule (FR-B4), so this class must tolerate consuming the most
 * recent available map rather than a strictly frame-aligned one, subject to
 * the staleness threshold in FR-B7.
 */
class FusionEngine(
    private val cfg: FusionConfig,
    private val calibration: CalibrationProfile,
    private val sourceAspect: Float = 0.75f,
    mountPitchDegrees: Float = 0f,
    private val tracker: ObstacleTracker = ObstacleTracker(),
) {

    /**
     * Current downward tilt of the optical axis in degrees, positive
     * looking toward the ground, matching [CalibrationProfile.mountPitchDegrees].
     *
     * The ground analyser turns an image row into a distance, and that
     * mapping goes as 1/dv from the horizon — so the horizon's position, and
     * therefore the pitch, sets every ground distance the device reports. A
     * fixed mount pitch is right for a mount and wrong for a hand: a couple
     * of degrees of tilt biases every row's residual the same way and the
     * step test reads a flat corridor as a step down. Whoever holds the
     * camera should keep this current; it starts at the profile's mount
     * value, which is the correct answer when nothing is reporting.
     */
    @Volatile
    var pitchDegrees: Float = mountPitchDegrees

    /**
     * @param depth most recent depth map, or null if none is fresh enough
     * @param walkable most recent walkable mask, or null if none is fresh enough
     */
    /**
     * Tracked obstacles as they stood before the relevance filter.
     *
     * An empty result from [fuse] says only that nothing survived; it cannot
     * say whether the cause was transient rejection, an unusable depth
     * reading, or a distance outside the corridor. Those have different fixes,
     * and FR-E5 wants the miss attributed to a stage rather than guessed at.
     */
    @Volatile
    var lastScored: List<Obstacle> = emptyList()
        private set

    fun fuse(
        detections: List<Detection>,
        depth: DepthMap?,
        walkable: WalkableMask?,
        at: CaptureTime,
    ): List<Obstacle> {
        val fused = detections.map { d ->
            val measured = estimateDistance(d.box, depth)
            val tracked = tracker.observe(
                cls = d.cls,
                box = d.box,
                distanceMetres = measured.metres,
                depthConfidence = measured.confidence,
                azimuthDegrees = azimuthOf(d.box),
                at = at,
            )
            tracked.copy(hazard = classifyHazard(d, walkable))
        }

        tracker.evict(at)

        // The ground itself is an obstacle source no detector covers. A kerb
        // edge has a distance and a correct response, so it belongs in the
        // same ranking as everything else rather than in a side channel.
        val ground = groundHazard(depth, walkable, at)
        val all = if (ground != null) fused + ground else fused

        val scored = all.map { it.copy(risk = RiskModel.score(it, cfg)) }
        lastScored = scored
        return RiskModel.select(scored, cfg)
    }

    private val groundAnalyser = GroundAnalyser(calibration)

    /** Latest ground reading, for display and diagnosis. */
    @Volatile
    var lastGround: GroundAnalyser.Report? = null
        private set

    /**
     * Turns the ground reading into an obstacle, when there is one worth
     * reporting (FR-C8).
     *
     * The track id is fixed rather than allocated, because the ground ahead
     * is one continuous thing: letting it take a new id each frame would
     * restart the cue rhythm constantly and keep it below the transient
     * threshold forever. Age is carried so it clears FR-C5 immediately — a
     * kerb is not a detector flicker, it is geometry.
     */
    private fun groundHazard(
        depth: DepthMap?,
        walkable: WalkableMask?,
        at: CaptureTime,
    ): Obstacle? {
        if (depth == null || walkable == null) return null
        // Ground analysis is a comparison against the plane the calibration
        // describes, so without a real fit there is no plane to compare to —
        // only 1/inverseDepth, which is not metres. The same rule already
        // governs reporting a distance at all (FR-C9): an admitted unknown
        // beats an invented hazard, and an invented *ground* hazard is worse
        // than most, because it fires every frame rather than flickering.
        if (calibration == CalibrationProfile.UNCALIBRATED) return null

        val r = groundAnalyser.analyse(depth, walkable, sourceAspect, pitchDegrees)
        lastGround = r

        val kind = when {
            r.hazard != HazardKind.NONE -> r.hazard
            r.isRough -> HazardKind.ROUGH_SURFACE
            else -> return null
        }

        // Rough ground has no edge, so it is reported at the near end of the
        // stretch the analyser sampled rather than at a fictional point.
        val distance = if (r.distanceMetres.isFinite()) r.distanceMetres else ROUGH_REPORT_DISTANCE_M

        return Obstacle(
            trackId = GROUND_TRACK_ID,
            cls = if (kind == HazardKind.DESCENDING_STAIRS) ObstacleClass.STAIRS else ObstacleClass.STATIC_OBSTACLE,
            distanceMetres = distance,
            depthConfidence = DepthConfidence.LOW,
            azimuthDegrees = r.azimuthDegrees,
            approachRate = 0f,
            hazard = kind,
            risk = 0f,
            firstSeen = at,
            ageFrames = cfg.minTrackAgeFrames,
        )
    }

    /**
     * Bearing from image position and camera field of view (FR-C3).
     * NFR-A4 bounds the acceptable error at 15 degrees.
     */
    private fun azimuthOf(box: BoundingBox): Float =
        (box.centreX - 0.5f) * calibration.horizontalFovDegrees

    /**
     * Elevated-hazard classification (FR-C8).
     *
     * Two cases are handled here. A detected stairway maps directly. An
     * overhead obstruction is inferred from geometry: if a pole-like or
     * unclassified object never reaches the ground plane in the image, it is
     * suspended at head height, which is exactly the hazard class a cane
     * cannot find at all.
     *
     * TODO(FR-C8): true kerb and step-down detection requires finding a depth
     *   discontinuity along the near edge of the walkable region, independent
     *   of any detection box. That needs `walkable` and `depth` together and is
     *   not yet implemented — steps are currently only reported when the
     *   detector labels them STAIRS.
     */
    private fun classifyHazard(d: Detection, walkable: WalkableMask?): HazardKind = when {
        d.cls == ObstacleClass.STAIRS -> HazardKind.DESCENDING_STAIRS
        d.cls.isOverheadCandidate && d.box.bottomEdge < HORIZON_FRACTION -> HazardKind.OVERHEAD
        else -> HazardKind.NONE
    }

    private data class DistanceEstimate(val metres: Float, val confidence: DepthConfidence)

    /**
     * Distance for one detection (FR-C1, FR-C2, FR-C9).
     *
     * Samples the lower-central region of the box rather than its centroid:
     * for a standing person or a pole the centroid sits in mid-air relative to
     * the contact point, and it is the ground contact that determines when the
     * user collides with it.
     *
     * Confidence comes from the interquartile spread of those samples. A wide
     * spread means the box straddles a depth edge — typically a thin object
     * against a distant background — so the median is not describing one
     * surface. Reporting that as a confident distance is precisely the false
     * precision FR-C9 forbids.
     */
    private fun estimateDistance(box: BoundingBox, depth: DepthMap?): DistanceEstimate {
        if (depth == null) return DistanceEstimate(Float.NaN, DepthConfidence.UNUSABLE)

        val samples = sampleLowerCentral(box, depth)
        if (samples.size < MIN_SAMPLES) {
            return DistanceEstimate(Float.NaN, DepthConfidence.UNUSABLE)
        }

        samples.sort()
        val median = samples[samples.size / 2]
        val q1 = samples[samples.size / 4]
        val q3 = samples[(samples.size * 3) / 4]

        if (median <= 1e-6f) return DistanceEstimate(Float.NaN, DepthConfidence.UNUSABLE)

        // Spread relative to the median, so the measure is scale-free and
        // comparable between near and far obstacles.
        val relativeSpread = ((q3 - q1) / median).coerceAtLeast(0f)
        val agreement = 1f - relativeSpread.coerceAtMost(1f)

        val confidence = when {
            agreement >= HIGH_CONFIDENCE_AGREEMENT -> DepthConfidence.HIGH
            agreement >= cfg.depthConfidenceFloor -> DepthConfidence.LOW
            else -> DepthConfidence.UNUSABLE
        }

        val metres = calibration.toMetres(median)
        return if (!metres.isFinite()) {
            DistanceEstimate(Float.NaN, DepthConfidence.UNUSABLE)
        } else {
            DistanceEstimate(metres, confidence)
        }
    }

    /**
     * Collects inverse-depth samples from the lower-central band of the box.
     *
     * The window is sized relative to the *box*, not the image. Sizing it in
     * image fractions would make the window wider than any distant object, so
     * the samples would be mostly background — yielding both a wrong median
     * and a spuriously low confidence exactly where the obstacle is furthest
     * away and the warning matters most.
     */
    private fun sampleLowerCentral(box: BoundingBox, depth: DepthMap): FloatArray {
        val boxWidth = (box.right - box.left).coerceAtLeast(0f)
        val boxHeight = (box.bottom - box.top).coerceAtLeast(0f)
        val cx = (box.left + box.right) / 2f

        val halfW = boxWidth * CENTRAL_WIDTH_FRACTION / 2f
        val bandH = boxHeight * LOWER_BAND_FRACTION

        var xStart = ((cx - halfW) * depth.width).toInt()
        var xEnd = ((cx + halfW) * depth.width).toInt()
        var yStart = ((box.bottom - bandH) * depth.height).toInt()
        var yEnd = (box.bottom * depth.height).toInt()

        // Guarantee a minimum window so a far, small box still yields enough
        // samples for a meaningful quartile spread.
        if (xEnd - xStart + 1 < MIN_WINDOW_PX) {
            val cxPx = ((xStart + xEnd) / 2)
            xStart = cxPx - MIN_WINDOW_PX / 2
            xEnd = cxPx + MIN_WINDOW_PX / 2
        }
        if (yEnd - yStart + 1 < MIN_WINDOW_PX) {
            yStart = yEnd - MIN_WINDOW_PX + 1
        }

        xStart = xStart.coerceIn(0, depth.width - 1)
        xEnd = xEnd.coerceIn(0, depth.width - 1)
        yStart = yStart.coerceIn(0, depth.height - 1)
        yEnd = yEnd.coerceIn(0, depth.height - 1)
        if (xEnd < xStart || yEnd < yStart) return FloatArray(0)

        val out = FloatArray((xEnd - xStart + 1) * (yEnd - yStart + 1))
        var n = 0
        for (y in yStart..yEnd) {
            for (x in xStart..xEnd) {
                out[n++] = depth.at(x, y)
            }
        }
        return out
    }

    private companion object {
        /** Fixed id for the ground, which is one continuous thing. */
        const val GROUND_TRACK_ID = -1L
        /** Where rough ground is reported, having no single edge. */
        const val ROUGH_REPORT_DISTANCE_M = 2.0f
        /** Fraction of the box width sampled, centred horizontally. */
        const val CENTRAL_WIDTH_FRACTION = 0.5f

        /** Fraction of the box height sampled, measured up from the bottom edge. */
        const val LOWER_BAND_FRACTION = 0.25f

        const val MIN_WINDOW_PX = 3
        const val MIN_SAMPLES = 4
        const val HIGH_CONFIDENCE_AGREEMENT = 0.75f

        /** Image row below which the ground plane appears, for a level camera. */
        const val HORIZON_FRACTION = 0.55f
    }
}
