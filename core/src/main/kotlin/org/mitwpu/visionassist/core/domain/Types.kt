package org.mitwpu.visionassist.core.domain

/**
 * Platform-independent domain vocabulary shared by fusion (Module C) and
 * audio (Module D). Nothing in this package may import Android or any
 * platform runtime — that decoupling is what NFR-M1 and NFR-M3 require.
 */

/** Monotonic capture timestamp in nanoseconds. Set at acquisition (FR-A5). */
@JvmInline
value class CaptureTime(val nanos: Long)

/** Normalised image-space box, origin top-left, each component in [0,1]. */
data class BoundingBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
) {
    val centreX: Float get() = (left + right) / 2f
    val bottomEdge: Float get() = bottom
}

/**
 * Classes the detector must recognise (FR-B8).
 *
 * ANIMAL extends the list FR-B8 names. A loose dog is a genuine mobility
 * hazard and behaves unlike anything else here — it moves unpredictably and
 * at ankle height, where a cane finds it late — so folding it into
 * STATIC_OBSTACLE would describe it wrongly to the user. The SRS table is
 * owed this row.
 */
enum class ObstacleClass {
    PERSON, VEHICLE, BICYCLE, POLE, STAIRS, DOOR, CHAIR, TABLE, ANIMAL, STATIC_OBSTACLE;

    /**
     * Head-height hazards warrant a distinguishing cue even at moderate
     * distance, because the cane cannot find them at all.
     */
    val isOverheadCandidate: Boolean
        get() = this == POLE || this == DOOR || this == STATIC_OBSTACLE
}

/** Raw detector output for one frame (FR-B1). */
data class Detection(
    val cls: ObstacleClass,
    val box: BoundingBox,
    val confidence: Float,
)

/**
 * Relative inverse-depth map as produced by MiDaS (FR-B2). Values carry no
 * metric meaning until scaled by a [org.mitwpu.visionassist.core.config.CalibrationProfile].
 */
data class DepthMap(
    val width: Int,
    val height: Int,
    val inverseDepth: FloatArray,
) {
    fun at(x: Int, y: Int): Float = inverseDepth[y * width + x]

    // Structural equality on a FloatArray field would be reference equality;
    // identity is the honest default here and avoids a costly deep compare.
    override fun equals(other: Any?): Boolean = this === other
    override fun hashCode(): Int = System.identityHashCode(this)
}

/** Walkable-ground mask from segmentation (FR-B3). */
data class WalkableMask(
    val width: Int,
    val height: Int,
    val walkable: BooleanArray,
) {
    fun isWalkable(x: Int, y: Int): Boolean = walkable[y * width + x]

    override fun equals(other: Any?): Boolean = this === other
    override fun hashCode(): Int = System.identityHashCode(this)
}

/**
 * How much to trust a distance estimate. FR-C9 requires flagging low
 * confidence rather than reporting a false distance — the product principle
 * is that a wrong number is worse than an admitted unknown.
 */
enum class DepthConfidence { HIGH, LOW, UNUSABLE }

/**
 * Elevated hazard categories that override normal risk ordering (FR-C8).
 *
 * ROUGH_SURFACE is not a point hazard like the others: it describes the
 * ground over a stretch rather than an edge at a distance. It earns a place
 * because the correct response differs again — not "steer around it" or
 * "change your gait at a specific moment", but "slow down, the footing is
 * unreliable from here".
 */
enum class HazardKind { NONE, STEP_DOWN, STEP_UP, DESCENDING_STAIRS, OVERHEAD, ROUGH_SURFACE }

/**
 * A tracked, fused obstacle — the output of Module C and the only thing
 * Module D is allowed to see.
 */
data class Obstacle(
    val trackId: Long,
    val cls: ObstacleClass,
    val distanceMetres: Float,
    val depthConfidence: DepthConfidence,
    /** Degrees from straight ahead; negative left, positive right (FR-C3). */
    val azimuthDegrees: Float,
    /** Metres per second along the line of sight; negative means closing. */
    val approachRate: Float,
    val hazard: HazardKind,
    /** Monotonic 0..1 collision-risk score (FR-C4). */
    val risk: Float,
    val firstSeen: CaptureTime,
    /** Frames this track has been observed. Gates transient rejection (FR-C5). */
    val ageFrames: Int = 1,
)

/** Urgency bands that drive pre-emption (FR-D9) and speech gating (FR-D6). */
enum class CuePriority { CRITICAL, ELEVATED, ROUTINE, INFORMATIONAL }

/**
 * A rendered audio intent. Deliberately describes *what to convey*, not how
 * to synthesise it — the platform audio sink owns synthesis, so this type
 * crosses the Android/Pi boundary unchanged.
 */
data class Cue(
    val trackId: Long,
    val priority: CuePriority,
    val azimuthDegrees: Float,
    /** Clicks per second; encodes distance (FR-D2). */
    val repetitionRate: Float,
    val vocabularyId: String,
    /** Non-null only when a spoken label is warranted (FR-D8). */
    val spokenLabel: String? = null,
    /**
     * The bare subject of [spokenLabel] — "person", "door", "uneven ground".
     *
     * Carried separately so the session log can group encounters by what they
     * were without parsing the sentence back apart. [spokenLabel] is phrasing
     * and may change; this is the thing itself.
     */
    val spokenSubject: String? = null,
    /**
     * Range to the obstacle in metres, NaN when it has none.
     *
     * Distance is already in [repetitionRate] as a rate the ear can read, but
     * speech and the session report both need the number itself.
     */
    val distanceMetres: Float = Float.NaN,
)

/** Faults that must always be announced — never fail silently (FR-F2, NFR-R3). */
enum class FaultKind {
    CAMERA_DISCONNECTED,
    DETECTOR_UNAVAILABLE,
    DEPTH_UNAVAILABLE,
    SEGMENTATION_UNAVAILABLE,
    BATTERY_LOW,
    BATTERY_CRITICAL,
    THERMAL_THROTTLED,
}

data class Fault(val kind: FaultKind, val at: CaptureTime, val detail: String? = null)
