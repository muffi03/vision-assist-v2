package org.mitwpu.visionassist.core.config

/**
 * Externalised runtime configuration (NFR-M2).
 *
 * Every threshold, rate and model selection in the system is reachable from
 * here. Nothing downstream may hard-code a tunable value — the benchmark
 * harness (Module E) sweeps the configuration matrix by generating these
 * objects, so any constant buried in code is a configuration the study
 * cannot explore.
 *
 * The named profiles required by FR-E9 are instances of [Profile] committed
 * under config/profiles/ once the Pareto analysis has selected them.
 */

/** Which model variant to load for each stage (FR-B5). */
data class ModelSelection(
    val detectorVariant: String,
    val depthVariant: String,
    val segmenterVariant: String,
)

/** Multi-rate scheduler divisors (FR-B4). A value of N means "every Nth frame". */
data class ScheduleRates(
    val detectEveryNthFrame: Int = 1,
    val depthEveryNthFrame: Int = 3,
    val segmentEveryNthFrame: Int = 5,
) {
    init {
        require(detectEveryNthFrame >= 1) { "detect divisor must be >= 1" }
        require(depthEveryNthFrame >= 1) { "depth divisor must be >= 1" }
        require(segmentEveryNthFrame >= 1) { "segment divisor must be >= 1" }
    }
}

data class CaptureConfig(
    val inputWidth: Int = 640,
    val inputHeight: Int = 480,
    /** Ring-buffer depth; oldest frame is dropped on overflow (FR-A2). */
    val ringBufferFrames: Int = 4,
    /** Outputs older than this are discarded rather than fused (FR-B7). */
    val stalenessThresholdMillis: Long = 300,
)

data class FusionConfig(
    /** Obstacles beyond this range are suppressed entirely (FR-C6). */
    val maxRangeMetres: Float = 6.0f,
    /** Half-width of the walking corridor at 1 m, in metres (FR-C6). */
    val corridorHalfWidthMetres: Float = 0.75f,
    /** Maximum simultaneous cues (FR-C7). */
    val maxConcurrentCues: Int = 3,
    /** Track must persist this many frames before it may raise a cue (FR-C5). */
    val minTrackAgeFrames: Int = 3,
    /** Below this depth agreement, distance is reported as unusable (FR-C9). */
    val depthConfidenceFloor: Float = 0.35f,
)

data class AudioConfig(
    /** Cue rate at the closest modelled distance, in clicks per second (FR-D2). */
    val maxRepetitionRateHz: Float = 12.0f,
    val minRepetitionRateHz: Float = 1.0f,
    /** Above this ambient level, non-urgent speech is suppressed (FR-D6). */
    val speechSuppressionDbSpl: Float = 72.0f,
    /**
     * Hard ceiling at the ear. Adaptive gain may never exceed this regardless
     * of ambient level (FR-D7, NFR-S1) — this is a hearing-safety limit, not
     * a preference, and must be verified with a calibrated meter.
     */
    val maxOutputDbSpl: Float = 85.0f,
    val vocabularyId: String = "default",
    /** 0 = silent, 1 = hazards only, 2 = routine labels too (FR-D8). */
    val speechVerbosity: Int = 1,
)

/**
 * Depth calibration (FR-C2, FR-F5).
 *
 * MiDaS returns relative inverse depth. Recovering metric distance requires
 * a per-mount-geometry fit, because the scale depends on camera height and
 * pitch on the spectacle frame. C-5 and NFR-A3 bound how well this can work:
 * the target is 20% relative error over 1-5 m, not precision.
 */
data class CalibrationProfile(
    val scale: Float,
    val shift: Float,
    val cameraHeightMetres: Float = 1.55f,
    val horizontalFovDegrees: Float = 70.0f,
    /** Downward tilt of the optical axis; positive looks toward the ground. */
    val mountPitchDegrees: Float = 0.0f,
) {
    /** Converts relative inverse depth to metres. */
    fun toMetres(inverseDepth: Float): Float {
        val denom = scale * inverseDepth + shift
        return if (denom <= 1e-6f) Float.POSITIVE_INFINITY else 1f / denom
    }

    companion object {
        /** Placeholder until the calibration routine has been run (FR-F5). */
        val UNCALIBRATED = CalibrationProfile(scale = 1.0f, shift = 0.0f)
    }
}

data class Profile(
    val name: String,
    val models: ModelSelection,
    val rates: ScheduleRates = ScheduleRates(),
    val capture: CaptureConfig = CaptureConfig(),
    val fusion: FusionConfig = FusionConfig(),
    val audio: AudioConfig = AudioConfig(),
    val calibration: CalibrationProfile = CalibrationProfile.UNCALIBRATED,
)
