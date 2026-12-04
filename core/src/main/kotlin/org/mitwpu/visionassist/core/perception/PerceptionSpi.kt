package org.mitwpu.visionassist.core.perception

import org.mitwpu.visionassist.core.domain.CaptureTime
import org.mitwpu.visionassist.core.domain.DepthMap
import org.mitwpu.visionassist.core.domain.Detection
import org.mitwpu.visionassist.core.domain.WalkableMask

/**
 * Service-provider interface for the perception layer (Module B).
 *
 * This file is the NFR-M1 boundary. Core fusion and audio depend only on
 * these three interfaces; TFLite, NNAPI, HailoRT and every compressed model
 * variant live behind them. Adding a backend must not require editing
 * anything in the `fusion` or `audio` packages.
 *
 * FR-B5 falls out of this for free: a compressed variant is just a different
 * implementation selected by configuration, not a code change.
 */

/** An opaque, already-preprocessed input tensor owned by the platform layer. */
interface FrameTensor {
    val capturedAt: CaptureTime
    val width: Int
    val height: Int
}

/**
 * Common lifecycle. Implementations are expected to be expensive to create
 * and cheap to invoke; [close] releases accelerator handles.
 */
interface PerceptionModel : AutoCloseable {
    /** Identifier of the loaded variant, e.g. "yolov8n-int8-ptq". Logged with every benchmark row (FR-E5). */
    val variantId: String

    /** True once weights are resident and the delegate is ready (NFR-P6). */
    val isReady: Boolean
}

/** YOLOv8 or any drop-in replacement (FR-B1). */
interface ObstacleDetector : PerceptionModel {
    fun detect(frame: FrameTensor): List<Detection>
}

/** MiDaS or any drop-in replacement (FR-B2). */
interface DepthEstimator : PerceptionModel {
    fun estimate(frame: FrameTensor): DepthMap
}

/** DeepLabV3 or any drop-in replacement (FR-B3). */
interface GroundSegmenter : PerceptionModel {
    fun segment(frame: FrameTensor): WalkableMask

    /**
     * Obstacles the label map reveals that the detector cannot (FR-B8).
     *
     * A segmenter trained on an indoor-and-outdoor label set knows about
     * doors and stairways, which no COCO detector does and which are the two
     * hazards a cane finds latest. Reporting them through the same Detection
     * type lets fusion rank them beside everything else rather than treating
     * them as a special case.
     *
     * Valid only for the most recent [segment] call. Defaults to empty, so a
     * segmenter whose labels carry no such classes is unaffected.
     */
    fun hazards(): List<Detection> = emptyList()
}

/**
 * Serialises accelerator access (FR-B6).
 *
 * Three models contend for one NPU (constraint C-2). Without an explicit
 * arbiter, concurrent submissions either deadlock or starve the detector —
 * and the detector is the one model that must run every frame. Implementations
 * must guarantee that a CRITICAL-path detection request is never blocked
 * indefinitely behind depth or segmentation work.
 */
interface AcceleratorArbiter {
    /**
     * Runs [work] with exclusive accelerator access.
     *
     * @param priority lower values are admitted first; the detector should
     *   always be submitted at the lowest value so it cannot be starved.
     */
    fun <T> withAccelerator(priority: Int, work: () -> T): T
}
