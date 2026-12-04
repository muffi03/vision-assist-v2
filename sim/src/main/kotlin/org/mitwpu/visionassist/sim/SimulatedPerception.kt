package org.mitwpu.visionassist.sim

import org.mitwpu.visionassist.core.domain.CaptureTime
import org.mitwpu.visionassist.core.domain.DepthMap
import org.mitwpu.visionassist.core.domain.Detection
import org.mitwpu.visionassist.core.domain.WalkableMask
import org.mitwpu.visionassist.core.perception.DepthEstimator
import org.mitwpu.visionassist.core.perception.FrameTensor
import org.mitwpu.visionassist.core.perception.GroundSegmenter
import org.mitwpu.visionassist.core.perception.ObstacleDetector

/**
 * A deterministic clock that advances only when simulated work is done.
 *
 * Using wall-clock time here would report sub-millisecond latencies, because
 * rendering a synthetic scene is far cheaper than running three neural
 * networks — the demo would appear to pass NFR-P1 by an enormous margin while
 * measuring nothing. Charging each stage its modelled inference cost instead
 * makes the reported glass-to-audio figure a real statement about the
 * *schedule*, given per-stage costs, even though the costs themselves are
 * assumptions until measured on device (FR-E3).
 */
class VirtualClock(startNanos: Long = 0L) {
    var nowNanos: Long = startNanos
        private set

    fun advanceMillis(millis: Double) {
        nowNanos += (millis * 1_000_000).toLong()
    }

    fun now(): Long = nowNanos
}

/**
 * Modelled per-stage inference costs in milliseconds.
 *
 * Defaults are order-of-magnitude figures for a mid-range Android NPU running
 * the fp16 variants. They are placeholders for measurement (FR-E4/E5), not
 * results, and the demo prints them as such.
 */
data class InferenceCosts(
    val detectMs: Double = 28.0,
    val depthMs: Double = 62.0,
    val segmentMs: Double = 85.0,
    val fuseMs: Double = 2.0,
    val audioMs: Double = 3.0,
) {
    companion object {
        /** Roughly the int8 profile: cheaper, and the endurance profile's premise. */
        val QUANTISED = InferenceCosts(detectMs = 17.0, depthMs = 38.0, segmentMs = 52.0)
    }
}

data class SimFrame(
    override val capturedAt: CaptureTime,
    override val width: Int,
    override val height: Int,
    val timeSeconds: Float,
) : FrameTensor

class SimulatedDetector(
    private val scene: Scene,
    private val clock: VirtualClock,
    private val costs: InferenceCosts,
    override val variantId: String = "sim-detector",
) : ObstacleDetector {
    override val isReady = true

    override fun detect(frame: FrameTensor): List<Detection> {
        clock.advanceMillis(costs.detectMs)
        return scene.detectionsAt((frame as SimFrame).timeSeconds)
    }

    override fun close() = Unit
}

class SimulatedDepthEstimator(
    private val scene: Scene,
    private val clock: VirtualClock,
    private val costs: InferenceCosts,
    override val variantId: String = "sim-depth",
) : DepthEstimator {
    override val isReady = true

    override fun estimate(frame: FrameTensor): DepthMap {
        clock.advanceMillis(costs.depthMs)
        return scene.depthAt((frame as SimFrame).timeSeconds)
    }

    override fun close() = Unit
}

class SimulatedSegmenter(
    private val scene: Scene,
    private val clock: VirtualClock,
    private val costs: InferenceCosts,
    override val variantId: String = "sim-segmenter",
) : GroundSegmenter {
    override val isReady = true

    override fun segment(frame: FrameTensor): WalkableMask {
        clock.advanceMillis(costs.segmentMs)
        return scene.walkableAt((frame as SimFrame).timeSeconds)
    }

    override fun close() = Unit
}

/**
 * A detector that throws, for exercising the fail-loudly path (FR-F2, NFR-R3).
 */
class FailingDetector(override val variantId: String = "sim-failing") : ObstacleDetector {
    override val isReady = false
    override fun detect(frame: FrameTensor): List<Detection> =
        throw IllegalStateException("simulated inference failure")

    override fun close() = Unit
}
