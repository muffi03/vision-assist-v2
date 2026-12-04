package org.mitwpu.visionassist.core.scheduler

import org.mitwpu.visionassist.core.config.CaptureConfig
import org.mitwpu.visionassist.core.config.ScheduleRates

/**
 * Multi-rate execution policy (FR-B4).
 *
 * Three models cannot all run every frame on one shared accelerator (C-2,
 * risk R-1). This scheduler is the primary lever against that: detection runs
 * every frame because it drives cue timing, while depth and segmentation run
 * at reduced rates because scene geometry and ground extent change far more
 * slowly than obstacle position does.
 *
 * The divisors are configuration, not constants (NFR-M2) — they are among the
 * main axes the benchmark matrix sweeps.
 */
class MultiRateScheduler(
    private val rates: ScheduleRates,
    private val capture: CaptureConfig,
) {
    private var frameIndex = 0L

    data class Plan(
        val runDetection: Boolean,
        val runDepth: Boolean,
        val runSegmentation: Boolean,
    )

    /**
     * Decides which models run for the next frame.
     *
     * Depth and segmentation are deliberately offset onto different frames so
     * their costs do not land on the same frame as each other, which would
     * produce a periodic latency spike and inflate p95 (NFR-P1).
     */
    fun planFor(index: Long = frameIndex++): Plan = Plan(
        runDetection = index % rates.detectEveryNthFrame == 0L,
        runDepth = index % rates.depthEveryNthFrame == 0L,
        runSegmentation = index % rates.segmentEveryNthFrame == 2L,
    )

    /** True when a cached model output is too old to fuse (FR-B7). */
    fun isStale(producedAtNanos: Long, nowNanos: Long): Boolean =
        (nowNanos - producedAtNanos) / 1_000_000 > capture.stalenessThresholdMillis

    fun reset() {
        frameIndex = 0
    }
}
