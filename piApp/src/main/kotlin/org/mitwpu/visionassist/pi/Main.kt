package org.mitwpu.visionassist.pi

import org.mitwpu.visionassist.core.NavigationPipeline
import org.mitwpu.visionassist.core.config.Profile

/**
 * Secondary deployment target: Raspberry Pi 5 + Hailo-8L (SRS 2.1, HI-5, SI-6).
 *
 * The point of this module is NFR-M3 — the system must run on the Pi with no
 * change to fusion or audio source. Everything platform-specific is confined
 * to the three perception implementations and the audio sink below; the
 * pipeline, the risk model, the cue policy and the gain controller are
 * imported from `core` unmodified.
 *
 * If this file ever needs to reach into fusion or audio internals, the NFR-M3
 * boundary has been violated and the abstraction needs fixing rather than
 * working around.
 *
 * Status: PRD risk R-7 — this target is unfunded and explicitly optional
 * (open issue OI-3). It exists for comparative benchmarking, not as a product
 * path, and the phone target is self-sufficient without it.
 */
object Main {

    @JvmStatic
    fun main(args: Array<String>) {
        val profile: Profile = TODO("load a profile from config/profiles/ (NFR-M2)")

        @Suppress("UNREACHABLE_CODE")
        val pipeline = NavigationPipeline(
            profile = profile,
            detector = TODO("HailoRT detector (SI-6) implementing ObstacleDetector"),
            depthEstimator = TODO("HailoRT depth estimator implementing DepthEstimator"),
            segmenter = TODO("HailoRT segmenter implementing GroundSegmenter"),
            audioSink = TODO("ALSA sink implementing AudioSink"),
        )

        // TODO: MIPI CSI-2 capture loop (HI-5), feeding pipeline.onFrame.
        println("vision-assist pi target: not yet implemented (see OI-3)")
    }
}
