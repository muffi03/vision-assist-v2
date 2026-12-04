package org.mitwpu.visionassist.sim

import org.mitwpu.visionassist.core.NavigationPipeline
import org.mitwpu.visionassist.core.config.FusionConfig
import org.mitwpu.visionassist.core.domain.CaptureTime
import org.mitwpu.visionassist.core.domain.Cue
import org.mitwpu.visionassist.core.domain.Detection
import org.mitwpu.visionassist.core.fusion.RiskModel
import org.mitwpu.visionassist.core.perception.FrameTensor
import org.mitwpu.visionassist.core.perception.ObstacleDetector
import kotlin.math.abs
import kotlin.random.Random

/**
 * Measures what the pipeline gets right, against ground truth it cannot see.
 *
 * The scenario harness already renders a world the pipeline consumes. This
 * asks the question the harness stops short of: of the obstacles that were
 * genuinely there and genuinely warranted a cue, how many produced one, and
 * how many cues described nothing?
 *
 * ## What this measures, and what it does not
 *
 * The scene is synthetic, so the detector sees every obstacle that is in
 * frame. That is deliberate and it is also the limit of the result: these
 * figures describe the **fusion and cue pipeline** — relevance filtering,
 * corridor geometry, tracking, transient rejection, depth confidence, risk
 * ranking and the concurrent-cue cap — and say nothing about whether YOLOv8
 * would have found the obstacle in the first place. That second question
 * needs labelled camera footage, which this project does not have.
 *
 * It is still the right measurement for NFR-A1 and NFR-A2, because both are
 * written about the *system's* behaviour in the walkable corridor rather than
 * about a detector's mAP. A detector with excellent mAP can still fail NFR-A1,
 * since everything between a detection and a cue is a decision this file
 * grades.
 *
 * ## Ground truth
 *
 * An obstacle warrants a cue at time t when it is visible, within
 * [FusionConfig.maxRangeMetres], and inside the walking corridor at its own
 * distance. Those are the specification's own definitions of relevance
 * (FR-C6), taken from [RiskModel] so that the bar cannot drift from the one
 * the requirement sets.
 *
 * What is deliberately *not* excused: the three-frame confirmation window
 * (FR-C5), low depth confidence (FR-C9) and the three-cue cap (FR-C7) are all
 * pipeline decisions, so an obstacle they suppress counts as a miss. Those
 * suppressions are the cost of the design, and a recall figure that excused
 * them would be measuring nothing. The confirmation window is reported
 * separately as well, because it is a fixed, known latency rather than a
 * failure.
 *
 *     ./build.sh accuracy
 */
object Accuracy {

    private const val FPS = 10
    private const val DURATION_S = 12.0f
    private const val FRAMES = (DURATION_S * FPS).toInt()

    /** Bearing within which a cue is taken to be about a given obstacle. */
    private const val MATCH_DEGREES = 15f

    /** NFR-A1 is written about obstacles at or inside this range. */
    private const val NEAR_RANGE_M = 3.0f

    private val cfg = FusionConfig()

    // ---- tallies ----

    private class Tally {
        var tp = 0
        var fp = 0
        var fn = 0
        var frames = 0
        var exactFrames = 0

        /** The same, counting only obstacles at or inside [NEAR_RANGE_M]. */
        var nearTp = 0
        var nearFn = 0

        /** Misses attributable to the three-frame confirmation window. */
        var warmupFn = 0

        /**
         * Why each miss happened. A recall figure says how much was lost; this
         * says which design decision spent it, which is the part that can be
         * acted on.
         */
        var capFn = 0
        var otherFn = 0

        val distanceErrors = ArrayList<Double>()

        val precision get() = if (tp + fp == 0) Double.NaN else tp.toDouble() / (tp + fp)
        val recall get() = if (tp + fn == 0) Double.NaN else tp.toDouble() / (tp + fn)
        val f1 get() = if (precision.isNaN() || recall.isNaN() || precision + recall == 0.0)
            Double.NaN else 2 * precision * recall / (precision + recall)
        val nearRecall get() = if (nearTp + nearFn == 0) Double.NaN
            else nearTp.toDouble() / (nearTp + nearFn)

        /**
         * Recall once each track has cleared its confirmation window.
         *
         * Reported beside the raw figure because the two answer different
         * questions: whether the device ever warns about an obstacle, and
         * whether it warns about it on the first frame it could have.
         */
        val steadyRecall get() = if (tp + fn - warmupFn <= 0) Double.NaN
            else tp.toDouble() / (tp + fn - warmupFn)

        /** A frame is exact when every relevant obstacle cued and nothing else did. */
        val frameAccuracy get() = if (frames == 0) Double.NaN
            else exactFrames.toDouble() / frames

        fun add(o: Tally) {
            tp += o.tp; fp += o.fp; fn += o.fn
            frames += o.frames; exactFrames += o.exactFrames
            nearTp += o.nearTp; nearFn += o.nearFn; warmupFn += o.warmupFn
            capFn += o.capFn; otherFn += o.otherFn
            distanceErrors.addAll(o.distanceErrors)
        }
    }

    /**
     * Drops a fraction of detections, to ask what the pipeline does when the
     * detector blinks.
     *
     * Only misses are injected, not phantoms: a spurious box needs a plausible
     * position and size to be a fair test, and inventing one would be choosing
     * the answer. So the precision figures below are measured against a
     * detector that never hallucinates, and should be read that way.
     */
    private class BlinkingDetector(
        private val inner: ObstacleDetector,
        private val missRate: Double,
        private val rng: Random,
    ) : ObstacleDetector by inner {
        override fun detect(frame: FrameTensor): List<Detection> =
            inner.detect(frame).filter { rng.nextDouble() >= missRate }
    }

    // ---- ground truth ----

    /** True when the specification says this obstacle warrants a cue at t. */
    private fun warrantsCue(o: SimObstacle, t: Float): Boolean {
        if (!o.isVisibleAt(t)) return false
        val d = o.distanceAt(t)
        if (d > cfg.maxRangeMetres) return false
        val lateral = abs(RiskModel.lateralOffsetMetres(o.azimuthDeg, d))
        return lateral <= RiskModel.corridorHalfWidthAt(d, cfg)
    }

    /**
     * Pairs cues with obstacles by bearing, nearest first, one to one.
     *
     * Greedy on bearing error rather than optimal assignment: with at most
     * three cues and five obstacles the two agree, and the greedy version is
     * the one a reader can check by hand against the scenario table.
     */
    private fun match(cues: List<Cue>, visible: List<SimObstacle>): Map<Cue, SimObstacle> {
        val pairs = ArrayList<Triple<Float, Cue, SimObstacle>>()
        for (c in cues) for (o in visible) {
            val err = abs(c.azimuthDegrees - o.azimuthDeg)
            if (err <= MATCH_DEGREES) pairs.add(Triple(err, c, o))
        }
        pairs.sortBy { it.first }
        val out = HashMap<Cue, SimObstacle>()
        val taken = HashSet<SimObstacle>()
        for ((_, c, o) in pairs) {
            if (c in out || o in taken) continue
            out[c] = o
            taken.add(o)
        }
        return out
    }

    // ---- the run ----

    /**
     * @param capOverride raises [FusionConfig.maxConcurrentCues] for the
     *   pipeline only. Ground truth is unaffected, because what warrants a cue
     *   does not depend on how many the device is willing to play at once —
     *   which is exactly what makes the counterfactual meaningful.
     */
    private fun score(
        scene: Scene,
        missRate: Double,
        seed: Int,
        capOverride: Int? = null,
    ): Tally {
        val clock = VirtualClock()
        val sink = ConsoleAudioSink(out = StringBuilder())
        val costs = InferenceCosts()
        val base = SimulatedDetector(scene, clock, costs)
        val detector =
            if (missRate <= 0.0) base
            else BlinkingDetector(base, missRate, Random(seed))

        val profile = buildProfile().let {
            if (capOverride == null) it
            else it.copy(fusion = cfg.copy(maxConcurrentCues = capOverride))
        }
        val pipeline = NavigationPipeline(
            profile = profile,
            detector = detector,
            depthEstimator = SimulatedDepthEstimator(scene, clock, costs),
            segmenter = SimulatedSegmenter(scene, clock, costs),
            audioSink = sink,
            clockNanos = clock::now,
        )

        val interval = 1_000_000_000L / FPS
        for (i in 0 until FRAMES) {
            val capture = i * interval
            if (clock.nowNanos < capture) clock.advanceMillis((capture - clock.nowNanos) / 1e6)
            pipeline.onAmbientSample(52f)
            pipeline.onFrame(
                SimFrame(CaptureTime(capture), 640, 480, i.toFloat() / FPS)
            )
        }

        // How long each obstacle has warranted a cue, so the confirmation
        // window can be separated from a genuine miss.
        val relevantRun = HashMap<SimObstacle, Int>()
        val tally = Tally()

        for (i in sink.rendered.indices) {
            val t = i.toFloat() / FPS
            val visible = scene.obstacles.filter { it.isVisibleAt(t) }
            val relevant = scene.obstacles.filter { warrantsCue(it, t) }
            for (o in scene.obstacles) {
                relevantRun[o] = if (o in relevant) (relevantRun[o] ?: 0) + 1 else 0
            }

            // The ground track is the floor, not an object in it, and has no
            // counterpart in the obstacle list. Scored separately or not at all.
            val cues = sink.rendered[i].filter { it.trackId != GROUND_TRACK_ID }
            val paired = match(cues, visible)

            var tp = 0
            var fp = 0
            for (c in cues) {
                val o = paired[c]
                if (o != null && o in relevant) {
                    tp++
                    val trueD = o.distanceAt(t)
                    if (c.distanceMetres.isFinite() && trueD > 0f) {
                        tally.distanceErrors.add(
                            abs(c.distanceMetres - trueD).toDouble() / trueD
                        )
                    }
                    if (trueD <= NEAR_RANGE_M) tally.nearTp++
                } else {
                    fp++
                }
            }
            val cued = paired.values.toSet()
            val missed = relevant.filterNot { it in cued }
            for (o in missed) {
                if (o.distanceAt(t) <= NEAR_RANGE_M) tally.nearFn++
                // Attribution, in the order the pipeline applies the gates: a
                // track still inside its confirmation window was never
                // eligible, and only then can the cap be what removed it.
                when {
                    (relevantRun[o] ?: 0) <= cfg.minTrackAgeFrames -> tally.warmupFn++
                    relevant.size > cfg.maxConcurrentCues -> tally.capFn++
                    else -> tally.otherFn++
                }
            }

            tally.tp += tp
            tally.fp += fp
            tally.fn += missed.size
            tally.frames++
            if (missed.isEmpty() && fp == 0) tally.exactFrames++
        }
        return tally
    }

    private const val GROUND_TRACK_ID = -1L

    // ---- reporting ----

    private fun pct(v: Double) = if (v.isNaN()) "    —" else "%5.1f".format(v * 100)

    private fun row(label: String, t: Tally) = buildString {
        append("  %-12s".format(label))
        append(" %5d %5d %5d".format(t.tp, t.fp, t.fn))
        append("   %s %s %s".format(pct(t.precision), pct(t.recall), pct(t.f1)))
        append("   %s".format(pct(t.frameAccuracy)))
        append("   %s".format(pct(t.nearRecall)))
    }

    @JvmStatic
    fun main(args: Array<String>) {
        println("Cue accuracy against scenario ground truth.")
        println("$FRAMES frames per scenario at $FPS fps (${DURATION_S.toInt()} s), " +
            "corridor and range per FR-C6.")
        println()
        println("  %-12s %5s %5s %5s   %5s %5s %5s   %5s   %5s".format(
            "scenario", "TP", "FP", "FN", "prec", "rec", "F1", "frame", "≤3m"))

        val overall = Tally()
        for ((label, scene) in Scenarios.all) {
            val t = score(scene, missRate = 0.0, seed = 1)
            overall.add(t)
            println(row(label, t))
        }
        println("  " + "-".repeat(66))
        println(row("ALL", overall))

        println()
        println("  precision = cues that described a real, relevant obstacle")
        println("  recall    = relevant obstacles that produced a cue")
        println("  frame     = frames where every relevant obstacle cued and nothing else did")
        println("  ≤3m       = recall restricted to obstacles within 3 m (NFR-A1's range)")

        // The requirement figures, stated against their own thresholds.
        val seconds = DURATION_S * Scenarios.all.size
        val falsePerMin = overall.fp / (seconds / 60.0)
        val med = overall.distanceErrors.sorted().let {
            if (it.isEmpty()) Double.NaN else it[it.size / 2]
        }
        println()
        println("  NFR-A1  recall within the corridor at ≤3 m   %s%%   (requires ≥ 90%%)   %s"
            .format(pct(overall.nearRecall).trim(), verdict(overall.nearRecall >= 0.90)))
        println("  NFR-A2  false alerts per minute              %5.2f   (requires ≤ 2)     %s"
            .format(falsePerMin, verdict(falsePerMin <= 2.0)))
        println("  NFR-A3  median distance error                %s%%   (requires ≤ 20%%)  %s"
            .format(pct(med).trim(), verdict(med <= 0.20)))
        println()
        println("  Excluding the %d-frame confirmation window (FR-C5), recall is %s%%."
            .format(cfg.minTrackAgeFrames, pct(overall.steadyRecall).trim()))

        // Where the missing recall went. Every one of these is a requirement
        // doing its job, which is why the headline number is a conflict
        // between requirements rather than a defect.
        println()
        println("  The %d misses, by the gate that caused them:".format(overall.fn))
        println("    %4d  the %d-cue concurrency cap, FR-C7"
            .format(overall.capFn, cfg.maxConcurrentCues))
        println("    %4d  the %d-frame track confirmation window, FR-C5"
            .format(overall.warmupFn, cfg.minTrackAgeFrames))
        println("    %4d  depth confidence, risk threshold or association, FR-C9"
            .format(overall.otherFn))

        // Counterfactual: the cap is the only one of the three that is a free
        // parameter, so it is the only one worth re-running.
        println()
        println("  Counterfactual — concurrency cap raised, everything else unchanged:")
        println("  %-10s %5s %5s   %5s   %5s".format("cap", "TP", "FN", "rec", "≤3m"))
        for (cap in listOf(3, 4, 5, 6)) {
            val t = Tally()
            for ((_, scene) in Scenarios.all) t.add(score(scene, 0.0, 1, capOverride = cap))
            println("  %-10s %5d %5d   %s   %s".format(
                if (cap == cfg.maxConcurrentCues) "$cap (ship)" else "$cap",
                t.tp, t.fn, pct(t.recall), pct(t.nearRecall)))
        }

        // Robustness: the pipeline's recall when the detector itself blinks.
        println()
        println("  Detector miss rate injected (recall of the pipeline, not of the detector):")
        println("  %-12s %5s %5s %5s   %5s".format("miss rate", "TP", "FN", "rec", "≤3m"))
        for (rate in listOf(0.0, 0.05, 0.10, 0.20)) {
            val t = Tally()
            // Three seeds, so a single unlucky draw is not the result.
            for (s in 1..3) for ((_, scene) in Scenarios.all) t.add(score(scene, rate, s))
            println("  %-12s %5d %5d   %s   %s".format(
                "%.0f%%".format(rate * 100), t.tp, t.fn, pct(t.recall), pct(t.nearRecall)))
        }

        println()
        println("  Scope: the synthetic detector sees every obstacle in frame, so these")
        println("  grade fusion and cue policy, not YOLOv8's detection accuracy. Only")
        println("  misses are injected above, never phantom detections, so precision is")
        println("  measured against a detector that does not hallucinate.")
    }

    private fun verdict(ok: Boolean) = if (ok) "PASS" else "FAIL"
}
