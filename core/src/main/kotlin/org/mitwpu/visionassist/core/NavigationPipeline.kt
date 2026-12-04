package org.mitwpu.visionassist.core

import org.mitwpu.visionassist.core.audio.AudioSink
import org.mitwpu.visionassist.core.audio.CuePolicy
import org.mitwpu.visionassist.core.audio.GainController
import org.mitwpu.visionassist.core.audio.PathReporter
import org.mitwpu.visionassist.core.telemetry.SessionLog
import org.mitwpu.visionassist.core.config.Profile
import org.mitwpu.visionassist.core.domain.CaptureTime
import org.mitwpu.visionassist.core.domain.Cue
import org.mitwpu.visionassist.core.domain.CuePriority
import org.mitwpu.visionassist.core.domain.DepthMap
import org.mitwpu.visionassist.core.domain.Fault
import org.mitwpu.visionassist.core.domain.FaultKind
import org.mitwpu.visionassist.core.domain.WalkableMask
import org.mitwpu.visionassist.core.fusion.FusionEngine
import org.mitwpu.visionassist.core.perception.DepthEstimator
import org.mitwpu.visionassist.core.perception.FrameTensor
import org.mitwpu.visionassist.core.perception.GroundSegmenter
import org.mitwpu.visionassist.core.perception.ObstacleDetector
import org.mitwpu.visionassist.core.scheduler.MultiRateScheduler
import org.mitwpu.visionassist.core.telemetry.LatencyRecorder

/**
 * The per-frame loop, assembled from platform-independent parts.
 *
 * Everything this class touches is an interface or a pure policy object, so
 * the same source drives the Android app and the Raspberry Pi benchmark build
 * (NFR-M3). Platform code supplies the models, the frames and the audio sink;
 * it does not reimplement the loop.
 */
class NavigationPipeline(
    private val profile: Profile,
    private val detector: ObstacleDetector,
    private val depthEstimator: DepthEstimator,
    private val segmenter: GroundSegmenter,
    private val audioSink: AudioSink,
    private val telemetry: LatencyRecorder = LatencyRecorder(),
    private val clockNanos: () -> Long = System::nanoTime,
) {
    private val scheduler = MultiRateScheduler(profile.rates, profile.capture)
    // Aspect and pitch describe the mount, and the ground analyser needs both
    // to know where the horizon is. Defaulting them would put the horizon in
    // the wrong place and read a sloping floor into flat ground.
    private val fusion = FusionEngine(
        profile.fusion,
        profile.calibration,
        sourceAspect = profile.capture.inputWidth.toFloat() / profile.capture.inputHeight,
        mountPitchDegrees = profile.calibration.mountPitchDegrees,
    )
    private val cuePolicy = CuePolicy(profile.audio, profile.fusion)
    private val pathReporter = PathReporter(profile.audio)

    /**
     * Record of what the user was told, for the report shown when a run stops.
     *
     * Started explicitly rather than on the first frame, so the run the user
     * sees matches the run they began.
     */
    val sessionLog = SessionLog()
    private val gain = GainController(profile.audio)

    private var lastDepth: DepthMap? = null
    private var lastDepthAtNanos = 0L
    private var lastMask: WalkableMask? = null
    private var lastSegHazards: List<org.mitwpu.visionassist.core.domain.Detection> = emptyList()
    private var lastMaskAtNanos = 0L

    /**
     * When each track was last spoken about, to rate-limit speech.
     *
     * Without this a persistent hazard re-announces itself every frame — ten
     * times a second at target throughput. "Silence is a feature" is the first
     * product principle, and a device that repeats "step down" continuously is
     * the failure mode that gets it switched off.
     */
    private val lastSpokenNanos = HashMap<Long, Long>()

    /**
     * Counts from the most recent frame.
     *
     * Cue count alone cannot distinguish "the detector saw nothing" from
     * "fusion rejected everything it saw", and those call for opposite fixes.
     * The benchmark harness needs the same split to attribute a miss to a
     * stage (FR-E5).
     */
    data class FrameStats(
        val detections: Int,
        val obstacles: Int,
        val cues: Int,
        val hadDepth: Boolean,
        val hadMask: Boolean,
    )

    @Volatile
    private var stats: FrameStats? = null

    fun lastFrameStats(): FrameStats? = stats

    /** Tracked obstacles before the relevance filter, for diagnosis (FR-E5). */
    fun lastScoredObstacles(): List<org.mitwpu.visionassist.core.domain.Obstacle> = fusion.lastScored

    /** What the ground ahead is doing, or null when it has not been read. */
    fun lastGround(): org.mitwpu.visionassist.core.fusion.GroundAnalyser.Report? = fusion.lastGround

    /** Latest ambient reading from the MEMS microphone (FR-D4). */
    fun onAmbientSample(dbSpl: Float) = gain.observeAmbient(dbSpl)

    /**
     * Latest downward tilt of the optical axis in degrees, positive
     * looking toward the ground (FR-C8).
     *
     * Ground geometry is measured from the horizon, so the pitch is as much
     * an input to it as the depth map is. Without this the analyser assumes
     * the pose the profile was calibrated at, and every degree the device has
     * moved since becomes a false step.
     */
    fun onPitchSample(degrees: Float) {
        fusion.pitchDegrees = degrees
    }

    /**
     * Processes one captured frame end to end.
     *
     * Degradation is graceful and audible (FR-F4): if depth or segmentation
     * fails the loop continues on the remaining signals and announces the loss
     * rather than stopping or, worse, continuing silently.
     */
    fun onFrame(frame: FrameTensor) {
        val plan = scheduler.planFor()
        val startNanos = clockNanos()

        if (plan.runDepth) {
            runCatching {
                val t0 = clockNanos()
                lastDepth = depthEstimator.estimate(frame)
                lastDepthAtNanos = clockNanos()
                telemetry.record(LatencyRecorder.Stage.DEPTH, (lastDepthAtNanos - t0) / 1e6)
            }.onFailure { audioSink.announceFault(Fault(FaultKind.DEPTH_UNAVAILABLE, frame.capturedAt)) }
        }

        if (plan.runSegmentation) {
            runCatching {
                val t0 = clockNanos()
                lastMask = segmenter.segment(frame)
                // Doors and stairways come from the label map, not the
                // detector, and are held until the next segmentation pass so
                // that frames between passes still know about them.
                lastSegHazards = segmenter.hazards()
                lastMaskAtNanos = clockNanos()
                telemetry.record(LatencyRecorder.Stage.SEGMENT, (lastMaskAtNanos - t0) / 1e6)
            }.onFailure { audioSink.announceFault(Fault(FaultKind.SEGMENTATION_UNAVAILABLE, frame.capturedAt)) }
        }

        if (!plan.runDetection) return

        val detections = runCatching {
            val t0 = clockNanos()
            val d = detector.detect(frame)
            telemetry.record(LatencyRecorder.Stage.DETECT, (clockNanos() - t0) / 1e6)
            d
        }.getOrElse {
            // Detection is the one model with no fallback: without it there is
            // no obstacle map at all, so this is a hard fault, not a degradation.
            audioSink.announceFault(Fault(FaultKind.DETECTOR_UNAVAILABLE, frame.capturedAt))
            audioSink.silence()
            return
        }

        val now = clockNanos()
        val freshDepth = lastDepth?.takeUnless { scheduler.isStale(lastDepthAtNanos, now) }
        val freshMask = lastMask?.takeUnless { scheduler.isStale(lastMaskAtNanos, now) }

        // Segmentation hazards age with the mask they came from: a door seen
        // in a frame that is now stale is a door the user may have passed.
        val segHazards = if (freshMask != null) lastSegHazards else emptyList()
        val allDetections = detections + segHazards

        val fuseStart = clockNanos()
        val obstacles = fusion.fuse(allDetections, freshDepth, freshMask, frame.capturedAt)
        telemetry.record(LatencyRecorder.Stage.FUSE, (clockNanos() - fuseStart) / 1e6)

        val cues = cuePolicy.cuesFor(obstacles, gain.ambientDbSpl)
        val levels = cues.associate { it.trackId to gain.targetLevelFor(it) }

        stats = FrameStats(
            detections = allDetections.size,
            obstacles = obstacles.size,
            cues = cues.size,
            hadDepth = freshDepth != null,
            hadMask = freshMask != null,
        )

        val audioStart = clockNanos()
        preemptNewlyCritical(cues, levels)
        audioSink.render(cues, levels)
        speakNewLabels(cues, audioStart)

        // How open the way ahead is. Silence from the cue layer is ambiguous
        // — no obstacle, no camera and no segmentation all sound the same —
        // so the walkable fraction is spoken in its own right.
        fusion.lastGround?.let { g ->
            pathReporter.update(g.walkableFraction, g.samples, gain.ambientDbSpl, audioStart)
                ?.let { said ->
                    audioSink.speak(said)
                    // Logged with no range: the path state describes the whole
                    // corridor ahead, not an object at a distance.
                    sessionLog.record(
                        subject = "path",
                        phrase = said,
                        distanceMetres = Float.NaN,
                        azimuthDegrees = 0f,
                        nowNanos = audioStart,
                    )
                }
        }

        telemetry.record(LatencyRecorder.Stage.AUDIO, (clockNanos() - audioStart) / 1e6)
        telemetry.recordGlassToAudio(frame.capturedAt.nanos, audioStart)
        telemetry.record(LatencyRecorder.Stage.CAPTURE, (startNanos - frame.capturedAt.nanos) / 1e6)
    }

    /**
     * Pre-empts only on the transition into CRITICAL (FR-D9).
     *
     * Pre-emption interrupts whatever is currently sounding. Re-issuing it every
     * frame while a hazard stays critical would chop the cue stream continuously
     * and destroy the rhythm that encodes distance — the alert would be less
     * intelligible the more urgent the situation became.
     */
    private fun preemptNewlyCritical(cues: List<Cue>, levels: Map<Long, Float>) {
        val criticalNow = cues.filter { it.priority == CuePriority.CRITICAL }
            .mapTo(HashSet()) { it.trackId }

        for (cue in cues) {
            if (cue.priority != CuePriority.CRITICAL) continue
            if (cue.trackId in alreadyPreempted) continue
            audioSink.preempt(cue, levels.getValue(cue.trackId))
        }
        // A track that relaxes below critical may pre-empt again if it escalates.
        alreadyPreempted.clear()
        alreadyPreempted.addAll(criticalNow)
    }

    private val alreadyPreempted = HashSet<Long>()

    /**
     * Speaks each label at most once per [SPEECH_REPEAT_INTERVAL_NANOS] per track.
     * Tracks that have aged out are forgotten so a genuinely new encounter with
     * the same hazard is announced again.
     */
    private fun speakNewLabels(cues: List<Cue>, nowNanos: Long) {
        val live = cues.mapTo(HashSet()) { it.trackId }
        lastSpokenNanos.keys.retainAll(live)

        for (cue in cues) {
            val label = cue.spokenLabel ?: continue
            val last = lastSpokenNanos[cue.trackId]
            if (last != null && nowNanos - last < SPEECH_REPEAT_INTERVAL_NANOS) continue
            lastSpokenNanos[cue.trackId] = nowNanos
            audioSink.speak(label)
            cue.spokenSubject?.let { subject ->
                sessionLog.record(
                    subject = subject,
                    phrase = label,
                    distanceMetres = cue.distanceMetres,
                    azimuthDegrees = cue.azimuthDegrees,
                    nowNanos = nowNanos,
                )
            }
        }
    }

    fun onFault(kind: FaultKind, at: CaptureTime) =
        audioSink.announceFault(Fault(kind, at))

    fun snapshot(): LatencyRecorder = telemetry

    private companion object {
        /** Minimum gap before the same track may be spoken about again. */
        const val SPEECH_REPEAT_INTERVAL_NANOS = 4_000_000_000L
    }
}
