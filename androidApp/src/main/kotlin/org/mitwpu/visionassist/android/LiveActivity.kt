package org.mitwpu.visionassist.android

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import org.mitwpu.visionassist.android.audio.AmbientMonitor
import org.mitwpu.visionassist.android.audio.ClickTrainAudioSink
import org.mitwpu.visionassist.android.audio.DiagnosticAudioSink
import org.mitwpu.visionassist.android.audio.TeeAudioSink
import org.mitwpu.visionassist.android.audio.TtsAudioSink
import org.mitwpu.visionassist.android.capture.CameraFrameSource
import org.mitwpu.visionassist.android.capture.PitchMonitor
import org.mitwpu.visionassist.android.perception.Accelerator
import org.mitwpu.visionassist.android.perception.ModelStore
import org.mitwpu.visionassist.android.ui.PipelineView
import org.mitwpu.visionassist.android.storage.RunStore
import org.mitwpu.visionassist.android.ui.Shell
import org.mitwpu.visionassist.android.perception.PriorityAcceleratorArbiter
import org.mitwpu.visionassist.android.perception.TfLiteDepthEstimator
import org.mitwpu.visionassist.android.perception.TfLiteGroundSegmenter
import org.mitwpu.visionassist.android.perception.TfLiteObstacleDetector
import org.mitwpu.visionassist.core.NavigationPipeline
import org.mitwpu.visionassist.core.config.CalibrationProfile
import org.mitwpu.visionassist.core.config.CaptureConfig
import org.mitwpu.visionassist.core.config.DepthCalibrator
import org.mitwpu.visionassist.core.config.ModelSelection
import org.mitwpu.visionassist.core.config.Profile
import org.mitwpu.visionassist.core.config.ScheduleRates
import org.mitwpu.visionassist.core.perception.DepthEstimator
import org.mitwpu.visionassist.core.perception.GroundSegmenter
import org.mitwpu.visionassist.core.telemetry.LatencyRecorder
import java.util.concurrent.atomic.AtomicLong
import org.mitwpu.visionassist.core.perception.lastAudit

/**
 * Runs the real pipeline on live camera frames.
 *
 * [ModelCheckActivity] answers "do the models work here" on one photograph.
 * This answers the next question: does the whole loop hold together on a
 * moving stream — capture, the three models through the arbiter, fusion,
 * tracking, risk and cue policy.
 *
 * Audio is deliberately silent. [DiagnosticAudioSink] records what would have
 * sounded; Oboe synthesis and TTS (Module D) are not implemented, and a sink
 * that beeped would invite the conclusion that they were.
 */
class LiveActivity : ComponentActivity() {

    private lateinit var view: PipelineView
    private lateinit var shell: Shell
    private val runs by lazy { RunStore(this) }

    /** When the current run began, for naming it in the history. */
    private var runStartedAt: java.util.Date? = null

    /** True between a start press and the stop that ends that run. */
    private var running = false
    private val diagnostic = DiagnosticAudioSink()
    private val audible by lazy { ClickTrainAudioSink(this, profile.audio) }

    /**
     * Speech alongside the clicks, not instead of them (FR-D8). The click
     * train carries direction and distance every frame; this says the few
     * things a click cannot — "door", "stairs", "uneven ground".
     */
    private val speech by lazy { TtsAudioSink(this) }
    private val sink by lazy { TeeAudioSink(diagnostic, audible, speech) }
    private val arbiter = PriorityAcceleratorArbiter()
    private var source: CameraFrameSource? = null
    private var pipeline: NavigationPipeline? = null
    private var detector: TfLiteObstacleDetector? = null
    private var depth: DepthEstimator? = null
    private var segmenter: GroundSegmenter? = null
    private val store by lazy { CalibrationStore(this) }
    private var calibration: CalibrationProfile = CalibrationProfile.UNCALIBRATED
    private var calibrationState = "not started"
    private var calibrationAttempts = 0

    /** Feeds FR-D4 adaptive gain; the pipeline ignores samples until it exists. */
    private val ambient = AmbientMonitor { db -> pipeline?.onAmbientSample(db) }

    /**
     * Live camera pitch (FR-C8). Ground distances are measured from the
     * horizon, so holding the device a few degrees off the pose it was
     * calibrated at used to read a flat floor as a step.
     */
    private val pitch = PitchMonitor(this) { deg -> pipeline?.onPitchSample(deg) }
    private val frames = AtomicLong()
    private var startedAtNanos = 0L
    @Volatile private var lastFrame: android.graphics.Bitmap? = null

    /**
     * Timestamps of recent frames, for a rolling rate.
     *
     * A lifetime average is dominated by start-up — GPU kernel compilation
     * alone costs about twenty seconds here — and reports a throughput the
     * device left behind long ago. What matters is the rate it sustains.
     */
    private val recentFrameNanos = ArrayDeque<Long>()

    private val profile = Profile(
        name = "handheld-exynos2500",
        models = ModelSelection(
            detectorVariant = "yolov8n-416-fp16-ptq",
            depthVariant = "midas-small-fp32",
            segmenterVariant = "segformer-b0-ade-384x288-fp32",
        ),
        capture = CaptureConfig(stalenessThresholdMillis = DEMO_STALENESS_MS),
        // Detection every frame, because an obstacle that appears between
        // frames is one the user walks into. Depth and segmentation describe
        // the ground, which changes far more slowly than what is standing on
        // it, so they run less often (FR-B4) — on the GPU they are cheap
        // enough that this costs little freshness.
        rates = ScheduleRates(
            detectEveryNthFrame = 1,
            depthEveryNthFrame = 4,
            segmentEveryNthFrame = 8,
        ),
    )

    private val askPermissions = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { granted ->
        if (granted[Manifest.permission.CAMERA] == true) {
            // The microphone is not required to navigate: without it gain
            // stays at its quiet-room default, which is a degradation worth
            // announcing rather than a reason to refuse to start.
            beginRun()
        } else {
            render("camera permission denied — nothing to run\n")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        view = PipelineView(this)
        shell = Shell(
            this, view,
            onStart = ::startRun,
            onStop = ::stopRun,
            onOpenHistory = { shell.showHistory(runs.list()) },
            onOpenRun = ::openSavedRun,
            onBackToStart = { shell.show(Shell.Screen.IDLE) },
        )
        setContentView(shell.root)
        // The screen timing out unbinds the camera and stops the pipeline.
        // A user walking with this needs it running, not asleep, and a demo
        // needs it not to die mid-sentence.
        window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        // Nothing starts here. The camera, the models and the audio track all
        // wait for the start press, so opening the app from the launcher is
        // free and a device with no camera still reaches a usable screen.
    }

    /** Start press: ask for what is needed, then run. */
    private fun startRun() {
        if (running) return
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            beginRun()
        } else {
            askPermissions.launch(
                arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO)
            )
        }
    }

    private fun beginRun() {
        running = true
        runStartedAt = java.util.Date()
        shell.show(Shell.Screen.RUNNING)
        // Spoken, not only shown: the user who most needs this device cannot
        // read the screen that just changed.
        sink.speak("detection started")
        if (pipeline != null) {
            // Models are already built from an earlier run; just re-arm.
            pipeline?.sessionLog?.start(System.nanoTime())
            source?.start(this)
        } else {
            begin()
        }
    }

    /**
     * Stop press: end the run and show what it saw.
     *
     * The camera is unbound but the models are kept. Rebuilding three
     * interpreters costs seconds, and someone who stops to hear the report
     * will usually start again.
     */
    private fun stopRun() {
        if (!running) return
        running = false
        source?.stop()
        val now = System.nanoTime()
        val log = pipeline?.sessionLog
        log?.stop(now)
        sink.silence()
        sink.speak("detection stopped")

        val startedAt = runStartedAt ?: java.util.Date()
        if (log == null) {
            shell.showReport(
                title = RunStore.LABEL_FORMAT.format(startedAt),
                durationMillis = 0L,
                encounters = emptyList(),
                summary = emptyList(),
                savedTo = null,
                live = true,
            )
            return
        }

        // Saved before it is shown, so what is on screen is what was kept.
        val meta = runs.save(log, now, startedAt)
        shell.showReport(
            title = RunStore.LABEL_FORMAT.format(startedAt),
            durationMillis = log.durationMillis(now),
            encounters = log.encounters(),
            summary = log.summary(),
            savedTo = meta?.let { runs.csvPath(it.id) },
            live = true,
        )
        Log.i(TAG, "run report\n${log.report(now)}")
    }

    /** Opens a run recorded earlier, read back from its own record. */
    private fun openSavedRun(id: String) {
        val saved = runs.load(id)
        if (saved == null) {
            shell.showHistory(runs.list())
            return
        }
        val log = org.mitwpu.visionassist.core.telemetry.SessionLog()
        shell.showReport(
            title = RunStore.LABEL_FORMAT.format(saved.meta.startedAt),
            durationMillis = saved.meta.durationMillis,
            encounters = saved.encounters,
            // Re-derived rather than stored: one definition of the summary,
            // in the class that owns what a summary means.
            summary = log.summarise(saved.encounters),
            savedTo = runs.csvPath(id),
            live = false,
        )
    }

    private fun begin() {
        render("starting models…\n")
        Thread({
            val built = runCatching {
                val models = ModelStore(this)
                // Backend per stage, from the sweep on this device rather
                // than one setting for all three (FR-E4). The SM-T510 wanted
                // fp16-on-GPU for all of them; the Exynos 2500 wants three
                // different things, which is the point of FR-B5.
                //
                //   detector   fp16 416 GPU   20 / 27 ms
                //   depth      fp32     GPU   47 / 60 ms
                //   segmenter  ADE fp32 CPU  319 /329 ms
                //
                // The detector needed both levers together. The GPU delegate
                // refuses the fp32 graph whatever its size, so a smaller
                // input only pays on the GPU as fp16; and fp16 on the CPU is
                // far *slower* than fp32, because the weights are
                // dequantised per inference. fp32 640 on CPU was 197 ms, and
                // fp16 416 on GPU is 20 — a tenth of it, for one detection
                // lost on the sample image, at 0.54 confidence and clipped
                // by the frame edge.
                //
                // Segmentation stays on CPU: it is the only stage the GPU is
                // slower at (386 ms), and NNAPI is far worse with a 1515 ms
                // p95. It is now the dominant cost, so FR-B4's reduced rate
                // is what keeps the frame affordable.
                detector = TfLiteObstacleDetector(
                    profile.models.detectorVariant, models.map(YOLO), arbiter,
                    Accelerator.GPU, YOLO_SIDE,
                )
                depth = TfLiteDepthEstimator(
                    profile.models.depthVariant, models.map(MIDAS), arbiter, Accelerator.GPU,
                )
                segmenter = TfLiteGroundSegmenter(
                    profile.models.segmenterVariant, models.map(SEGFORMER), arbiter,
                    Accelerator.CPU, w = SEG_W, h = SEG_H,
                )
            }
            built.onFailure { t ->
                render("model load FAILED\n  ${t::class.java.simpleName}: ${t.message}\n")
                Log.e(TAG, "model load failed", t)
                return@Thread
            }
            built.getOrThrow()

            // Whether a stored fit can be reused is decided once the camera
            // is bound and its FOV is known, not here: adopting a fit now
            // would mean adopting it against the profile's default geometry
            // and never re-checking it against the lens's actual one.
            calibrationState = "waiting for the camera"
            startedAtNanos = System.nanoTime()

            if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                == PackageManager.PERMISSION_GRANTED
            ) ambient.start()
            pitch.start()

            runOnUiThread {
                val src = CameraFrameSource(this, profile.capture) { frame ->
                    // One-shot dump of the first frame. A detector that returns
                    // nothing is either looking at nothing or being fed a
                    // mangled image, and only the pixels distinguish them.
                    if (dumped.compareAndSet(false, true)) dumpFrame(frame)
                    lastFrame = frame.bitmap
                    // Already on the single capture thread, and the pipeline is
                    // not reentrant, so this runs the loop inline. Frames that
                    // arrive meanwhile are dropped by KEEP_ONLY_LATEST.
                    runCatching {
                        val p = pipeline
                        if (p == null) calibrateFrom(frame) else p.onFrame(frame)
                    }.onFailure { Log.w(TAG, "frame failed: ${it::class.java.simpleName}: ${it.message}") }
                    synchronized(recentFrameNanos) {
                        recentFrameNanos.addLast(System.nanoTime())
                        while (recentFrameNanos.size > FPS_WINDOW) recentFrameNanos.removeFirst()
                    }
                    if (frames.incrementAndGet() % REPORT_EVERY == 0L) publish()
                }
                source = src
                src.start(this) {
                    // FOV is only known once a camera is bound, and a fit made
                    // at a different FOV must not be reused.
                    if (pipeline == null) {
                        val fitted = store.load(
                            profile.calibration.cameraHeightMetres,
                            src.horizontalFovDegrees ?: profile.calibration.horizontalFovDegrees,
                        )
                        if (fitted != null) {
                            calibration = fitted
                            calibrationState = "loaded (median error %.0f%%)".format(store.storedError() * 100)
                            buildPipeline()
                        } else {
                            calibrationState = "running — needs a view of the ground"
                        }
                    }
                    render("camera bound; timebase ${src.timebase}; fov ${src.fovSource}\n")
                }
            }
        }, "live-init").apply {
            setUncaughtExceptionHandler { _, t ->
                Log.e(TAG, "live-init died", t)
                render("init failed: ${t::class.java.simpleName}: ${t.message}\n")
            }
            start()
        }
    }

    /** Builds the readout from the pipeline's own telemetry, not a parallel tally. */
    private fun publish() {
        val src = source ?: return
        val p = pipeline
        val t = p?.snapshot()
        val s = diagnostic.snapshot()
        val elapsed = (System.nanoTime() - startedAtNanos) / 1e9
        val stats = p?.lastFrameStats()

        fun ms(stage: LatencyRecorder.Stage): String {
            val p50 = t?.p50(stage) ?: return "—"
            val p95 = t.p95(stage) ?: return "—"
            return "%.0f / %.0f ms".format(p50, p95)
        }

        val lines = buildList {
            if (profile.capture.stalenessThresholdMillis > 300) {
                add("STALENESS" to "relaxed to ${profile.capture.stalenessThresholdMillis}ms, target 300ms — demo only")
            }
            add("calibration" to calibrationState)
            if (p != null) {
                add("" to "scale %.5f  shift %.5f".format(calibration.scale, calibration.shift))
            }
            add("lens fov" to (src.horizontalFovDegrees?.let { "%.1f°".format(it) } ?: "unknown"))
            add("backends" to "det %s · depth %s · seg %s".format(
                detector?.accelerator?.name ?: "—",
                (depth as? TfLiteDepthEstimator)?.accelerator?.name ?: "—",
                (segmenter as? TfLiteGroundSegmenter)?.accelerator?.name ?: "—"))
            // Show why, not just that it is blank: a silent monitor and an
            // unavailable one look identical otherwise.
            add("ambient" to (if (ambient.lastDb.isNaN()) ambient.state
                else "%.0f dB  (${ambient.state})".format(ambient.lastDb)))
            add("pitch" to (if (pitch.pitchDegrees.isNaN()) pitch.source
                else "%+.1f° down  (${pitch.source})".format(pitch.pitchDegrees)))
            add("speech" to speech.status +
                (if (speech.dropped > 0) "  (${speech.dropped} dropped)" else ""))
            // The output buffer is a term in glass-to-audio, and underruns are
            // what a short one costs. Both are shown because a buffer sized
            // for latency has to be answerable for the glitches it risks.
            add("cue out" to audible.status +
                (audible.underruns.let {
                    when {
                        it < 0 -> "  (underruns unreported)"
                        it == 0 -> ""
                        else -> "  ($it UNDERRUNS)"
                    }
                }))
            if (s.spoken.isNotEmpty()) add("spoken" to s.spoken.joinToString(" · "))
            add("frames" to "%d at %.2f fps".format(src.delivered.get(), rollingFps()))
            // The two sources answer different questions and fail
            // differently, so a combined count hides which one is wrong.
            add("yolo" to "${detector?.lastRaw?.size ?: 0} raw: ${detector?.lastRaw?.take(3)?.joinToString(" ") ?: ""}")
            add("segmenter" to "${(segmenter as? TfLiteGroundSegmenter)?.hazards()?.size ?: 0} hazards")
            lastAudit.take(4).forEach { a ->
                add("" to "%-12s %4.1f%% m=%.1f  %s".format(
                    a.label.take(12), a.coverage * 100, a.margin, a.verdict))
            }
            add("fused" to "${stats?.detections ?: 0} detections")
            add("obstacles" to "${stats?.obstacles ?: 0}")
            add("depth / mask" to "${if (stats?.hadDepth == true) "fresh" else "stale"} / ${if (stats?.hadMask == true) "fresh" else "stale"}")
            // The ground is an obstacle source no detector covers, so it gets
            // its own line rather than being inferred from the cue list.
            p?.lastGround()?.let { g ->
                val surface = when {
                    g.isBlocked -> "blocked (%.0f%% walkable)".format(g.walkableFraction * 100)
                    g.isRough -> "uneven (roughness %.2f)".format(g.roughness)
                    else -> "clear (%.0f%% walkable)".format(g.walkableFraction * 100)
                }
                add("ground" to surface)
                if (g.hazard != org.mitwpu.visionassist.core.domain.HazardKind.NONE) {
                    add("" to "%s at %.1f m".format(g.hazard.name.lowercase().replace('_', ' '), g.distanceMetres))
                }
                // A step that was considered and thrown out is worth showing:
                // silence here looks the same as flat ground, and the two
                // call for different responses from whoever holds the device.
                g.rejected?.let { add("" to "no step: $it") }
            }
            add("detect" to ms(LatencyRecorder.Stage.DETECT))
            add("depth / segment" to "${ms(LatencyRecorder.Stage.DEPTH)}  ·  ${ms(LatencyRecorder.Stage.SEGMENT)}")
            // The stages that are not inference. These were recorded all
            // along and never shown, which is why the gap between the models'
            // cost and the frame time had no attribution.
            add("capture / fuse" to "${ms(LatencyRecorder.Stage.CAPTURE)}  ·  ${ms(LatencyRecorder.Stage.FUSE)}")
            add("audio" to ms(LatencyRecorder.Stage.AUDIO))
            add("glass->audio" to ms(LatencyRecorder.Stage.GLASS_TO_AUDIO))
            for (c in s.cues) {
                // Closing speed is what separates a parked car from one
                // arriving, and it is the whole point of tracking.
                val o = p?.lastScoredObstacles()?.firstOrNull { it.trackId == c.trackId }
                val closing = o?.approachRate?.takeIf { it < -0.1f }
                    ?.let { "  closing %.1f m/s".format(-it) } ?: ""
                add(c.priority.name.lowercase() to "%s %+.0f°  %.1f Hz%s".format(
                    o?.cls?.name?.lowercase() ?: "", c.azimuthDegrees, c.repetitionRate, closing))
            }
        }

        val banner = when {
            p == null -> "CALIBRATING — point the camera at the ground ahead"
            s.cues.isNotEmpty() -> "${s.cues.size} cue${if (s.cues.size == 1) "" else "s"} sounding"
            else -> "running — ${profile.name}"
        }

        view.show(
            PipelineView.State(
                frame = lastFrame,
                detections = detector?.lastDetections ?: emptyList(),
                obstacles = p?.lastScoredObstacles() ?: emptyList(),
                cues = s.cues,
                lines = lines,
                banner = banner,
                bannerBad = p == null,
                lastSpoken = s.spoken.lastOrNull(),
            )
        )
        // Logging is not free: twenty formatted lines per frame at four
        // frames a second is eighty string builds and eighty writes a second,
        // taken straight out of the frame budget. The screen stays current;
        // logcat gets a snapshot occasionally.
        if (frames.get() % LOG_EVERY == 0L) {
            lines.forEach { (k, v) -> Log.i(TAG, "%-14s %s".format(k, v)) }
        }
    }

    /** Rebuilds the loop around the current [calibration]. */
    private fun buildPipeline() {
        pipeline = NavigationPipeline(
            profile = profile.copy(calibration = calibration),
            detector = detector!!,
            depthEstimator = depth!!,
            segmenter = segmenter!!,
            audioSink = sink,
        )
        // The pipeline does not exist until a calibration lands, which is
        // after the start press, so the run's record opens here rather than
        // at the press. A rebuild mid-run (a refit) also lands here, and it
        // deliberately restarts the log: distances recorded against the old
        // plane are not comparable with the ones that follow.
        if (running) pipeline?.sessionLog?.start(System.nanoTime())
    }

    /**
     * The calibration routine (FR-F5).
     *
     * Runs depth and segmentation directly rather than through the pipeline,
     * because the pipeline schedules them at reduced rates and does not expose
     * their output. Until a fit lands no frame reaches the loop at all, which
     * is deliberate: cueing from uncalibrated depth would mean speaking
     * distances that are not distances.
     */
    private fun calibrateFrom(frame: org.mitwpu.visionassist.android.perception.BitmapFrame) {
        val d = depth ?: return
        val g = segmenter ?: return
        calibrationAttempts++

        // Prefer the lens's reported geometry over the profile's default:
        // a fitted scale is only as good as the focal length behind it.
        val fov = source?.horizontalFovDegrees ?: profile.calibration.horizontalFovDegrees

        val result = DepthCalibrator.calibrate(
            depth = d.estimate(frame),
            walkable = g.segment(frame),
            cameraHeightMetres = profile.calibration.cameraHeightMetres,
            horizontalFovDegrees = fov,
            sourceAspect = frame.width.toFloat() / frame.height,
            // The measured pitch, not the mount constant: the fit and the
            // analysis have to share a horizon or the residual between them
            // is just the difference in their assumptions.
            pitchDegrees = pitch.pitchDegrees.takeUnless { it.isNaN() } ?: MOUNT_PITCH_DEGREES,
        )

        if (result.usable) {
            calibration = result.profile
            store.save(result.profile, result.medianRelativeError)
            calibrationState = "fitted from %d ground samples, median error %.0f%%".format(
                result.samples, result.medianRelativeError * 100,
            )
            buildPipeline()
            Log.i(TAG, "calibrated: scale=${result.profile.scale} shift=${result.profile.shift}")
        } else {
            calibrationState = "attempt $calibrationAttempts: ${result.reason}"
            Log.i(TAG, "calibration rejected: ${result.reason} (${result.samples} samples)")
        }
        publish()
    }

    private val dumped = java.util.concurrent.atomic.AtomicBoolean(false)

    /** Writes one captured frame where `adb pull` can reach it. */
    private fun dumpFrame(frame: org.mitwpu.visionassist.android.perception.BitmapFrame) {
        runCatching {
            val out = java.io.File(getExternalFilesDir(null), "frame0.png")
            java.io.FileOutputStream(out).use {
                frame.bitmap.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, it)
            }
            Log.i(TAG, "dumped first frame ${frame.bitmap.width}x${frame.bitmap.height} to $out")
        }.onFailure { Log.w(TAG, "frame dump failed: ${it.message}") }
    }

    /** Frames per second over the last [FPS_WINDOW] frames, not since launch. */
    private fun rollingFps(): Double = synchronized(recentFrameNanos) {
        if (recentFrameNanos.size < 2) return 0.0
        val span = (recentFrameNanos.last() - recentFrameNanos.first()) / 1e9
        if (span <= 0.0) 0.0 else (recentFrameNanos.size - 1) / span
    }

    private fun render(text: String) = runOnUiThread {
        view.show(PipelineView.State(banner = text.trim(), bannerBad = text.contains("FAILED", true) ||
            text.contains("denied", true) || text.contains("failed", true)))
    }

    /**
     * Back steps through the app rather than out of it.
     *
     * The default would close the activity from any screen, so a user who
     * opened the history to check a run would be thrown out of the app
     * instead of returned to the start screen. From a running detection it
     * stops the run, which is the same thing the stop bar does: leaving the
     * camera and the audio track alive behind a dismissed screen is worse.
     */
    @Deprecated("Fine for minSdk 29; the predictive-back API lands later.")
    override fun onBackPressed() {
        when (shell.current) {
            Shell.Screen.RUNNING -> stopRun()
            Shell.Screen.REPORT, Shell.Screen.HISTORY -> shell.show(Shell.Screen.IDLE)
            Shell.Screen.IDLE -> @Suppress("DEPRECATION") super.onBackPressed()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        source?.stop()
        ambient.stop()
        pitch.stop()
        runCatching { sink.close() }
    }

    private companion object {
        const val TAG = "LivePipeline"
        /**
         * Frames between screen updates.
         *
         * The readout redraws the camera frame, the boxes and the whole panel,
         * and at one update per frame that cost is inside the loop it is
         * reporting on. Two keeps it legible while halving the overhead.
         */
        const val REPORT_EVERY = 2L

        /** Frames between logcat snapshots of the same readout. */
        const val LOG_EVERY = 20L
        const val FPS_WINDOW = 15

        /**
         * Downward tilt of the camera. Zero assumes the frame is held
         * vertically; a real spectacle mount will not be, and the value
         * belongs in the profile once the mount exists (C-5).
         */
        const val MOUNT_PITCH_DEGREES = 0f

        /**
         * Staleness budget for this profile, in milliseconds.
         *
         * The real target is 300ms: beyond that a depth map describes a world
         * the user has already walked into, which is exactly the hazard the
         * threshold exists to prevent. On emulator CPU with no delegate,
         * depth measures 0.9-2.3s, so at 300ms fusion never once received a
         * depth map and every obstacle was rejected on a NaN distance.
         *
         * Measured on a Galaxy Tab A (SM-T510): detection 1.06s and depth
         * 1.24s on CPU, so at 300ms fusion would never receive a depth map
         * and every obstacle would be rejected on a NaN distance. This value
         * is matched to that hardware so the loop can be demonstrated end to
         * end. It is not a defensible walking-speed setting, and the profile
         * is named demo to say so. The fix is a faster detector, not a wider
         * budget.
         */
        const val DEMO_STALENESS_MS = 5_000L
        const val YOLO = "yolov8n_416_fp16-ptq.tflite"

        /** Square input edge [YOLO] was exported for. */
        const val YOLO_SIDE = 416
        const val MIDAS = "midas_small_fp32.tflite"
        const val SEGFORMER = "segformer_b0_ade_384x288_fp32.tflite"

        /** Mask size [SEGFORMER] was exported for. */
        const val SEG_W = 384
        const val SEG_H = 288
    }
}
