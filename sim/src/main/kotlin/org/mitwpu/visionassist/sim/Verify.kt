package org.mitwpu.visionassist.sim

import org.mitwpu.visionassist.core.config.AudioConfig
import org.mitwpu.visionassist.core.config.CalibrationProfile
import org.mitwpu.visionassist.core.config.DepthCalibrator
import org.mitwpu.visionassist.core.domain.DepthMap
import org.mitwpu.visionassist.core.domain.WalkableMask
import org.mitwpu.visionassist.core.config.FusionConfig
import org.mitwpu.visionassist.core.domain.CaptureTime
import org.mitwpu.visionassist.core.domain.CuePriority
import org.mitwpu.visionassist.core.domain.DepthConfidence
import org.mitwpu.visionassist.core.domain.FaultKind
import org.mitwpu.visionassist.core.domain.HazardKind
import org.mitwpu.visionassist.core.domain.Obstacle
import org.mitwpu.visionassist.core.domain.ObstacleClass
import org.mitwpu.visionassist.core.fusion.FusionEngine
import org.mitwpu.visionassist.core.fusion.GroundAnalyser
import org.mitwpu.visionassist.core.fusion.RiskModel
import org.mitwpu.visionassist.core.scheduler.MultiRateScheduler
import org.mitwpu.visionassist.core.audio.CueSynth
import org.mitwpu.visionassist.core.audio.CuePolicy
import org.mitwpu.visionassist.core.audio.PathReporter
import org.mitwpu.visionassist.core.perception.hazardsFromLabels
import org.mitwpu.visionassist.core.perception.lastAudit
import org.mitwpu.visionassist.core.telemetry.SessionLog
import org.mitwpu.visionassist.core.audio.GainController
import org.mitwpu.visionassist.core.config.CaptureConfig
import org.mitwpu.visionassist.core.config.ScheduleRates
import org.mitwpu.visionassist.core.telemetry.LatencyRecorder
import kotlin.math.abs

/**
 * Scripted scenario checks against synthetic input (SRS 6.1).
 *
 * These are the requirements that can honestly be verified without hardware:
 * geometry, ranking, suppression, and the audio *decisions*. Anything needing a
 * real detector, a calibrated SPL meter, or a human listener is out of reach
 * here and is left to on-device and user-study verification.
 *
 * Run:  java -cp <classes> org.mitwpu.visionassist.sim.VerifyKt
 */

private var failures = 0

private fun check(name: String, requirement: String, body: () -> Unit) {
    try {
        body()
        println("  PASS  ${requirement.padEnd(10)} $name")
    } catch (e: AssertionError) {
        failures++
        println("  FAIL  ${requirement.padEnd(10)} $name — ${e.message}")
    }
}

private fun assertThat(condition: Boolean, message: () -> String) {
    if (!condition) throw AssertionError(message())
}

/** Drives the fusion engine to steady state at a fixed scene time. */
private fun fuseSteadyState(
    scene: Scene,
    tSeconds: Float,
    cfg: FusionConfig = FusionConfig(),
    frames: Int = 8,
): List<Obstacle> {
    val engine = FusionEngine(
        cfg,
        CalibrationProfile(1.0f, 0.0f, 1.55f, 70.0f),
    )
    var result = emptyList<Obstacle>()
    for (i in 0 until frames) {
        result = engine.fuse(
            scene.detectionsAt(tSeconds),
            scene.depthAt(tSeconds),
            scene.walkableAt(tSeconds),
            CaptureTime(i * 100_000_000L),
        )
    }
    return result
}


/**
 * Builds a depth map and walkable mask for a flat ground plane seen by a
 * camera with the given geometry, where inverse depth follows a known
 * [trueScale] and [trueShift]. The calibrator should recover both.
 */
private fun groundPlaneScene(
    trueScale: Float,
    trueShift: Float,
    heightM: Float = 1.55f,
    hFovDeg: Float = 70f,
    aspect: Float = 0.75f,
    w: Int = 256,
    h: Int = 256,
    walkableFrom: Float = 0.55f,
): Pair<DepthMap, WalkableMask> {
    val halfH = kotlin.math.tan(Math.toRadians(hFovDeg / 2.0)).toFloat()
    val focalNorm = 0.5f / (halfH / aspect)

    val inv = FloatArray(w * h)
    val walk = BooleanArray(w * h)
    for (y in 0 until h) {
        val v = (y + 0.5f) / h
        val dv = v - 0.5f
        for (x in 0 until w) {
            val i = y * w + x
            if (dv <= 0.02f) { inv[i] = 0f; continue }
            val z = heightM * focalNorm / dv
            // Invert the affine model so the fit has something exact to find.
            inv[i] = ((1f / z) - trueShift) / trueScale
            walk[i] = v >= walkableFrom
        }
    }
    return DepthMap(w, h, inv) to WalkableMask(w, h, walk)
}


/** Renders [seconds] of one voice and counts click onsets from the envelope. */
private fun clicksPerSecond(v: CueSynth.Voice, cfg: AudioConfig, seconds: Float = 3f): Float {
    val synth = CueSynth(cfg)
    val total = (CueSynth.SAMPLE_RATE * seconds).toInt()
    val block = FloatArray(1024 * 2)
    val env = ArrayList<Float>()
    var done = 0
    while (done < total) {
        synth.fill(block, listOf(v))
        var i = 0
        while (i < block.size) {
            env.add(maxOf(abs(block[i]), abs(block[i + 1])))
            i += 2
        }
        done += block.size / 2
    }
    val peak = env.max()
    if (peak <= 0f) return 0f
    // A click is a 2 kHz burst, so it crosses any absolute threshold many
    // times; count envelope onsets with a refractory gap instead.
    val thr = 0.3f * peak
    val refractory = (CueSynth.SAMPLE_RATE * 0.02f).toInt()
    var count = 0
    var last = -refractory
    var prev = 0f
    for (i in env.indices) {
        if (prev < thr && env[i] >= thr && i - last > refractory) { count++; last = i }
        prev = env[i]
    }
    return count / seconds
}


/**
 * A ground plane seen by a calibrated camera, optionally deformed.
 *
 * [dropAt] places a discontinuity at that fraction of image height, where
 * ground beyond it sits [dropFactor] times further away than the flat plane
 * would put it — above 1 it has fallen away, below 1 it has risen.
 * [jitter] perturbs every sample, standing in for broken paving.
 */
/** A 512x384 label map, the shape the ADE20K segmenter actually produces. */
private fun maskOf(
    vararg rects: Triple<Int, IntArray, Float>,
    w: Int = 512,
    h: Int = 384,
): Pair<ByteArray, FloatArray> {
    val labels = ByteArray(w * h)          // 0 = "wall", a non-hazard
    val margins = FloatArray(w * h) { 1.5f }
    for ((label, box, _) in rects) {
        val (x0, y0, x1, y1) = listOf(box[0], box[1], box[2], box[3])
        for (y in y0 until y1) for (x in x0 until x1) labels[y * w + x] = label.toByte()
    }
    return labels to margins
}

/** Rectangle in fractions of the mask, as pixel bounds. */
private fun rect(fx0: Float, fy0: Float, fx1: Float, fy1: Float, w: Int = 512, h: Int = 384) =
    intArrayOf((fx0 * w).toInt(), (fy0 * h).toInt(), (fx1 * w).toInt(), (fy1 * h).toInt())

private const val DOOR_LABEL = 14          // ADE20K index of "door"

private fun groundScene(
    cal: CalibrationProfile,
    aspect: Float = 0.75f,
    w: Int = 192,
    h: Int = 192,
    dropAt: Float? = null,
    dropFactor: Float = 1f,
    jitter: Float = 0f,
    seed: Int = 7,
): Pair<DepthMap, WalkableMask> {
    val halfH = kotlin.math.tan(Math.toRadians(cal.horizontalFovDegrees / 2.0)).toFloat()
    val focalNorm = 0.5f / (halfH / aspect)
    val rnd = java.util.Random(seed.toLong())
    val inv = FloatArray(w * h)
    val walk = BooleanArray(w * h)
    for (y in 0 until h) {
        val v = (y + 0.5f) / h
        val dv = v - 0.5f
        for (x in 0 until w) {
            val i = y * w + x
            if (dv <= 0.02f) continue
            var z = cal.cameraHeightMetres * focalNorm / dv
            // Rows above the drop row are beyond the discontinuity.
            if (dropAt != null && v < dropAt) z *= dropFactor
            if (jitter > 0f) z *= (1f + jitter * (rnd.nextFloat() * 2f - 1f))
            // Invert the calibration so the analyser measures what we built.
            inv[i] = ((1f / z) - cal.shift) / cal.scale
            walk[i] = true
        }
    }
    return DepthMap(w, h, inv) to WalkableMask(w, h, walk)
}

private val flatCal = CalibrationProfile(
    scale = 0.004f, shift = 0.02f, cameraHeightMetres = 1.55f, horizontalFovDegrees = 70f,
)

fun main() {
    println("Vision Assist v2 — scenario verification (synthetic input)\n")


    check("recovers a known depth scale from the ground plane", "FR-F5") {
        val (depth, mask) = groundPlaneScene(trueScale = 0.004f, trueShift = 0.02f)
        val r = DepthCalibrator.calibrate(
            depth = depth, walkable = mask,
            cameraHeightMetres = 1.55f, horizontalFovDegrees = 70f, sourceAspect = 0.75f,
        )
        assertThat(r.usable) { "fit rejected: ${r.reason}" }
        assertThat(abs(r.profile.scale - 0.004f) / 0.004f < 0.02f) {
            "scale ${r.profile.scale} != 0.004"
        }
        assertThat(abs(r.profile.shift - 0.02f) < 1e-3f) { "shift ${r.profile.shift} != 0.02" }
    }

    check("calibrated distance within 20% over 1-5 m", "NFR-A3") {
        val (depth, mask) = groundPlaneScene(trueScale = 0.004f, trueShift = 0.02f)
        val r = DepthCalibrator.calibrate(
            depth = depth, walkable = mask,
            cameraHeightMetres = 1.55f, horizontalFovDegrees = 70f, sourceAspect = 0.75f,
        )
        // Round-trip a set of true distances through the fitted profile.
        for (trueZ in listOf(1f, 2f, 3f, 4f, 5f)) {
            val measuredInv = ((1f / trueZ) - 0.02f) / 0.004f
            val got = r.profile.toMetres(measuredInv)
            assertThat(abs(got - trueZ) / trueZ <= 0.20f) { "at ${trueZ}m got ${got}m" }
        }
    }

    check("refuses a fit with too little ground", "FR-F5") {
        val (depth, mask) = groundPlaneScene(0.004f, 0.02f, walkableFrom = 0.999f)
        val r = DepthCalibrator.calibrate(
            depth = depth, walkable = mask,
            cameraHeightMetres = 1.55f, horizontalFovDegrees = 70f, sourceAspect = 0.75f,
        )
        assertThat(!r.usable) { "accepted a fit from ${r.samples} samples" }
    }

    check("refuses a non-physical fit on inverted depth", "FR-F5") {
        val (depth, mask) = groundPlaneScene(0.004f, 0.02f)
        // Negate inverse depth: farther now reads as nearer.
        val flipped = DepthMap(depth.width, depth.height, FloatArray(depth.inverseDepth.size) { -depth.inverseDepth[it] })
        val r = DepthCalibrator.calibrate(
            depth = flipped, walkable = mask,
            cameraHeightMetres = 1.55f, horizontalFovDegrees = 70f, sourceAspect = 0.75f,
        )
        assertThat(!r.usable) { "accepted an inverted depth map" }
    }


    check("rendered click rate matches the cue rate", "FR-D2") {
        val cfg = AudioConfig()
        for (rate in listOf(2f, 5f, 9f)) {
            val got = clicksPerSecond(
                CueSynth.Voice(trackId = 1L, rateHz = rate, pan = 0f, amplitude = 0.5f), cfg,
            )
            assertThat(abs(got - rate) <= 0.5f) { "asked ${rate} Hz, rendered ${got} Hz" }
        }
    }

    check("azimuth is audible as left-right balance", "FR-D3") {
        val cfg = AudioConfig()
        val synth = CueSynth(cfg)
        fun peaks(pan: Float): Pair<Float, Float> {
            val s2 = CueSynth(cfg)
            val buf = FloatArray(4096 * 2)
            var l = 0f; var r = 0f
            repeat(12) {
                s2.fill(buf, listOf(CueSynth.Voice(1L, 6f, pan, 0.5f)))
                var i = 0
                while (i < buf.size) {
                    l = maxOf(l, abs(buf[i])); r = maxOf(r, abs(buf[i + 1])); i += 2
                }
            }
            return l to r
        }
        val (ll, lr) = peaks(-1f)
        val (rl, rr) = peaks(+1f)
        assertThat(ll > lr * 2f) { "hard left gave L=$ll R=$lr" }
        assertThat(rr > rl * 2f) { "hard right gave L=$rl R=$rr" }
        val (cl, cr) = peaks(0f)
        assertThat(abs(cl - cr) < 0.05f * maxOf(cl, cr) + 1e-6f) { "centre gave L=$cl R=$cr" }
        synth.hashCode()
    }

    check("digital gain never exceeds the configured ceiling", "NFR-S1") {
        val cfg = AudioConfig(maxOutputDbSpl = 85f)
        val synth = CueSynth(cfg)
        val atCeiling = synth.dbToAmplitude(85f)
        // Asking for more than the ceiling must not produce more output.
        assertThat(synth.dbToAmplitude(120f) <= atCeiling + 1e-6f) { "120 dB exceeded the 85 dB ceiling" }
        assertThat(atCeiling <= CueSynth.CLAMP) { "ceiling amplitude ${atCeiling} above clamp" }
        // Monotonic, so quieter requests really are quieter.
        assertThat(synth.dbToAmplitude(50f) < synth.dbToAmplitude(70f)) { "gain not monotonic in dB" }
    }


    check("a door is judged by its shape in the room, not in the mask", "FR-B8") {
        // The mask is a fixed 512x384 landscape and the camera frame is
        // portrait, so the encoder squashes the picture vertically by about
        // 1.8x. This door measures WIDER than tall in mask pixels and is
        // comfortably taller than wide in the room — which is the door the
        // device was refusing to announce.
        val (labels, margins) = maskOf(Triple(DOOR_LABEL, rect(0.30f, 0.30f, 0.70f, 0.66f), 1.5f))

        val portrait = hazardsFromLabels(labels, margins, 512, 384, sourceAspect = 480f / 640f)
        assertThat(portrait.any { it.cls == ObstacleClass.DOOR }) {
            "a real door seen from a portrait frame was rejected: ${lastAudit.take(3)}"
        }

        // Told the frame was the mask's own shape, the same pixels are not a
        // door — which is exactly the mistake the correction removes.
        val unstretched = hazardsFromLabels(labels, margins, 512, 384, sourceAspect = 512f / 384f)
        assertThat(unstretched.none { it.cls == ObstacleClass.DOOR }) {
            "without the aspect correction this should read as wider than tall"
        }
    }

    check("something wide wearing the door label is still rejected", "FR-B8") {
        val (labels, margins) = maskOf(Triple(DOOR_LABEL, rect(0.15f, 0.44f, 0.85f, 0.56f), 1.5f))
        val out = hazardsFromLabels(labels, margins, 512, 384, sourceAspect = 480f / 640f)
        assertThat(out.none { it.cls == ObstacleClass.DOOR }) {
            "a letterbox-shaped region was accepted as a door"
        }
    }

    check("door pixels scattered over the frame are not one big door", "FR-B8") {
        // Label noise spread around, totalling well over the size threshold
        // but forming no single region that reaches it. Accumulating a box
        // over the whole class used to turn this into one frame-sized door.
        val w = 512
        val h = 384
        val labels = ByteArray(w * h)
        val margins = FloatArray(w * h) { 1.5f }
        val rnd = java.util.Random(11)
        repeat(12) {
            val x0 = rnd.nextInt(w - 40)
            val y0 = rnd.nextInt(h - 40)
            for (y in y0 until y0 + 36) for (x in x0 until x0 + 36) labels[y * w + x] = DOOR_LABEL.toByte()
        }
        val out = hazardsFromLabels(labels, margins, w, h, sourceAspect = 480f / 640f)
        assertThat(out.none { it.cls == ObstacleClass.DOOR }) {
            "scattered label noise was accepted as a door"
        }
    }

    check("two doors are two doors, not one box spanning both", "FR-B8") {
        val (labels, margins) = maskOf(
            Triple(DOOR_LABEL, rect(0.06f, 0.28f, 0.30f, 0.70f), 1.5f),
            Triple(DOOR_LABEL, rect(0.68f, 0.28f, 0.92f, 0.70f), 1.5f),
        )
        val doors = hazardsFromLabels(labels, margins, 512, 384, sourceAspect = 480f / 640f)
            .filter { it.cls == ObstacleClass.DOOR }
        assertThat(doors.size == 2) { "expected 2 doors, got ${doors.size}" }
        // Separate boxes, so each cue points at its own doorway rather than
        // at the wall between them.
        val (a, b) = doors.sortedBy { it.box.left }
        assertThat(a.box.right < b.box.left) {
            "door boxes overlap: ${a.box} and ${b.box}"
        }
    }

    check("people and traffic are announced with direction and range", "FR-D8") {
        fun spoken(cls: ObstacleClass, az: Float, dist: Float, closing: Float = 0f): String? {
            val o = Obstacle(
                trackId = 1, cls = cls, distanceMetres = dist,
                depthConfidence = DepthConfidence.HIGH, azimuthDegrees = az,
                approachRate = closing, hazard = HazardKind.NONE, risk = 0.5f,
                firstSeen = CaptureTime(0), ageFrames = 10,
            )
            return CuePolicy(AudioConfig(), FusionConfig())
                .cuesFor(listOf(o), 45f).single().spokenLabel
        }

        val left = spoken(ObstacleClass.PERSON, -40f, 3.2f)
        assertThat(left == "person on your left, 3 metres") { "got: $left" }

        val ahead = spoken(ObstacleClass.PERSON, 5f, 1.4f)
        assertThat(ahead == "person ahead, 1 metre") { "singular metre expected, got: $ahead" }

        val right = spoken(ObstacleClass.VEHICLE, 30f, 6.0f)
        assertThat(right == "vehicle on your right, 6 metres") { "got: $right" }

        // A closing vehicle sets a deadline, not a distance.
        val closing = spoken(ObstacleClass.VEHICLE, 0f, 4f, closing = -8f)
        assertThat(closing != null && closing.startsWith("vehicle approaching")) {
            "a closing vehicle should be called approaching, got: $closing"
        }

        val bike = spoken(ObstacleClass.BICYCLE, -20f, 5f)
        assertThat(bike == "bike on your left, 5 metres") { "got: $bike" }
    }

    check("a run is written down and can be reported", "FR-E5") {
        val log = SessionLog()
        // Nothing is kept before the run starts.
        log.record("person", "person ahead, 2 metres", 2f, 0f, 0L)
        assertThat(log.encounters().isEmpty()) { "recorded before start" }

        log.start(0L)
        log.record("person", "person ahead, 2 metres", 2f, 0f, 1_000_000_000L)
        log.record("person", "person on your left, 4 metres", 4f, -30f, 5_000_000_000L)
        log.record("door", "door on your right, 3 metres", 3f, 25f, 9_000_000_000L)
        log.stop(10_000_000_000L)

        // ...nor after it stops.
        log.record("vehicle", "vehicle ahead, 1 metre", 1f, 0f, 11_000_000_000L)
        assertThat(log.encounters().size == 3) { "expected 3 encounters, got ${log.encounters().size}" }

        val first = log.encounters().first()
        assertThat(first.atMillis == 1000L) { "time should be relative to start, got ${first.atMillis}" }

        val tally = log.summary()
        assertThat(tally.first().subject == "person" && tally.first().count == 2) {
            "commonest subject should be person x2, got $tally"
        }
        assertThat(tally.first().nearestMetres == 2f) {
            "nearest approach should be 2 m, got ${tally.first().nearestMetres}"
        }

        val text = log.report(10_000_000_000L)
        assertThat(text.contains("person") && text.contains("door") && text.contains("10 s")) {
            "report is missing its content:\n$text"
        }
        assertThat(log.durationMillis(10_000_000_000L) == 10_000L) {
            "duration wrong: ${log.durationMillis(10_000_000_000L)}"
        }
    }

    check("the walkable share of the path is spoken, with its percentage", "FR-D8") {
        val r = PathReporter(AudioConfig())
        val clear = r.update(0.88f, 4000, 45f, 0L)
        assertThat(clear != null && clear.contains("clear") && clear.contains("90 percent")) {
            "expected a clear path with a rounded percentage, got $clear"
        }
        // Unchanged state says nothing: at 5 fps this would be constant talk.
        assertThat(r.update(0.87f, 4000, 45f, 4_000_000_000L) == null) {
            "repeated an unchanged path state"
        }
        val blocked = r.update(0.10f, 4000, 45f, 20_000_000_000L)
        assertThat(blocked != null && blocked.contains("blocked")) {
            "a blocked path was not announced, got $blocked"
        }
    }

    check("a path hovering on a threshold does not chatter", "FR-D8") {
        val r = PathReporter(AudioConfig())
        var t = 0L
        assertThat(r.update(0.72f, 4000, 45f, t) != null) { "first reading should speak" }
        // 0.69 is below the 0.70 entry threshold but inside the exit band, so
        // the state must hold rather than flip back and forth.
        var spoke = 0
        repeat(10) {
            t += 5_000_000_000L
            if (r.update(if (it % 2 == 0) 0.69f else 0.71f, 4000, 45f, t) != null) spoke++
        }
        assertThat(spoke == 0) { "hysteresis failed: announced $spoke times across a 0.69/0.71 wobble" }
    }

    check("too little ground to judge says nothing", "FR-D8") {
        val r = PathReporter(AudioConfig())
        assertThat(r.update(0f, 3, 45f, 0L) == null) { "spoke from 3 ground samples" }
        // ...and the next real reading is not swallowed as "no change".
        assertThat(r.update(0.9f, 4000, 45f, 10_000_000_000L) != null) {
            "a real reading after an unknown one was not announced"
        }
    }

    check("the walkable announcement obeys the noise gate", "FR-D6") {
        val r = PathReporter(AudioConfig(speechSuppressionDbSpl = 72f))
        assertThat(r.update(0.9f, 4000, 85f, 0L) == null) { "spoke at 85 dB ambient" }
    }

    check("flat ground reports no step", "FR-C8") {
        val (d, m) = groundScene(flatCal)
        val r = GroundAnalyser(flatCal).analyse(d, m, sourceAspect = 0.75f)
        assertThat(r.hazard == HazardKind.NONE) { "flat ground read as ${r.hazard}" }
        assertThat(!r.isRough) { "flat ground read as rough (${r.roughness})" }
    }

    check("a camera tilted off its calibration is not read as a step", "FR-C8") {
        // The scene is flat and built for a level camera; the analyser is
        // told the camera is pitched 6 degrees, as it would be the moment a
        // handheld or head-worn device moves off the pose it was calibrated
        // at. Expected ground depth goes as 1/dv, so the mismatch biases
        // every row's residual the same way and the run-length test used to
        // find an arbitrarily long run of one sign — a confident step down a
        // corridor that is flat. This is the false positive seen on device.
        val (d, m) = groundScene(flatCal)
        val r = GroundAnalyser(flatCal).analyse(d, m, sourceAspect = 0.75f, pitchDegrees = 6f)
        assertThat(r.hazard == HazardKind.NONE) {
            "a flat floor seen from a tilted camera read as ${r.hazard}"
        }
        assertThat(r.rejected != null) { "rejected silently; the reason should name the plane" }
    }

    check("a step with no flat ground in front of it is not believed", "FR-C8") {
        // The drop begins at the user's feet, so there is no intact surface
        // for it to be a departure from. That is the signature of a bad plane
        // rather than an edge, and reporting "step down" would send someone
        // changing their gait for a measurement artefact.
        val (d, m) = groundScene(flatCal, dropAt = 0.995f, dropFactor = 1.45f)
        val r = GroundAnalyser(flatCal).analyse(d, m, sourceAspect = 0.75f)
        assertThat(r.hazard == HazardKind.NONE) { "believed a step with no floor before it: ${r.hazard}" }
        assertThat(r.rejected != null) { "rejected silently; the reason should name the missing floor" }
    }

    check("a drop in the floor reads as a step down", "FR-C8") {
        // Ground beyond 60% of frame height sits 45% further away than flat.
        val (d, m) = groundScene(flatCal, dropAt = 0.75f, dropFactor = 1.45f)
        val r = GroundAnalyser(flatCal).analyse(d, m, sourceAspect = 0.75f)
        assertThat(r.hazard == HazardKind.STEP_DOWN || r.hazard == HazardKind.DESCENDING_STAIRS) {
            "expected a step down, got ${r.hazard}"
        }
        assertThat(r.distanceMetres.isFinite() && r.distanceMetres in 0.5f..8f) {
            "implausible hazard distance ${r.distanceMetres}"
        }
    }

    check("a rise in the floor reads as a step up", "FR-C8") {
        val (d, m) = groundScene(flatCal, dropAt = 0.75f, dropFactor = 0.68f)
        val r = GroundAnalyser(flatCal).analyse(d, m, sourceAspect = 0.75f)
        assertThat(r.hazard == HazardKind.STEP_UP) { "expected a step up, got ${r.hazard}" }
    }

    check("broken paving reads as rough, not as a step", "FR-C8") {
        val (d, m) = groundScene(flatCal, jitter = 0.30f)
        val r = GroundAnalyser(flatCal).analyse(d, m, sourceAspect = 0.75f)
        assertThat(r.isRough) { "uneven ground not flagged (roughness ${r.roughness})" }
        // Noise must not masquerade as a single confident edge.
        assertThat(r.hazard == HazardKind.NONE) { "noise reported as ${r.hazard}" }
    }

    check("a blocked path is distinguished from a rough one", "FR-C8") {
        val (d, full) = groundScene(flatCal)
        // Only a quarter of the corridor is walkable.
        val sparse = WalkableMask(full.width, full.height, BooleanArray(full.walkable.size) {
            full.walkable[it] && (it % 4 == 0)
        })
        val r = GroundAnalyser(flatCal).analyse(d, sparse, sourceAspect = 0.75f)
        assertThat(r.isBlocked) { "walkable fraction ${r.walkableFraction} not flagged as blocked" }
    }


    check("a kerb ahead reaches the user as a spoken hazard", "FR-C8") {
        // End to end: geometry -> fusion -> risk -> cue policy -> speech.
        val (d, m) = groundScene(flatCal, dropAt = 0.75f, dropFactor = 1.45f)
        val engine = FusionEngine(FusionConfig(), flatCal, sourceAspect = 0.75f)
        var obstacles = emptyList<Obstacle>()
        repeat(6) { i ->
            obstacles = engine.fuse(emptyList(), d, m, CaptureTime(i * 100_000_000L))
        }
        val ground = obstacles.firstOrNull { it.hazard != HazardKind.NONE }
        assertThat(ground != null) { "no ground hazard survived fusion" }

        val cues = CuePolicy(AudioConfig(), FusionConfig()).cuesFor(obstacles, 40f)
        val spoken = cues.mapNotNull { it.spokenLabel }
        // startsWith, not equality: the label carries a direction now
        // ("step down ahead"), and what matters is that the step is named.
        assertThat(spoken.any { it.startsWith("step down") || it.startsWith("stairs down") }) {
            "hazard ${ground?.hazard} produced no step warning; spoken=$spoken"
        }
    }

    check("broken ground is reported without pretending to be an edge", "FR-C8") {
        val (d, m) = groundScene(flatCal, jitter = 0.30f)
        val engine = FusionEngine(FusionConfig(), flatCal, sourceAspect = 0.75f)
        var obstacles = emptyList<Obstacle>()
        repeat(6) { i ->
            obstacles = engine.fuse(emptyList(), d, m, CaptureTime(i * 100_000_000L))
        }
        val rough = obstacles.firstOrNull { it.hazard == HazardKind.ROUGH_SURFACE }
        assertThat(rough != null) { "uneven ground produced no hazard" }
        val cues = CuePolicy(AudioConfig(), FusionConfig()).cuesFor(obstacles, 40f)
        assertThat(cues.mapNotNull { it.spokenLabel }.any { it.startsWith("uneven ground") }) {
            "no spoken warning for broken ground"
        }
    }

    check("clear corridor stays silent", "PRD 6") {
        val (sink, _) = runScenario("clear", Scenarios.clearCorridor, verbose = false)
        assertThat(sink.rendered.all { it.isEmpty() }) {
            "expected no cues, got ${sink.rendered.count { it.isNotEmpty() }} non-empty frames"
        }
    }

    check("distance error within 20%", "NFR-A3") {
        val t = 1.0f
        val obstacles = fuseSteadyState(Scenarios.approachingPedestrian, t)
        assertThat(obstacles.isNotEmpty()) { "no obstacle fused" }
        val expected = 7.0f - 1.4f * t
        val actual = obstacles.first().distanceMetres
        val relative = abs(actual - expected) / expected
        assertThat(relative <= 0.20f) {
            "expected ~${"%.2f".format(expected)}m, got ${"%.2f".format(actual)}m " +
                "(${"%.1f".format(relative * 100)}% error)"
        }
    }

    check("azimuth error within 15 degrees", "NFR-A4") {
        val obstacles = fuseSteadyState(Scenarios.approachingPedestrian, 1.0f)
        assertThat(obstacles.isNotEmpty()) { "no obstacle fused" }
        val actual = obstacles.first().azimuthDegrees
        assertThat(abs(actual - (-12f)) <= 15f) { "expected ~-12°, got ${"%.1f".format(actual)}°" }
    }

    check("concurrent cues capped at N", "FR-C7") {
        val cfg = FusionConfig(maxConcurrentCues = 3)
        val obstacles = fuseSteadyState(Scenarios.crowdedMarket, 1.0f, cfg)
        assertThat(obstacles.size <= 3) { "expected <= 3 cues, got ${obstacles.size}" }
    }

    check("transient tracks are suppressed", "FR-C5") {
        // One frame only: the track cannot have reached minTrackAgeFrames.
        val obstacles = fuseSteadyState(Scenarios.approachingPedestrian, 1.0f, frames = 1)
        assertThat(obstacles.isEmpty()) {
            "a single-frame track produced ${obstacles.size} cues; transient rejection is not gating"
        }
    }

    check("out-of-corridor obstacles suppressed", "FR-C6") {
        val cfg = FusionConfig()
        val far = Obstacle(
            trackId = 1, cls = ObstacleClass.PERSON, distanceMetres = 3f,
            depthConfidence = DepthConfidence.HIGH, azimuthDegrees = 45f,
            approachRate = 0f, hazard = HazardKind.NONE, risk = 0f,
            firstSeen = CaptureTime(0), ageFrames = 10,
        )
        assertThat(!RiskModel.isRelevant(far, cfg)) { "obstacle at 45° should be outside the corridor" }
    }

    check("low depth confidence cannot go critical", "NFR-S3") {
        val cfg = FusionConfig()
        val uncertain = Obstacle(
            trackId = 1, cls = ObstacleClass.PERSON, distanceMetres = 0.8f,
            depthConfidence = DepthConfidence.LOW, azimuthDegrees = 0f,
            approachRate = -2.0f, hazard = HazardKind.STEP_DOWN, risk = 0f,
            firstSeen = CaptureTime(0), ageFrames = 10,
        )
        val risk = RiskModel.score(uncertain, cfg)
        assertThat(risk <= 0.6f) { "low-confidence risk should be capped at 0.6, got ${"%.2f".format(risk)}" }
    }

    check("cue rate rises as distance falls", "FR-D2") {
        val (sink, _) = runScenario("pedestrian", Scenarios.approachingPedestrian, verbose = false)
        val rates = sink.rendered.filter { it.isNotEmpty() }.map { it.first().repetitionRate }
        assertThat(rates.size >= 2) { "not enough cues to compare" }
        assertThat(rates.last() > rates.first()) {
            "rate should increase while closing: ${"%.1f".format(rates.first())} -> ${"%.1f".format(rates.last())}"
        }
    }

    check("speech suppressed in high ambient noise", "FR-D6") {
        val (loud, _) = runScenario(
            "mixed", Scenarios.mixedWalk, verbose = false, ambientDbSpl = 85f,
        )
        assertThat(loud.spoken.isEmpty()) { "expected no speech at 85 dB, got ${loud.spoken}" }

        val (quiet, _) = runScenario("mixed", Scenarios.mixedWalk, verbose = false, ambientDbSpl = 45f)
        assertThat(quiet.spoken.isNotEmpty()) { "expected speech at 45 dB, got none" }
    }

    check("output never exceeds the safety ceiling", "FR-D7") {
        val cfg = AudioConfig()
        val gain = GainController(cfg)
        // Far above anything survivable, to prove the clamp and not the arithmetic.
        repeat(50) { gain.observeAmbient(130f) }
        val obstacle = org.mitwpu.visionassist.core.domain.Cue(
            trackId = 1, priority = CuePriority.CRITICAL, azimuthDegrees = 0f,
            repetitionRate = 10f, vocabularyId = "default",
        )
        val level = gain.targetLevelFor(obstacle)
        assertThat(level <= cfg.maxOutputDbSpl) {
            "level ${"%.1f".format(level)} dB exceeded ceiling ${cfg.maxOutputDbSpl} dB"
        }
    }

    check("speech is not repeated every frame", "PRD 5.1") {
        val (sink, _) = runScenario("mixed", Scenarios.mixedWalk, verbose = false, ambientDbSpl = 45f)
        assertThat(sink.spoken.size <= 3) {
            "hazard announced ${sink.spoken.size} times in 5s; speech rate-limiting is not working"
        }
    }

    check("detector failure is announced, not silent", "FR-F2") {
        val clock = VirtualClock()
        val sink = ConsoleAudioSink(out = StringBuilder())
        val scene = Scenarios.approachingPedestrian
        val costs = InferenceCosts()
        val pipeline = org.mitwpu.visionassist.core.NavigationPipeline(
            profile = buildProfile(),
            detector = FailingDetector(),
            depthEstimator = SimulatedDepthEstimator(scene, clock, costs),
            segmenter = SimulatedSegmenter(scene, clock, costs),
            audioSink = sink,
            clockNanos = clock::now,
        )
        pipeline.onFrame(SimFrame(CaptureTime(0), 640, 480, 0f))
        assertThat(sink.faults.any { it.kind == FaultKind.DETECTOR_UNAVAILABLE }) {
            "detector failure produced no fault announcement"
        }
        assertThat(sink.silenced > 0) { "detector failure did not silence output" }
    }

    check("depth and segmentation run at reduced rates", "FR-B4") {
        val scheduler = MultiRateScheduler(ScheduleRates(1, 3, 5), CaptureConfig())
        var detect = 0; var depth = 0; var segment = 0
        for (i in 0 until 30) {
            val plan = scheduler.planFor(i.toLong())
            if (plan.runDetection) detect++
            if (plan.runDepth) depth++
            if (plan.runSegmentation) segment++
        }
        assertThat(detect == 30) { "detection should run every frame, ran $detect/30" }
        assertThat(depth == 10) { "depth should run 10/30, ran $depth" }
        assertThat(segment == 6) { "segmentation should run 6/30, ran $segment" }
    }

    check("percentiles reflect the tail, not the mean", "NFR-P1") {
        // 90/10 split, deliberately not 95/5: at exactly 95/5 the p95 sits on
        // the boundary and 10.0 is the correct answer, so that split would test
        // nothing. A 10% tail must show up.
        val rec = LatencyRecorder()
        repeat(90) { rec.record(LatencyRecorder.Stage.DETECT, 10.0) }
        repeat(10) { rec.record(LatencyRecorder.Stage.DETECT, 500.0) }
        val p50 = rec.p50(LatencyRecorder.Stage.DETECT)!!
        val p95 = rec.p95(LatencyRecorder.Stage.DETECT)!!
        assertThat(p50 < 50.0) { "p50 should ignore the tail, got $p50" }
        assertThat(p95 >= 100.0) { "p95 should capture the tail, got $p95" }
    }

    check("p95 does not under-report on small samples", "NFR-P1") {
        // The truncating form returns the 9th-largest here and hides the spike.
        val rec = LatencyRecorder()
        repeat(9) { rec.record(LatencyRecorder.Stage.FUSE, 5.0) }
        rec.record(LatencyRecorder.Stage.FUSE, 300.0)
        val p95 = rec.p95(LatencyRecorder.Stage.FUSE)!!
        assertThat(p95 >= 300.0) { "p95 of 10 samples should surface the outlier, got $p95" }
    }

    check("glass-to-audio stays within budget", "NFR-P1") {
        val (_, telemetry) = runScenario("mixed", Scenarios.mixedWalk, verbose = false)
        val p95 = telemetry.p95(LatencyRecorder.Stage.GLASS_TO_AUDIO)
        assertThat(p95 != null) { "no end-to-end latency recorded" }
        assertThat(p95!! <= 250.0) { "p95 ${"%.1f".format(p95)} ms exceeds the 250 ms budget" }
    }

    println()
    if (failures == 0) {
        println("all checks passed")
    } else {
        println("$failures check(s) failed")
    }
}
