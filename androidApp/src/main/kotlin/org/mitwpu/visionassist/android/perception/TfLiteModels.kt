package org.mitwpu.visionassist.android.perception

import android.graphics.Bitmap
import org.mitwpu.visionassist.core.domain.CaptureTime
import org.mitwpu.visionassist.core.domain.DepthMap
import org.mitwpu.visionassist.core.domain.Detection
import org.mitwpu.visionassist.core.domain.WalkableMask
import org.mitwpu.visionassist.core.perception.AcceleratorArbiter
import org.mitwpu.visionassist.core.perception.DepthEstimator
import org.mitwpu.visionassist.core.perception.FrameTensor
import org.mitwpu.visionassist.core.perception.GroundSegmenter
import org.mitwpu.visionassist.core.perception.ObstacleDetector
import org.mitwpu.visionassist.core.perception.PerceptionModel
import org.tensorflow.lite.Delegate
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.PriorityBlockingQueue
import java.util.concurrent.Semaphore
import org.mitwpu.visionassist.core.perception.ADE20K
import org.mitwpu.visionassist.core.perception.ADE_WALKABLE
import org.mitwpu.visionassist.core.perception.hazardsFromLabels

/**
 * Android implementations of the perception SPI, backed by TFLite with the
 * NNAPI and GPU delegates (SI-2).
 *
 * These classes are the only place in the Android build that knows a model is
 * a `.tflite` file. Swapping in a compressed variant is a change to the
 * profile YAML, not to this file (FR-B5) — the variant ID arrives from config
 * and is carried through to every benchmark row.
 */

/** Which execution backend a model should try to use (SI-2). */
enum class Accelerator { CPU, NNAPI, GPU }

/**
 * Priority arbiter over the shared accelerator (FR-B6, constraint C-2).
 *
 * A plain mutex would be wrong here. Depth and segmentation are submitted far
 * less often but take much longer, so under a fair lock the detector — the one
 * model that must run every frame — ends up queued behind them and the cue
 * timing collapses. Admission is therefore by priority, with the detector
 * always submitted at the lowest value.
 */
class PriorityAcceleratorArbiter : AcceleratorArbiter {

    private val permit = Semaphore(1, /* fair = */ false)
    private val waiting = PriorityBlockingQueue<Int>()

    override fun <T> withAccelerator(priority: Int, work: () -> T): T {
        waiting.add(priority)
        try {
            // TODO(FR-B6): this admits on the permit alone and does not yet
            //   honour the queued priorities — it is correct (no deadlock, no
            //   lost work) but not yet starvation-free under sustained depth
            //   load. Replace with a condition-variable admission loop that
            //   only proceeds when `priority == waiting.peek()`, and add the
            //   starvation test to the soak suite before relying on it.
            permit.acquire()
            try {
                return work()
            } finally {
                permit.release()
            }
        } finally {
            waiting.remove(priority)
        }
    }

    companion object {
        const val PRIORITY_DETECTOR = 0
        const val PRIORITY_DEPTH = 1
        const val PRIORITY_SEGMENTER = 2
    }
}

/**
 * A captured frame, still at source resolution.
 *
 * Each model resizes it to its own input, so nothing is pre-scaled here: the
 * three models want 640x640, 256x256 and 512x384 respectively, and scaling
 * once to any of them would degrade the other two.
 */
class BitmapFrame(
    val bitmap: Bitmap,
    override val capturedAt: CaptureTime,
) : FrameTensor {
    override val width: Int get() = bitmap.width
    override val height: Int get() = bitmap.height
}

/**
 * Common TFLite plumbing: hold one interpreter for the object's lifetime,
 * because construction is the expensive part (PerceptionModel's contract is
 * expensive to create, cheap to invoke).
 */
abstract class TfLiteModel(
    override val variantId: String,
    model: ByteBuffer,
    private val inputWidth: Int,
    private val inputHeight: Int,
    outputElements: Int,
    requested: Accelerator = Accelerator.CPU,
) : PerceptionModel {

    private var delegate: Delegate? = null

    /**
     * The accelerator actually in use, which is not always the one asked for.
     *
     * A delegate can fail to load, or load and then refuse the graph. Silently
     * running on CPU while a benchmark row says NNAPI would corrupt every
     * comparison the project is built on (FR-E5), so the fallback is recorded
     * rather than hidden.
     */
    val accelerator: Accelerator

    /** Why the requested accelerator was not used, null when it was. */
    val acceleratorNote: String?

    private val interpreter: Interpreter

    init {
        var chosen = requested
        var note: String? = null
        var built: Interpreter? = null

        var gpuUnlisted = false

        if (requested != Accelerator.CPU) {
            try {
                val d = when (requested) {
                    Accelerator.NNAPI -> NnApiDelegate()
                    Accelerator.GPU -> {
                        val compat = CompatibilityList()
                        if (compat.isDelegateSupportedOnThisDevice) {
                            GpuDelegate(compat.bestOptionsForThisDevice)
                        } else {
                            // TFLite 2.16.1 decides this from a fixed
                            // allowlist compiled before this device shipped,
                            // so a "no" is as often a missing entry as a real
                            // incapability — it denies the Xclipse 950 in an
                            // Exynos 2500, which does support OpenCL. Ask the
                            // interpreter instead of trusting the list: if the
                            // delegate cannot take the graph, the catch below
                            // records that, which is the honest answer either
                            // way (FR-E5).
                            gpuUnlisted = true
                            GpuDelegate()
                        }
                    }
                    Accelerator.CPU -> throw IllegalStateException("unreachable")
                }
                // Threads still matter with a delegate attached: it takes the
                // subgraphs it supports and the rest stays on CPU, which ran
                // single-threaded here because this path never set a count.
                built = Interpreter(
                    model,
                    Interpreter.Options().addDelegate(d).setNumThreads(CPU_THREADS),
                )
                delegate = d
                if (gpuUnlisted) {
                    note = "GPU ran although the TFLite compatibility list " +
                        "does not name this device"
                }
            } catch (t: Throwable) {
                // Close a delegate that was created before the interpreter failed.
                runCatching { delegate?.close() }
                delegate = null
                chosen = Accelerator.CPU
                note = "${requested.name} unavailable" +
                    (if (gpuUnlisted) " (and not on the compatibility list)" else "") +
                    ": ${t::class.java.simpleName}: ${t.message?.take(120)}"
            }
        }

        if (built == null) {
            // XNNPACK is the CPU baseline, and on current Android it is the
            // only one: NNAPI is deprecated from API 35 and fails to apply
            // here, so the CPU path carries the whole pipeline.
            built = Interpreter(model, Interpreter.Options().setNumThreads(CPU_THREADS))
        }

        interpreter = built
        accelerator = chosen
        acceleratorNote = note
    }
    private val output: ByteBuffer =
        ByteBuffer.allocateDirect(outputElements * 4).order(ByteOrder.nativeOrder())

    /** Input buffers held for the model's lifetime rather than per frame. */
    private val encoder = NhwcEncoder(inputWidth, inputHeight)
    // Allocated lazily: a model read through runInto never needs it, and for
    // a 150-class label map it would be 118 MB that cannot be found.
    private val scratch: FloatArray by lazy { FloatArray(outputElements) }

    override val isReady: Boolean get() = true

    /** Not thread-safe by design; the arbiter serialises access (FR-B6, C-2). */
    protected fun run(frame: BitmapFrame): FloatArray {
        runInto(frame)
        output.asFloatBuffer().get(scratch)
        return scratch
    }

    /**
     * Runs inference and hands back the output buffer without copying it.
     *
     * [run] materialises a FloatArray on the Java heap, which is fine for a
     * detector's 2.8 MB and fatal for a 150-class label map: 384x512x150
     * floats is 118 MB, and a 32-bit process does not have it. Readers that
     * only sweep the output once should take the buffer and leave it where
     * the native allocator put it.
     */
    protected fun runInto(frame: BitmapFrame): ByteBuffer {
        output.rewind()
        interpreter.run(encoder.encode(frame.bitmap), output)
        output.rewind()
        return output
    }

    override fun close() {
        interpreter.close()
        // Order matters: the interpreter holds the delegate.
        runCatching { delegate?.close() }
        delegate = null
    }

    private companion object {
        /**
         * Threads for the CPU path: half the cores, leaving the rest for
         * capture and audio.
         *
         * This was a hardcoded 4, chosen for the 8-core SM-T510. A 10-core
         * Exynos 2500 then ran the critical path on well under half its CPU
         * for no reason, and a future 4-core device would have been
         * oversubscribed. Clamped at both ends: below 2 there is no point,
         * and above 6 the little cores stop helping and start costing
         * synchronisation.
         */
        val CPU_THREADS = (Runtime.getRuntime().availableProcessors() / 2).coerceIn(2, 6)
    }
}

/** YOLOv8n, COCO-80 weights (FR-B1). */
class TfLiteObstacleDetector(
    variantId: String,
    model: ByteBuffer,
    private val arbiter: AcceleratorArbiter,
    requested: Accelerator = Accelerator.CPU,
    /**
     * Square input edge the export was built for, which must match it: the
     * detector runs every frame and is the critical path, so the input size
     * is the one lever on its cost that needs no change of architecture.
     */
    private val side: Int = SIDE,
) : TfLiteModel(variantId, model, side, side, 84 * anchorsFor(side), requested), ObstacleDetector {

    /**
     * What the weights saw before FR-B8 narrowed it, as "label:score" pairs.
     *
     * [detect] returns the mapped vocabulary, so an empty result cannot
     * distinguish "the detector found nothing" from "it found things COCO
     * cannot express as obstacles". Four of FR-B8's nine classes do not exist
     * in COCO at all, so that second case is routine, not exotic.
     */
    @Volatile
    var lastRaw: List<String> = emptyList()
        private set

    /** Last mapped detections, kept so the UI can draw their boxes. */
    @Volatile
    var lastDetections: List<Detection> = emptyList()
        private set

    override fun detect(frame: FrameTensor): List<Detection> =
        arbiter.withAccelerator(PriorityAcceleratorArbiter.PRIORITY_DETECTOR) {
            val raw = decodeYolo(run(frame as BitmapFrame), side = side.toFloat())
            lastRaw = raw.map { "%s:%.2f".format(it.label, it.score) }
            raw.mapNotNull { it.toDetection() }.also { lastDetections = it }
        }

    companion object {
        /** The size the project exported first, and the default. */
        const val SIDE = 640

        /**
         * Anchors YOLOv8 emits for a square input: one per cell of the three
         * detection strides, 8, 16 and 32.
         */
        fun anchorsFor(side: Int): Int {
            val s8 = side / 8
            val s16 = side / 16
            val s32 = side / 32
            return s8 * s8 + s16 * s16 + s32 * s32
        }
    }
}

/** MiDaS small (FR-B2). Returns inverse depth unscaled: metric meaning arrives
 *  only with a CalibrationProfile, and inventing one here would be a lie. */
class TfLiteDepthEstimator(
    variantId: String,
    model: ByteBuffer,
    private val arbiter: AcceleratorArbiter,
    requested: Accelerator = Accelerator.CPU,
) : TfLiteModel(variantId, model, SIDE, SIDE, SIDE * SIDE, requested), DepthEstimator {

    override fun estimate(frame: FrameTensor): DepthMap =
        arbiter.withAccelerator(PriorityAcceleratorArbiter.PRIORITY_DEPTH) {
            // Copied out of the reused scratch buffer: DepthMap outlives the call.
            DepthMap(SIDE, SIDE, run(frame as BitmapFrame).copyOf())
        }

    private companion object { const val SIDE = 256 }
}

/**
 * SegFormer-B0 fine-tuned on ADE20K (FR-B3, and the FR-B8 gaps).
 *
 * FR-B3 names DeepLabV3, which as shipped is VOC-trained and has no ground
 * class at all. Cityscapes replaced it and did the ground job well, but its
 * label set stops at the kerb: no door, no stairway, so two of FR-B8's nine
 * classes stayed permanently unreachable.
 *
 * ADE20K carries both, and still carries floor, road, sidewalk and earth, so
 * one pass yields the walkable surface *and* the hazards. That matters
 * because three models already contend for one accelerator (C-2) — a fourth
 * model for doors would have cost more frame budget than the warning is
 * worth.
 *
 * [segment] and [hazards] share that pass: the label map is computed once and
 * read twice.
 */
class TfLiteGroundSegmenter(
    variantId: String,
    model: ByteBuffer,
    private val arbiter: AcceleratorArbiter,
    requested: Accelerator = Accelerator.CPU,
    /**
     * Channels in the model's output. ADE20K has 150; Cityscapes has 19.
     * This was hardcoded at 150, so a Cityscapes model was swept with an
     * ADE-sized stride — reading 29.5 M floats where 3.7 M existed, which
     * both wasted the time and ran off the end of the real output. The
     * benchmark's two segmenter rows timing identically was the symptom.
     */
    private val classes: Int = ADE_CLASSES,
    /**
     * Mask size, which must match the export. Segmentation sets the frame
     * budget and its cost falls with the pixel count, so this is the stage's
     * main latency lever — 384x288 is 56% of the pixels of 512x384.
     */
    private val w: Int = W,
    private val h: Int = H,
) : TfLiteModel(variantId, model, w, h, h * w * classes, requested), GroundSegmenter {

    private val labels = ByteArray(w * h)
    private val margins = FloatArray(w * h)

    /**
     * One output row of logits, reused across frames.
     *
     * The argmax below used to index the native buffer directly, one
     * `FloatBuffer.get()` per logit. At 512x384x150 that is 29.5 M bounds-
     * checked single-element reads, and it measured 2.5 s per frame on an
     * Exynos 2500 while the inference it followed took 212 ms — the device
     * was never the bottleneck, this loop was.
     *
     * A bulk `get` into a plain FloatArray is a memcpy, and the argmax then
     * runs over an array the JIT can hoist the bounds checks out of. One row
     * at a time keeps it to 300 KB: the whole output is 118 MB and cannot be
     * materialised at once, which is why the slow path existed.
     */
    private val rowLogits = FloatArray(w * classes)

    /** Constant per model; recomputing it every frame bought nothing. */
    private val walkable = BooleanArray(classes) { k ->
        ADE20K.getOrNull(k)?.let { it in ADE_WALKABLE } == true
    }

    @Volatile
    private var lastHazards: List<Detection> = emptyList()

    override fun segment(frame: FrameTensor): WalkableMask =
        arbiter.withAccelerator(PriorityAcceleratorArbiter.PRIORITY_SEGMENTER) {
            // Read straight from the native buffer: materialising these
            // logits as a FloatArray is 118 MB and will not fit.
            val logits = runInto(frame as BitmapFrame).asFloatBuffer()
            val mask = BooleanArray(w * h)
            val stride = classes

            // One argmax pass serves both outputs; doing it twice would cost
            // a second sweep of every channel over every pixel.
            for (y in 0 until h) {
                // One bulk copy per row, then an argmax over a plain array.
                logits.position(y * w * stride)
                logits.get(rowLogits, 0, w * stride)

                var base = 0
                val rowStart = y * w
                for (x in 0 until w) {
                    var best = Float.NEGATIVE_INFINITY
                    var second = Float.NEGATIVE_INFINITY
                    var bestIdx = 0
                    for (k in 0 until stride) {
                        val v = rowLogits[base + k]
                        if (v > best) { second = best; best = v; bestIdx = k }
                        else if (v > second) { second = v }
                    }
                    base += stride
                    val p = rowStart + x
                    labels[p] = bestIdx.toByte()
                    // How decisively this pixel was labelled, which is the
                    // only confidence a dense segmenter offers.
                    margins[p] = best - second
                    mask[p] = walkable[bestIdx]
                }
            }

            // The frame's own aspect, because the mask is a fixed 512x384
            // that the encoder stretched the frame into: without this, shape
            // tests are run against a squashed picture of the world.
            lastHazards = hazardsFromLabels(
                labels, margins, w, h,
                sourceAspect = frame.bitmap.width.toFloat() / frame.bitmap.height,
            )
            WalkableMask(w, h, mask)
        }

    override fun hazards(): List<Detection> = lastHazards

    companion object {
        const val W = 512
        const val H = 384

        /** ADE20K's label count, the default this ships with. */
        const val ADE_CLASSES = 150

        /** Cityscapes, kept for the benchmark's comparison rows. */
        const val CITYSCAPES_CLASSES = 19
    }
}
