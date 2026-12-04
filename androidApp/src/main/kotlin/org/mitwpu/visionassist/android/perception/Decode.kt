package org.mitwpu.visionassist.android.perception

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import org.mitwpu.visionassist.core.domain.BoundingBox
import org.mitwpu.visionassist.core.domain.Detection
import org.mitwpu.visionassist.core.domain.ObstacleClass
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Pre- and post-processing shared by the production perception models and the
 * on-device smoke test.
 *
 * Deliberately one implementation rather than two. A smoke test that compares
 * a *separate* decode against the host would verify only itself; the point is
 * to exercise the code the pipeline actually runs.
 */

/** COCO-80, the label set the YOLOv8n weights were trained on. */
val COCO80: List<String> = (
    "person bicycle car motorcycle airplane bus train truck boat traffic_light " +
        "fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow " +
        "elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee " +
        "skis snowboard sports_ball kite baseball_bat baseball_glove skateboard " +
        "surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana " +
        "apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch " +
        "potted_plant bed dining_table toilet tv laptop mouse remote keyboard " +
        "cell_phone microwave oven toaster sink refrigerator book clock vase " +
        "scissors teddy_bear hair_drier toothbrush"
    ).split(" ")

/** Cityscapes trainIds — the label set SegFormer-B0 was fine-tuned on. */
val CITYSCAPES19: List<String> = (
    "road sidewalk building wall fence pole traffic_light traffic_sign vegetation " +
        "terrain sky person rider car truck bus train motorcycle bicycle"
    ).split(" ")

/** FR-B3. Deliberately excludes vegetation: a verge is not a footway. */
val WALKABLE: Set<String> = setOf("road", "sidewalk", "terrain")

/**
 * COCO classes to the FR-B8 vocabulary.
 *
 * Four of the nine classes FR-B8 asks for — pole, stairs, door and the
 * catch-all static obstacle — simply do not exist in COCO, so these weights
 * can never produce them. They are absent here rather than approximated:
 * mapping, say, "tv" onto STATIC_OBSTACLE would manufacture a hazard the
 * detector never saw. Recovering them needs either the segmenter's `pole`
 * class or a different detector, and that decision is still open.
 */
val COCO_TO_OBSTACLE: Map<String, ObstacleClass> = mapOf(
    // People and things that move under their own power.
    "person" to ObstacleClass.PERSON,
    "bicycle" to ObstacleClass.BICYCLE,
    "car" to ObstacleClass.VEHICLE,
    "bus" to ObstacleClass.VEHICLE,
    "truck" to ObstacleClass.VEHICLE,
    "motorcycle" to ObstacleClass.VEHICLE,
    "train" to ObstacleClass.VEHICLE,
    "boat" to ObstacleClass.VEHICLE,

    // Animals move unpredictably and sit at ankle height, where a cane finds
    // them late. Worth their own class rather than "something is there".
    "dog" to ObstacleClass.ANIMAL,
    "cat" to ObstacleClass.ANIMAL,
    "horse" to ObstacleClass.ANIMAL,
    "cow" to ObstacleClass.ANIMAL,
    "sheep" to ObstacleClass.ANIMAL,
    "bird" to ObstacleClass.ANIMAL,
    "bear" to ObstacleClass.ANIMAL,
    "elephant" to ObstacleClass.ANIMAL,

    // Pole-mounted street furniture. These are the head-height hazards a cane
    // cannot find at all, which is the gap this device exists to close, so
    // they map to POLE and inherit its overhead handling (FR-C8).
    "traffic_light" to ObstacleClass.POLE,
    "stop_sign" to ObstacleClass.POLE,
    "parking_meter" to ObstacleClass.POLE,

    // Seating, at shin and waist height.
    "bench" to ObstacleClass.CHAIR,
    "chair" to ObstacleClass.CHAIR,
    "couch" to ObstacleClass.CHAIR,
    "dining_table" to ObstacleClass.TABLE,

    // Fixed obstructions, indoor and out. Solid, roughly body-scale, and in
    // the way.
    "fire_hydrant" to ObstacleClass.STATIC_OBSTACLE,
    "potted_plant" to ObstacleClass.STATIC_OBSTACLE,
    "bed" to ObstacleClass.STATIC_OBSTACLE,
    "toilet" to ObstacleClass.STATIC_OBSTACLE,
    "sink" to ObstacleClass.STATIC_OBSTACLE,
    "refrigerator" to ObstacleClass.STATIC_OBSTACLE,
    "oven" to ObstacleClass.STATIC_OBSTACLE,
    "microwave" to ObstacleClass.STATIC_OBSTACLE,
    "tv" to ObstacleClass.STATIC_OBSTACLE,

    // Left on the floor, and a trip hazard precisely because it is low and
    // unexpected.
    "backpack" to ObstacleClass.STATIC_OBSTACLE,
    "suitcase" to ObstacleClass.STATIC_OBSTACLE,
    "handbag" to ObstacleClass.STATIC_OBSTACLE,
    "umbrella" to ObstacleClass.STATIC_OBSTACLE,
    "skateboard" to ObstacleClass.STATIC_OBSTACLE,
    "sports_ball" to ObstacleClass.STATIC_OBSTACLE,
    "skis" to ObstacleClass.STATIC_OBSTACLE,
    "snowboard" to ObstacleClass.STATIC_OBSTACLE,
    "surfboard" to ObstacleClass.STATIC_OBSTACLE,

    // Everything else in COCO is deliberately absent. A fork, a mouse or a
    // toothbrush is not a mobility hazard, and reporting one would spend the
    // user's attention on noise — the first product principle is that silence
    // is a feature. Stairs and doors remain unreachable: COCO has neither.
)

/** A detection before the FR-B8 vocabulary is applied; box is normalised 0..1. */
data class RawDetection(val cocoIndex: Int, val score: Float, val box: BoundingBox) {
    val label: String get() = COCO80[cocoIndex]
}

/** Drops anything COCO cannot honestly map onto the FR-B8 vocabulary. */
fun RawDetection.toDetection(): Detection? =
    COCO_TO_OBSTACLE[label]?.let { Detection(it, box, score) }

/**
 * Reusable NHWC float32 encoder for one fixed input size.
 *
 * [nhwcInput] allocates on every call: a scaled Bitmap, an IntArray, and a
 * direct ByteBuffer, then fills the buffer with one `FloatBuffer.put` per
 * channel value. At the live pipeline's three input sizes that is about 8 MB
 * of fresh direct buffers and 2 M single-element puts per frame, every frame,
 * and it cost more than some of the inference it was feeding.
 *
 * Holding the buffers for the lifetime of the model removes the allocation,
 * a Canvas blit into a reused Bitmap removes the second one, and filling a
 * plain FloatArray then handing it over in one bulk `put` turns 2 M
 * bounds-checked writes into a memcpy.
 *
 * Not thread-safe: one encoder per model, and the arbiter serialises access
 * to each model (FR-B6, C-2).
 */
class NhwcEncoder(private val w: Int, private val h: Int) {
    private val buf: ByteBuffer =
        ByteBuffer.allocateDirect(w * h * 3 * 4).order(ByteOrder.nativeOrder())
    private val fb = buf.asFloatBuffer()
    private val px = IntArray(w * h)
    private val floats = FloatArray(w * h * 3)

    /** Scale target, reused; `createScaledBitmap` would allocate per frame. */
    private val target = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(target)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val dst = Rect(0, 0, w, h)

    /** Same contract as [nhwcInput]; the buffer is overwritten each call. */
    fun encode(src: Bitmap): ByteBuffer {
        // Covers the whole target, and camera frames are opaque, so there is
        // nothing to clear first.
        canvas.drawBitmap(src, null, dst, paint)
        target.getPixels(px, 0, w, 0, 0, w, h)

        var i = 0
        for (p in px) {
            floats[i++] = ((p shr 16) and 0xFF) * INV_255
            floats[i++] = ((p shr 8) and 0xFF) * INV_255
            floats[i++] = (p and 0xFF) * INV_255
        }

        fb.clear()
        fb.put(floats)
        buf.rewind()
        return buf
    }

    private companion object { const val INV_255 = 1f / 255f }
}

/**
 * Bilinear resize, RGB, divide by 255 — matching research/convert/smoke_test.py.
 * No mean/std normalisation: these exports do not expect it.
 *
 * Allocates per call. Fine for a one-shot check; use [NhwcEncoder] on any
 * path that runs per frame.
 */
fun nhwcInput(bmp: Bitmap, w: Int, h: Int): ByteBuffer {
    val scaled = Bitmap.createScaledBitmap(bmp, w, h, /* filter = */ true)
    val px = IntArray(w * h)
    scaled.getPixels(px, 0, w, 0, 0, w, h)
    val buf = ByteBuffer.allocateDirect(w * h * 3 * 4).order(ByteOrder.nativeOrder())
    val fb = buf.asFloatBuffer()
    for (p in px) {
        fb.put(((p shr 16) and 0xFF) / 255f)
        fb.put(((p shr 8) and 0xFF) / 255f)
        fb.put((p and 0xFF) / 255f)
    }
    return buf
}

/**
 * Decodes YOLOv8 output, shaped (1, 84, N): four box values then eighty
 * class scores per anchor, channel-major.
 *
 * N is read from the output rather than assumed. It is a function of the
 * input edge — (s/8)^2 + (s/16)^2 + (s/32)^2, so 8400 at 640 and 3549 at 416
 * — and hardcoding the 640 value made the input size unchangeable without
 * silently misreading every box.
 *
 * @param side the square input edge the boxes are expressed in, used to
 *   normalise them to 0..1.
 */
fun decodeYolo(
    out: FloatArray,
    side: Float = 640f,
    confidence: Float = 0.25f,
    iouThreshold: Float = 0.45f,
): List<RawDetection> {
    val n = out.size / 84
    val boxes = ArrayList<FloatArray>()
    val scores = ArrayList<Float>()
    val cls = ArrayList<Int>()
    for (i in 0 until n) {
        var best = 0f
        var bestIdx = 0
        for (c in 4 until 84) {
            val v = out[c * n + i]
            if (v > best) { best = v; bestIdx = c - 4 }
        }
        if (best <= confidence) continue
        val cx = out[i]
        val cy = out[n + i]
        val bw = out[2 * n + i]
        val bh = out[3 * n + i]
        boxes.add(floatArrayOf(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
        scores.add(best)
        cls.add(bestIdx)
    }
    // Class-agnostic NMS, matching the host script.
    return nms(boxes, scores, iouThreshold).map { i ->
        val b = boxes[i]
        RawDetection(
            cls[i], scores[i],
            BoundingBox(b[0] / side, b[1] / side, b[2] / side, b[3] / side),
        )
    }
}

private fun nms(boxes: List<FloatArray>, scores: List<Float>, iouThreshold: Float): List<Int> {
    val order = scores.indices.sortedByDescending { scores[it] }.toMutableList()
    val keep = ArrayList<Int>()
    while (order.isNotEmpty()) {
        val i = order.removeAt(0)
        keep.add(i)
        order.removeAll { j -> iou(boxes[i], boxes[j]) > iouThreshold }
    }
    return keep
}

private fun iou(a: FloatArray, b: FloatArray): Float {
    val inter = maxOf(0f, minOf(a[2], b[2]) - maxOf(a[0], b[0])) *
        maxOf(0f, minOf(a[3], b[3]) - maxOf(a[1], b[1]))
    val union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return if (union <= 0f) 0f else inter / union
}

/**
 * Collapses SegFormer logits to a walkable/not-walkable mask.
 *
 * TFLite emits (1, H, W, 19); the ONNX graph emitted (1, 19, H, W). Reading
 * the wrong axis yields a plausible but meaningless label map, so the layout
 * is asserted by the caller rather than assumed here.
 */
fun walkableFromLogits(logits: FloatArray, w: Int, h: Int, classes: Int = 19): BooleanArray {
    val walkIds = CITYSCAPES19.indices.filter { CITYSCAPES19[it] in WALKABLE }.toHashSet()
    val mask = BooleanArray(w * h)
    for (p in 0 until w * h) {
        val base = p * classes
        var best = Float.NEGATIVE_INFINITY
        var bestIdx = 0
        for (k in 0 until classes) {
            val v = logits[base + k]
            if (v > best) { best = v; bestIdx = k }
        }
        mask[p] = bestIdx in walkIds
    }
    return mask
}
