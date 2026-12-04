package org.mitwpu.visionassist.android

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import org.mitwpu.visionassist.android.perception.BitmapFrame
import org.mitwpu.visionassist.android.perception.CITYSCAPES19
import org.mitwpu.visionassist.android.perception.ModelStore
import org.mitwpu.visionassist.android.perception.PriorityAcceleratorArbiter
import org.mitwpu.visionassist.android.perception.TfLiteDepthEstimator
import org.mitwpu.visionassist.android.perception.TfLiteGroundSegmenter
import org.mitwpu.visionassist.android.perception.TfLiteObstacleDetector
import org.mitwpu.visionassist.android.perception.WALKABLE
import org.mitwpu.visionassist.android.perception.decodeYolo
import org.mitwpu.visionassist.android.perception.nhwcInput
import org.mitwpu.visionassist.core.domain.CaptureTime
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Runs the three models on a real photograph and asks whether the outputs
 * *mean* anything.
 *
 * The shape check proves the graphs survived conversion. It would pass just as
 * happily with scrambled weights, swapped colour channels or lost input
 * normalisation — all three produce correctly shaped tensors full of nonsense.
 *
 * Two passes run here. The first mirrors research/convert/smoke_test.py and is
 * comparable against the numbers that script produced on the workstation. The
 * second drives the real SPI implementations, so the production decode path is
 * the thing under test rather than a parallel copy of it.
 */
class ImageSmokeCheck(private val context: Context) {

    private val store = ModelStore(context)

    fun run(sample: String): String = buildString {
        val bmp = context.assets.open(sample).use { BitmapFactory.decodeStream(it) }
        if (bmp == null) {
            appendLine("  could not decode $sample")
            return@buildString
        }
        appendLine("sample   $sample  (${bmp.width}x${bmp.height})")
        appendLine("models   loaded from ${store.sourceOf(YOLO)}")
        appendLine()
        append(detection(bmp))
        append(depth(bmp))
        append(segmentation(bmp))
        append(viaSpi(bmp))
    }

    // ---------- pass 1: comparable with the host script ----------

    private fun detection(bmp: Bitmap): String = buildString {
        val dets = decodeYolo(infer(YOLO, bmp, 640, 640, 84 * 8400))
        appendLine("[FR-B1] YOLOv8n - ${dets.size} detections above 0.25")
        dets.take(8).forEach {
            appendLine(
                "        %-14s %.2f   x[%.2f,%.2f] y[%.2f,%.2f]".format(
                    it.label, it.score, it.box.left, it.box.right, it.box.top, it.box.bottom,
                )
            )
        }
        appendLine()
    }

    private fun depth(bmp: Bitmap): String = buildString {
        val s = 256
        val d = infer(MIDAS, bmp, s, s, s * s)
        var mn = Float.MAX_VALUE
        var mx = -Float.MAX_VALUE
        for (v in d) { if (v < mn) mn = v; if (v > mx) mx = v }

        val band = s / 4
        var lowSum = 0.0
        var upSum = 0.0
        for (y in 0 until band) {
            for (x in 0 until s) {
                upSum += d[y * s + x]
                lowSum += d[(s - band + y) * s + x]
            }
        }
        val lower = lowSum / (band * s)
        val upper = upSum / (band * s)

        appendLine("[FR-B2] MiDaS - inverse depth ${s}x$s")
        appendLine("        range %.1f .. %.1f".format(mn, mx))
        appendLine("        lower quarter %.1f  ·  upper quarter %.1f".format(lower, upper))
        // Inverse depth: larger means nearer. The ground under your feet is the
        // nearest thing in a forward-facing frame, so if the top of the image
        // reads nearer than the bottom, the channels or the sign are wrong.
        appendLine("        near-field    " + if (lower > upper) "OK - ground reads nearer" else "INVERTED")
        appendLine()
    }

    private fun segmentation(bmp: Bitmap): String = buildString {
        val h = 384
        val w = 512
        val c = 19
        val logits = infer(SEGFORMER, bmp, w, h, h * w * c)

        val label = ByteArray(h * w)
        val counts = IntArray(c)
        for (p in 0 until h * w) {
            val base = p * c
            var best = Float.NEGATIVE_INFINITY
            var bestIdx = 0
            for (k in 0 until c) {
                val v = logits[base + k]
                if (v > best) { best = v; bestIdx = k }
            }
            label[p] = bestIdx.toByte()
            counts[bestIdx]++
        }

        val total = (h * w).toFloat()
        appendLine("[FR-B3] SegFormer-B0 Cityscapes - label map ${h}x$w, ${counts.count { it > 0 }} classes present")
        counts.indices.sortedByDescending { counts[it] }.take(6).filter { counts[it] > 0 }.forEach {
            val mark = if (CITYSCAPES19[it] in WALKABLE) "  <- walkable" else ""
            appendLine("        %-14s %5.1f%%%s".format(CITYSCAPES19[it], 100 * counts[it] / total, mark))
        }

        val walkIds = CITYSCAPES19.indices.filter { CITYSCAPES19[it] in WALKABLE }.toSet()
        val lowStart = (h * 0.6).toInt()
        val upEnd = (h * 0.4).toInt()
        var all = 0; var low = 0; var up = 0
        for (y in 0 until h) {
            for (x in 0 until w) {
                if (label[y * w + x].toInt() in walkIds) {
                    all++
                    if (y >= lowStart) low++
                    if (y < upEnd) up++
                }
            }
        }
        val lowPct = 100f * low / ((h - lowStart) * w)
        val upPct = 100f * up / (upEnd * w)

        appendLine()
        appendLine("        walkable surface  %.1f%% of frame".format(100f * all / total))
        appendLine("        lower 40%%         %.1f%%   upper 40%%  %.1f%%".format(lowPct, upPct))
        // A footway sits under the horizon. If the walkable mask is concentrated
        // in the upper band, the model is calling the sky a pavement.
        appendLine("        placement         " + if (lowPct > upPct) "OK - ground sits below the horizon" else "SUSPECT")
        appendLine()
    }

    // ---------- pass 2: the production SPI ----------

    /**
     * Drives the real [TfLiteObstacleDetector] / [TfLiteDepthEstimator] /
     * [TfLiteGroundSegmenter] through the arbiter, exactly as the pipeline
     * will. Pass 1 could be right while this is broken — the mapping onto the
     * FR-B8 vocabulary and the walkable collapse only exist on this path.
     */
    private fun viaSpi(bmp: Bitmap): String = buildString {
        appendLine("[SPI]   production path via AcceleratorArbiter")
        val arbiter = PriorityAcceleratorArbiter()
        val frame = BitmapFrame(bmp, CaptureTime(System.nanoTime()))
        try {
            TfLiteObstacleDetector("yolov8n-fp32", store.map(YOLO), arbiter).use { det ->
                TfLiteDepthEstimator("midas-small-fp32", store.map(MIDAS), arbiter).use { dep ->
                    TfLiteGroundSegmenter("segformer-b0-fp32", store.map(SEGFORMER), arbiter).use { seg ->
                        val d = det.detect(frame)
                        val m = dep.estimate(frame)
                        val k = seg.segment(frame)

                        appendLine("        detections  ${d.size} after FR-B8 mapping")
                        d.groupingBy { it.cls }.eachCount().entries
                            .sortedByDescending { it.value }
                            .forEach { (cls, n) -> appendLine("          %-16s %d".format(cls.name, n)) }

                        appendLine("        depth map   ${m.width}x${m.height}  centre %.1f".format(
                            m.at(m.width / 2, m.height / 2)
                        ))

                        val walk = k.walkable.count { it }
                        appendLine("        walkable    %.1f%% of %dx%d".format(
                            100f * walk / k.walkable.size, k.width, k.height
                        ))
                        // Ground directly ahead is what the fusion stage asks
                        // about first, so check the one pixel that matters most.
                        appendLine("        underfoot   " +
                            if (k.isWalkable(k.width / 2, k.height - 8)) "walkable" else "NOT walkable")
                    }
                }
            }
        } catch (t: Throwable) {
            appendLine("        FAILED  ${t::class.java.simpleName}: ${t.message?.take(400)}")
        }
        appendLine()
    }

    // ---------- plumbing ----------

    private fun infer(asset: String, bmp: Bitmap, w: Int, h: Int, outElems: Int): FloatArray =
        Interpreter(store.map(asset)).use { interp ->
            val output = ByteBuffer.allocateDirect(outElems * 4).order(ByteOrder.nativeOrder())
            interp.run(nhwcInput(bmp, w, h), output)
            output.rewind()
            FloatArray(outElems).also { output.asFloatBuffer().get(it) }
        }

    private companion object {
        const val YOLO = "yolov8n_fp32.tflite"
        const val MIDAS = "midas_small_fp32.tflite"
        const val SEGFORMER = "segformer_b0_cityscapes_fp32.tflite"
    }
}
