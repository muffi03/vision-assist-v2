package org.mitwpu.visionassist.android

import android.content.Context
import android.graphics.BitmapFactory
import android.os.Build
import android.util.Log
import org.mitwpu.visionassist.android.perception.Accelerator
import org.mitwpu.visionassist.android.perception.BitmapFrame
import org.mitwpu.visionassist.android.perception.ModelStore
import org.mitwpu.visionassist.android.perception.PriorityAcceleratorArbiter
import org.mitwpu.visionassist.android.perception.TfLiteDepthEstimator
import org.mitwpu.visionassist.android.perception.TfLiteGroundSegmenter
import org.mitwpu.visionassist.android.perception.TfLiteObstacleDetector
import org.mitwpu.visionassist.core.domain.CaptureTime
import org.mitwpu.visionassist.core.perception.PerceptionModel
import java.io.File
import org.mitwpu.visionassist.core.perception.ADE20K

/**
 * Times each model on each available backend (FR-E2, FR-E4, FR-E5, SI-5).
 *
 * NFR-P1 is the requirement the whole project stands on and it has never been
 * measured, because an emulator runs TFLite on CPU however the delegate is
 * configured. This exists so that the moment a real device is attached the
 * comparison is one command, not an afternoon.
 *
 * Every row records the backend that actually ran, which is not always the one
 * requested: a delegate can fail to load, or load and then refuse the graph.
 * A row that claimed NNAPI while running on CPU would quietly invalidate the
 * comparison it exists to support.
 */
class AcceleratorBenchmark(private val context: Context) {

    private data class Row(
        val model: String,
        val variant: String,
        val sizeMb: Double,
        val requested: Accelerator,
        val actual: Accelerator,
        val p50: Double,
        val p95: Double,
        val note: String?,
    )

    fun run(sample: String, iterations: Int = 15): String = buildString {
        val bmp = context.assets.open(sample).use { BitmapFactory.decodeStream(it) }
        if (bmp == null) {
            appendLine("  could not decode $sample")
            return@buildString
        }
        val frame = BitmapFrame(bmp, CaptureTime(0L))
        val store = ModelStore(context)
        val arbiter = PriorityAcceleratorArbiter()

        appendLine("device   ${Build.MODEL}  (${Build.SUPPORTED_ABIS.firstOrNull()}, API ${Build.VERSION.SDK_INT})")
        appendLine("sample   $sample, $iterations timed iterations after warm-up")
        appendLine()

        val rows = ArrayList<Row>()
        for (acc in Accelerator.entries) {
            for (spec in SPECS) {
                rows.add(time(spec, acc, store, arbiter, frame, iterations))
            }
        }

        appendLine("%-10s %-5s %6s %-6s %-6s %8s %8s".format(
            "model", "var", "MB", "asked", "ran", "p50 ms", "p95 ms"))
        for (r in rows) {
            appendLine(
                "%-10s %-5s %6.1f %-6s %-6s %8.1f %8.1f".format(
                    r.model, r.variant, r.sizeMb, r.requested.name, r.actual.name, r.p50, r.p95,
                )
            )
        }

        // The detector runs every frame, so its best time is the critical path
        // that NFR-P1 is actually bounded by (FR-B4 lets the other two lag).
        val bestDetector = rows.filter { it.model == "detector" && !it.p95.isNaN() }.minByOrNull { it.p95 }
        if (bestDetector != null) {
            appendLine()
            appendLine("critical path: detector %s on %s, p95 %.0f ms (NFR-P1 allows 250 ms)".format(
                bestDetector.variant, bestDetector.actual.name, bestDetector.p95))
        }

        val notes = rows.mapNotNull { it.note }.distinct()
        if (notes.isNotEmpty()) {
            appendLine()
            appendLine("fallbacks:")
            notes.forEach { appendLine("  $it") }
        }

        // SI-5: CSV to device storage, pullable with adb.
        val csv = File(context.getExternalFilesDir(null), "accelerator-benchmark.csv")
        runCatching {
            csv.writeText(
                buildString {
                    appendLine(
                        "device,abi,api,model,variant,size_mb,requested,actual,samples," +
                            "p50_ms,p95_ms,note"
                    )
                    for (r in rows) {
                        appendLine(
                            listOf(
                                Build.MODEL, Build.SUPPORTED_ABIS.firstOrNull() ?: "?",
                                Build.VERSION.SDK_INT, r.model, r.variant, "%.2f".format(r.sizeMb),
                                r.requested, r.actual,
                                iterations, "%.3f".format(r.p50), "%.3f".format(r.p95),
                                // Why a row fell back or failed is the result,
                                // not an aside; quoted because it contains commas.
                                "\"" + (r.note?.replace("\"", "'") ?: "") + "\"",
                            ).joinToString(",")
                        )
                    }
                }
            )
            appendLine()
            appendLine("csv      ${csv.absolutePath}")
        }.onFailure { appendLine("  csv write failed: ${it.message}") }

        if (Build.MODEL.contains("sdk", ignoreCase = true) ||
            Build.FINGERPRINT.contains("generic", ignoreCase = true)
        ) {
            appendLine()
            appendLine("NOTE     this is an emulator. NNAPI falls back to CPU and the GPU")
            appendLine("         delegate runs on SwiftShader, so these timings say nothing")
            appendLine("         about phone performance. NFR-P1 remains unmeasured.")
        }
    }

    private fun time(
        spec: Spec,
        acc: Accelerator,
        store: ModelStore,
        arbiter: PriorityAcceleratorArbiter,
        frame: BitmapFrame,
        iterations: Int,
    ): Row {
        var model: PerceptionModel? = null
        val sizeMb = store.sizeOf(spec.asset) / 1e6
        return try {
            val m = spec.build(store, arbiter, acc)
            model = m
            val actual = spec.acceleratorOf(m)
            val note = spec.noteOf(m)

            // The first invoke pays delegate init and graph compilation, which
            // would otherwise be charged to the first measured run.
            repeat(2) { spec.invoke(m, frame) }

            val samples = DoubleArray(iterations)
            for (i in 0 until iterations) {
                val t0 = System.nanoTime()
                spec.invoke(m, frame)
                samples[i] = (System.nanoTime() - t0) / 1e6
            }
            samples.sort()
            Row(spec.name, spec.variant, sizeMb, acc, actual,
                percentile(samples, 50.0), percentile(samples, 95.0), note)
        } catch (t: Throwable) {
            Log.w(TAG, "${spec.name} on $acc failed", t)
            Row(spec.name, spec.variant, sizeMb, acc, acc, Double.NaN, Double.NaN,
                "${spec.name}/${spec.variant}/$acc failed: ${t::class.java.simpleName}: ${t.message?.take(100)}")
        } finally {
            runCatching { model?.close() }
        }
    }

    /** Nearest-rank, matching LatencyRecorder so figures are comparable. */
    private fun percentile(sorted: DoubleArray, p: Double): Double {
        if (sorted.isEmpty()) return Double.NaN
        val rank = Math.ceil(p / 100.0 * sorted.size).toInt().coerceIn(1, sorted.size)
        return sorted[rank - 1]
    }

    private class Spec(
        val name: String,
        val variant: String,
        val asset: String,
        val build: (ModelStore, PriorityAcceleratorArbiter, Accelerator) -> PerceptionModel,
        val invoke: (PerceptionModel, BitmapFrame) -> Unit,
        val acceleratorOf: (PerceptionModel) -> Accelerator,
        val noteOf: (PerceptionModel) -> String?,
    )

    private companion object {
        const val TAG = "AccelBench"

        /**
         * Every (model, variant) the sweep covers.
         *
         * FR-B5 makes a compressed variant a configuration change rather than
         * a code change, which is what lets this enumerate them. int8 is
         * absent: those exports take quantised input, and the preprocessing
         * path here emits float32, so they need a separate input encoder
         * before they can be timed honestly.
         */
        val SPECS = listOf(
            detector("fp32", "yolov8n_fp32.tflite"),
            // onnx2tf's own float16 output, kept in the sweep because its
            // failure is the finding: float16 I/O that no CPU kernel accepts.
            detector("fp16-bad", "yolov8n_fp16.tflite"),
            // Proper post-training fp16: float32 I/O, float16 weights.
            detector("fp16", "yolov8n_fp16-ptq.tflite"),
            // Same weights, smaller input. The detector runs every frame, so
            // this is the only lever on the critical path that does not need
            // a different architecture: FLOPs fall with the square of the
            // edge, and 416 keeps the stride-32 head at 13x13.
            detector("fp32-416", "yolov8n_416_fp32.tflite", 416),
            // Both levers at once: the GPU only takes the detector as fp16,
            // and 416 is a quarter fewer FLOPs than 640.
            detector("fp16-416", "yolov8n_416_fp16-ptq.tflite", 416),
            depth("fp32", "midas_small_fp32.tflite"),
            depth("fp16", "midas_small_fp16.tflite"),
            // Cityscapes has 19 output channels, not ADE's 150. Timing these
            // with the ADE stride swept 8x the real output and made both
            // rows report the same number; these are cost-only rows anyway,
            // since the walkable mapping below reads ADE's label order.
            segmenter("fp32", "segformer_b0_cityscapes_fp32.tflite",
                TfLiteGroundSegmenter.CITYSCAPES_CLASSES),
            segmenter("fp16", "segformer_b0_cityscapes_fp16.tflite",
                TfLiteGroundSegmenter.CITYSCAPES_CLASSES),
            // What the live pipeline actually runs. ADE20K carries 150
            // classes against Cityscapes' 19, so its output tensor is ~8x
            // larger and it is the stage that sets the frame budget; timing
            // only the Cityscapes variant measured a model we no longer ship.
            segmenter("ade-fp32", "segformer_b0_ade_fp32.tflite"),
        )

        private fun detector(
            v: String,
            asset: String,
            side: Int = TfLiteObstacleDetector.SIDE,
        ) = Spec("detector", v, asset,
            { s, a, acc -> TfLiteObstacleDetector("yolov8n-$v", s.map(asset), a, acc, side) },
            { m, f -> (m as TfLiteObstacleDetector).detect(f) },
            { (it as TfLiteObstacleDetector).accelerator },
            { (it as TfLiteObstacleDetector).acceleratorNote })

        private fun depth(v: String, asset: String) = Spec("depth", v, asset,
            { s, a, acc -> TfLiteDepthEstimator("midas-small-$v", s.map(asset), a, acc) },
            { m, f -> (m as TfLiteDepthEstimator).estimate(f) },
            { (it as TfLiteDepthEstimator).accelerator },
            { (it as TfLiteDepthEstimator).acceleratorNote })

        private fun segmenter(
            v: String,
            asset: String,
            classes: Int = TfLiteGroundSegmenter.ADE_CLASSES,
        ) = Spec("segmenter", v, asset,
            { s, a, acc -> TfLiteGroundSegmenter("segformer-b0-$v", s.map(asset), a, acc, classes) },
            { m, f -> (m as TfLiteGroundSegmenter).segment(f) },
            { (it as TfLiteGroundSegmenter).accelerator },
            { (it as TfLiteGroundSegmenter).acceleratorNote })
    }
}
