package org.mitwpu.visionassist.android

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.util.Log
import android.view.Gravity
import android.widget.ScrollView
import android.widget.TextView
import org.mitwpu.visionassist.android.perception.ModelStore
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.system.measureNanoTime
import org.mitwpu.visionassist.core.perception.ADE20K

/**
 * First on-device milestone: prove the converted models load and run here.
 *
 * This deliberately does nothing else. Capture, fusion and audio all arrive
 * later; the single question this build answers is whether the artefacts
 * validated on the workstation behave the same way on an Android runtime.
 * If they do not, everything downstream would be built on sand.
 *
 * Models are memory-mapped rather than copied to storage, which is why they
 * ship uncompressed. Debug builds read them from app-private external storage
 * (see ModelStore) to keep them out of the build; release builds bundle them
 * in the APK per SI-4. Each check reports which path it used.
 */
class ModelCheckActivity : Activity() {

    private val store by lazy { ModelStore(this) }

    /**
     * [expectedIn] / [expectedOut] are the shapes the host-side converter
     * validated. Reporting what the device says is not enough: a silent layout
     * flip or a dropped upsample would still read as a plausible shape. The
     * check only passes if the device agrees with the workstation.
     */
    private data class Check(
        val asset: String,
        val label: String,
        val expectedIn: IntArray,
        val expectedOut: IntArray,
    )

    private val checks = listOf(
        Check(
            "yolov8n_fp32.tflite", "YOLOv8n — detection (FR-B1)",
            expectedIn = intArrayOf(1, 640, 640, 3),
            expectedOut = intArrayOf(1, 84, 8400),
        ),
        Check(
            "midas_small_fp32.tflite", "MiDaS small — depth (FR-B2)",
            expectedIn = intArrayOf(1, 256, 256, 3),
            expectedOut = intArrayOf(1, 256, 256),
        ),
        Check(
            // Replaces the DeepLabV3 named in FR-B3, which is VOC-trained and
            // has no ground class. Output is full-resolution 19-class
            // Cityscapes logits: the 1/4-res upsample is baked into the graph.
            "segformer_b0_ade_fp32.tflite", "SegFormer-B0 ADE20K — ground, doors, stairs (FR-B3, FR-B8)",
            expectedIn = intArrayOf(1, 384, 512, 3),
            expectedOut = intArrayOf(1, 384, 512, 150),
        ),
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val view = TextView(this).apply {
            setBackgroundColor(Color.WHITE)
            setTextColor(Color.BLACK)
            textSize = 13f
            setPadding(36, 48, 36, 48)
            gravity = Gravity.TOP
            typeface = android.graphics.Typeface.MONOSPACE
        }
        setContentView(ScrollView(this).apply { addView(view) })

        val header = buildString {
            appendLine("Vision Assist v2 — on-device model check")
            appendLine("─".repeat(34))
            appendLine()
            appendLine("device   ${android.os.Build.MODEL}")
            appendLine("abi      ${android.os.Build.SUPPORTED_ABIS.firstOrNull()}")
            appendLine("api      ${android.os.Build.VERSION.SDK_INT}")
            appendLine()
        }
        emit(view, header)
        emit(view, "running ${checks.size} check(s)…\n\n")

        // Inference must never run on the main thread. A single fp32 640×640
        // pass is tens to hundreds of milliseconds on a phone and seconds on an
        // emulator — enough to trip an ANR, and enough to stall the audio path
        // once the real pipeline lands. The worker here is the same shape the
        // capture thread will take.
        Thread({
            val shapes = checks.joinToString("") { report(it) }

            // Shapes alone would still pass with scrambled weights or swapped
            // colour channels. This runs the same photograph the host smoke
            // test used and checks the outputs mean something.
            val smoke = buildString {
                appendLine("─".repeat(34))
                appendLine("image smoke test (vs research/convert/smoke_test.py)")
                appendLine()
                append(
                    try {
                        ImageSmokeCheck(this@ModelCheckActivity).run(SAMPLE)
                    } catch (t: Throwable) {
                        "  FAILED  ${t::class.java.simpleName}: ${t.message?.take(400)}\n"
                    }
                )
            }

            val endToEnd = buildString {
                appendLine("─".repeat(34))
                appendLine("end-to-end pipeline on a fixed image")
                appendLine()
                append(
                    try {
                        StillPipelineCheck(this@ModelCheckActivity).run(SAMPLE)
                    } catch (t: Throwable) {
                        "  FAILED  ${t::class.java.simpleName}: ${t.message?.take(400)}\n"
                    }
                )
            }

            val bench = buildString {
                appendLine("─".repeat(34))
                appendLine("accelerator benchmark (FR-E2, FR-E4, FR-E5)")
                appendLine()
                append(
                    try {
                        AcceleratorBenchmark(this@ModelCheckActivity).run(SAMPLE)
                    } catch (t: Throwable) {
                        "  FAILED  ${t::class.java.simpleName}: ${t.message?.take(400)}\n"
                    }
                )
            }

            val results = shapes + smoke + endToEnd + bench
            runOnUiThread { view.text = header + results }
            results.lineSequence().forEach { Log.i(TAG, it) }
            Log.i(TAG, "=== model check complete ===")
        }, "model-check").start()
    }

    /**
     * Writes to the view and mirrors to logcat, so a run is readable over adb
     * without a screenshot. The benchmark harness (FR-E*) reads these lines.
     */
    private fun emit(view: TextView, text: String) {
        view.append(text)
        text.lineSequence().forEach { Log.i(TAG, it) }
    }

    private fun report(check: Check): String = buildString {
        appendLine(check.label)
        try {
            val model = store.map(check.asset)
            val sizeMb = store.sizeOf(check.asset) / 1e6

            // A single interpreter, default delegate. NNAPI and GPU come later,
            // once there is a baseline to compare them against.
            Interpreter(model).use { interpreter ->
                val inTensor = interpreter.getInputTensor(0)
                val outTensor = interpreter.getOutputTensor(0)

                // Sized from the tensors themselves, so a shape change can
                // never be masked by a buffer that was hard-coded to match.
                val input = ByteBuffer
                    .allocateDirect(inTensor.numBytes())
                    .order(ByteOrder.nativeOrder())
                val output = ByteBuffer
                    .allocateDirect(outTensor.numBytes())
                    .order(ByteOrder.nativeOrder())

                // warm-up: first invoke pays delegate init, which would
                // otherwise be charged to the measured run
                interpreter.run(input, output)

                output.rewind()
                val nanos = measureNanoTime { interpreter.run(input, output) }

                val inOk = inTensor.shape().contentEquals(check.expectedIn)
                val outOk = outTensor.shape().contentEquals(check.expectedOut)

                appendLine("  loaded    ${"%.1f".format(sizeMb)} MB from ${store.sourceOf(check.asset)}")
                appendLine("  input     ${shapeLine(inTensor.shape(), check.expectedIn, inOk)}  ${inTensor.dataType()}")
                appendLine("  output    ${shapeLine(outTensor.shape(), check.expectedOut, outOk)}  ${outTensor.dataType()}")
                appendLine("  inference ${"%.1f".format(nanos / 1e6)} ms  (CPU, no delegate)")
                appendLine("  STATUS    ${if (inOk && outOk) "OK" else "SHAPE MISMATCH"}")
            }
        } catch (t: Throwable) {
            appendLine("  STATUS    FAILED")
            appendLine("  ${t::class.java.simpleName}: ${t.message?.take(400)}")
        }
        appendLine()
    }

    /** Shows the device's shape, and what was expected when they differ. */
    private fun shapeLine(actual: IntArray, expected: IntArray, ok: Boolean): String =
        if (ok) actual.joinToString("×")
        else "${actual.joinToString("×")}  ≠ expected ${expected.joinToString("×")}"


    private companion object {
        const val TAG = "ModelCheck"
        const val SAMPLE = "street.jpg"
    }
}
