package org.mitwpu.visionassist.android.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.view.View
import org.mitwpu.visionassist.core.domain.Cue
import org.mitwpu.visionassist.core.domain.CuePriority
import org.mitwpu.visionassist.core.domain.Detection
import org.mitwpu.visionassist.core.domain.Obstacle
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/**
 * Shows what the pipeline is seeing and deciding, in one view.
 *
 * The frame drawn here is the one handed to the models, not a separate
 * preview stream. A preview would look better and prove less: if the frame
 * reaching the detector is rotated, squashed or colour-swapped, that has to
 * be visible rather than hidden behind a correct-looking preview.
 *
 * Nothing here is an accessibility surface. The product output is audio; this
 * is for a sighted developer or examiner watching the pipeline work (UI-4).
 */
class PipelineView(context: Context) : View(context) {

    data class State(
        val frame: Bitmap? = null,
        val detections: List<Detection> = emptyList(),
        val obstacles: List<Obstacle> = emptyList(),
        val cues: List<Cue> = emptyList(),
        val lines: List<Pair<String, String>> = emptyList(),
        val banner: String? = null,
        val bannerBad: Boolean = false,
        /**
         * The last thing the device said out loud.
         *
         * Shown large, because it is the only line on this screen that
         * describes the product rather than the machinery: it is what the
         * user heard, and it lets anyone watching over a shoulder check the
         * device against the room without reading the diagnostics.
         */
        val lastSpoken: String? = null,
    )

    /**
     * Pixels at the bottom reserved for whatever is drawn over this view.
     *
     * The stop control sits on the bottom edge, and the panel below would
     * otherwise run underneath it, hiding the last two readings.
     */
    @Volatile
    var bottomInsetPx: Int = 0
        set(value) {
            field = value
            postInvalidateOnAnimation()
        }

    @Volatile private var state = State()

    fun show(s: State) {
        state = s
        postInvalidateOnAnimation()
    }

    private val framePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val box = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val label = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 26f
        isFakeBoldText = true
    }
    private val key = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF8A8F98.toInt()
        textSize = 30f
        typeface = android.graphics.Typeface.MONOSPACE
    }
    private val value = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 30f
        typeface = android.graphics.Typeface.MONOSPACE
    }
    private val headline = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 40f
        isFakeBoldText = true
    }
    private val dim = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF14161A.toInt() }
    private val panel = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF1C1F26.toInt() }
    private val spokenPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF9AF0C0.toInt()
        textSize = 52f
        isFakeBoldText = true
    }
    private val spokenBg = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF12231B.toInt() }

    /** Cue colours double as the obstacle colours, so a box matches its cue. */
    private fun colourOf(p: CuePriority): Int = when (p) {
        CuePriority.CRITICAL -> 0xFFFF4D4F.toInt()
        CuePriority.ELEVATED -> 0xFFFFA940.toInt()
        CuePriority.ROUTINE -> 0xFF4DA3FF.toInt()
        CuePriority.INFORMATIONAL -> 0xFF8A8F98.toInt()
    }

    override fun onDraw(canvas: Canvas) {
        val s = state
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), dim)

        val pad = 24f
        // The frame keeps its aspect ratio and takes the upper ~55%; the rest
        // is the decision panel, which is the part worth reading.
        val frameH = height * 0.55f
        val dest = RectF(pad, pad, width - pad, frameH)

        val bmp = s.frame
        if (bmp != null) {
            val scale = min(dest.width() / bmp.width, dest.height() / bmp.height)
            val w = bmp.width * scale
            val h = bmp.height * scale
            val left = dest.left + (dest.width() - w) / 2
            val top = dest.top + (dest.height() - h) / 2
            val target = RectF(left, top, left + w, top + h)
            canvas.drawBitmap(bmp, null, target, framePaint)
            drawDetections(canvas, target, s)
        } else {
            canvas.drawText("waiting for the camera…", pad + 16f, dest.centerY(), headline)
        }

        val spokenH = drawLastSpoken(canvas, frameH + pad, pad, s)
        drawPanel(canvas, frameH + pad + spokenH, s)
    }

    private fun drawDetections(canvas: Canvas, target: RectF, s: State) {
        // Obstacles carry distance but not boxes; detections carry boxes but
        // not distance. Pair them by order, which holds because fusion maps
        // one obstacle per detection before filtering.
        s.detections.forEachIndexed { i, d ->
            val o = s.obstacles.getOrNull(i)
            val cue = s.cues.firstOrNull { c -> o != null && c.trackId == o.trackId }
            val colour = cue?.let { colourOf(it.priority) } ?: 0xFF5A6070.toInt()

            val r = RectF(
                target.left + d.box.left * target.width(),
                target.top + d.box.top * target.height(),
                target.left + d.box.right * target.width(),
                target.top + d.box.bottom * target.height(),
            )
            box.color = colour
            canvas.drawRect(r, box)

            val text = buildString {
                append(d.cls.name.lowercase())
                if (o != null && o.distanceMetres.isFinite()) append(" %.1fm".format(o.distanceMetres))
                append(" %.0f%%".format(d.confidence * 100))
            }
            // A box touching the top of the frame would otherwise put its
            // label off-screen, which is where it is needed most.
            val tw = label.measureText(text)
            val above = r.top - 34f >= target.top
            val ly = if (above) r.top else r.top + 34f
            val lx = r.left.coerceAtMost(target.right - tw - 16f)
            fill.color = colour
            canvas.drawRect(lx, ly - 34f, lx + tw + 16f, ly, fill)
            canvas.drawText(text, lx + 8f, ly - 10f, label)
        }
    }

    /**
     * The last utterance, across the full width. Returns the height used, so
     * the diagnostics panel starts below it.
     */
    private fun drawLastSpoken(canvas: Canvas, top: Float, pad: Float, s: State): Float {
        val said = s.lastSpoken?.takeIf { it.isNotBlank() } ?: return 0f
        val h = 84f
        canvas.drawRect(pad, top, width - pad, top + h, spokenBg)

        // Shrink to fit rather than clip: the distance is at the end of the
        // sentence, and a truncated "person on your left, 3 me" has lost the
        // part that was worth saying.
        var size = 52f
        spokenPaint.textSize = size
        val room = width - 2 * pad - 32f
        while (spokenPaint.measureText(said) > room && size > 26f) {
            size -= 2f
            spokenPaint.textSize = size
        }
        canvas.drawText(said, pad + 16f, top + h / 2 + size / 3f, spokenPaint)
        return h + 8f
    }

    private fun drawPanel(canvas: Canvas, top: Float, s: State) {
        val pad = 24f
        val floor = height - pad - bottomInsetPx
        canvas.drawRect(pad, top, width - pad, floor, panel)

        var y = top + 60f
        val x = pad + 28f

        s.banner?.let {
            fill.color = if (s.bannerBad) 0xFF4A1D1F.toInt() else 0xFF1D3A4A.toInt()
            canvas.drawRect(pad, top, width - pad, top + 68f, fill)
            headline.color = if (s.bannerBad) 0xFFFF7875.toInt() else 0xFF69C0FF.toInt()
            headline.textSize = 30f
            canvas.drawText(it, x, top + 44f, headline)
            headline.color = Color.WHITE
            headline.textSize = 40f
            y = top + 68f + 52f
        }

        // Bearing arc: where the cues are, which is the one thing the audio
        // is trying to convey.
        if (s.cues.isNotEmpty()) {
            val cx = width / 2f
            val cy = y + 96f
            val radius = 76f
            box.color = 0xFF3A4050.toInt()
            box.strokeWidth = 3f
            canvas.drawArc(RectF(cx - radius, cy - radius, cx + radius, cy + radius), 200f, 140f, false, box)
            for (c in s.cues) {
                val a = Math.toRadians((c.azimuthDegrees - 90.0).coerceIn(-180.0, 180.0))
                val px = cx + radius * cos(a).toFloat()
                val py = cy + radius * sin(a).toFloat()
                fill.color = colourOf(c.priority)
                canvas.drawCircle(px, py, 13f, fill)
            }
            fill.color = 0xFF5A6070.toInt()
            canvas.drawCircle(cx, cy, 5f, fill)
            canvas.drawText("bearing", cx - key.measureText("bearing") / 2, cy + 36f, key)
            y = cy + 104f
        }

        for ((k, v) in s.lines) {
            canvas.drawText(k, x, y, key)
            canvas.drawText(v, x + 230f, y, value)
            y += 46f
            if (y > floor - 20f) break
        }

        if (s.cues.isEmpty() && s.frame != null) {
            value.color = 0xFF8A8F98.toInt()
            canvas.drawText("no cue — nothing in range worth reporting", x, y + 16f, value)
            value.color = Color.WHITE
        }
    }
}
