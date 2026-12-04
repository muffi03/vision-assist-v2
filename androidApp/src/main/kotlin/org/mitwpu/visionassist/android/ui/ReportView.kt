package org.mitwpu.visionassist.android.ui

import android.content.Context
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.util.TypedValue
import android.view.Gravity
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.TextView
import org.mitwpu.visionassist.android.R
import org.mitwpu.visionassist.core.telemetry.SessionLog

/**
 * A run, laid out to be read (UI-4).
 *
 * The first version printed [SessionLog.report] into one monospace block.
 * That is the right format for a log file and the wrong one for a screen:
 * everything carried the same weight, so the two figures that matter — how
 * many of a thing, and how close the nearest one came — sat at the same size
 * as the timestamps.
 *
 * This renders from the structured encounters rather than from that text, so
 * the screen and the file cannot drift apart: both are views onto the same
 * data, neither is parsed from the other.
 *
 * Typography does the work. Proportional type for headings and subjects
 * because it reads faster; monospace kept only for the time and distance
 * columns, where digits lining up is the whole point. Large sizes
 * throughout: the sighted reader is often a partially sighted one.
 */
class ReportView(context: Context) : LinearLayout(context) {

    private val density = resources.displayMetrics.density
    private fun dp(v: Int) = (v * density).toInt()

    private val colText = context.getColor(R.color.va_text)
    private val colMuted = context.getColor(R.color.va_muted)
    private val colAccent = context.getColor(R.color.va_accent)
    private val colSurface = context.getColor(R.color.va_surface)

    init {
        orientation = VERTICAL
    }

    /**
     * @param title when the run happened, already formatted
     * @param savedTo path of the CSV, or null when it was not written
     */
    fun render(
        title: String,
        durationMillis: Long,
        encounters: List<SessionLog.Encounter>,
        summary: List<SessionLog.Tally>,
        savedTo: String?,
    ) {
        removeAllViews()

        addView(heading(title, 24f, colText))
        addView(
            heading(
                "%s  ·  %d announcement%s".format(
                    duration(durationMillis),
                    encounters.size,
                    if (encounters.size == 1) "" else "s",
                ),
                15f, colMuted,
            ).also { (it.layoutParams as MarginLayoutParams).bottomMargin = dp(18) }
        )

        if (encounters.isEmpty()) {
            addView(
                heading("Nothing was announced during this run.", 16f, colMuted)
            )
            return
        }

        addView(sectionLabel("WHAT WAS DETECTED"))
        summary.forEach { addView(summaryRow(it)) }

        addView(sectionLabel("IN ORDER").also { (it.layoutParams as MarginLayoutParams).topMargin = dp(22) })
        encounters.forEach { addView(timelineRow(it)) }

        savedTo?.let {
            addView(sectionLabel("SAVED TO").also { v -> (v.layoutParams as MarginLayoutParams).topMargin = dp(22) })
            addView(
                TextView(context).apply {
                    text = it
                    setTextColor(colMuted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                    typeface = Typeface.MONOSPACE
                    setTextIsSelectable(true)
                    layoutParams = row().also { p -> p.bottomMargin = dp(8) }
                }
            )
        }
    }

    /** Subject, how many times, and how close the nearest one came. */
    private fun summaryRow(t: SessionLog.Tally) = LinearLayout(context).apply {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        background = card()
        setPadding(dp(14), dp(12), dp(14), dp(12))
        layoutParams = row().also { it.bottomMargin = dp(8) }

        addView(
            TextView(context).apply {
                text = t.subject
                setTextColor(colText)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f)
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            },
            LinearLayout.LayoutParams(0, WRAP, 1f),
        )
        addView(
            TextView(context).apply {
                // The count is the headline figure, so it gets the accent.
                text = "${t.count}x"
                setTextColor(colAccent)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f)
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                gravity = Gravity.END
            },
            LinearLayout.LayoutParams(dp(54), WRAP),
        )
        addView(
            TextView(context).apply {
                text = if (t.nearestMetres.isFinite()) "nearest %.1f m".format(t.nearestMetres) else "—"
                setTextColor(colMuted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
                gravity = Gravity.END
            },
            LinearLayout.LayoutParams(dp(112), WRAP),
        )
    }

    /** One announcement: when, how far, and exactly what was said. */
    private fun timelineRow(e: SessionLog.Encounter) = LinearLayout(context).apply {
        orientation = HORIZONTAL
        setPadding(dp(4), dp(7), dp(4), dp(7))
        layoutParams = row()

        addView(
            TextView(context).apply {
                text = "%d:%02d".format(e.atMillis / 60000, (e.atMillis % 60000) / 1000)
                setTextColor(colMuted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
                // Monospace here and in the distance column only: these are
                // the two that need to line up down the page.
                typeface = Typeface.MONOSPACE
            },
            LinearLayout.LayoutParams(dp(50), WRAP),
        )
        addView(
            TextView(context).apply {
                text = if (e.distanceMetres.isFinite()) "%.1fm".format(e.distanceMetres) else "  –"
                setTextColor(if (e.distanceMetres.isFinite()) colAccent else colMuted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
                typeface = Typeface.MONOSPACE
                gravity = Gravity.END
            },
            LinearLayout.LayoutParams(dp(58), WRAP),
        )
        addView(
            TextView(context).apply {
                text = e.phrase
                setTextColor(colText)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
                setPadding(dp(12), 0, 0, 0)
            },
            LinearLayout.LayoutParams(0, WRAP, 1f),
        )
    }

    private fun sectionLabel(text: String) = TextView(context).apply {
        this.text = text
        setTextColor(colMuted)
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
        letterSpacing = 0.12f
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        layoutParams = row().also { it.bottomMargin = dp(8) }
    }

    private fun heading(text: String, sizeSp: Float, colour: Int) = TextView(context).apply {
        this.text = text
        setTextColor(colour)
        setTextSize(TypedValue.COMPLEX_UNIT_SP, sizeSp)
        typeface = Typeface.create(
            if (sizeSp >= 20f) "sans-serif-medium" else "sans-serif", Typeface.NORMAL,
        )
        layoutParams = row().also { it.bottomMargin = dp(4) }
    }

    private fun card() = GradientDrawable().apply {
        setColor(colSurface)
        cornerRadius = dp(10).toFloat()
    }

    private fun row() = LayoutParams(MATCH, WRAP)

    private companion object {
        const val MATCH = ViewGroup.LayoutParams.MATCH_PARENT
        const val WRAP = ViewGroup.LayoutParams.WRAP_CONTENT

        /** "54 s", "2 min 14 s" — units a reader does not have to convert. */
        fun duration(ms: Long): String {
            val total = ms / 1000
            return if (total < 60) "$total s" else "${total / 60} min ${total % 60} s"
        }
    }
}
