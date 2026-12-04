package org.mitwpu.visionassist.android.ui

import android.content.Context
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.mitwpu.visionassist.android.R
import org.mitwpu.visionassist.android.storage.RunStore
import org.mitwpu.visionassist.core.telemetry.SessionLog

/**
 * The app's chrome: a start screen, the running view, a report, and the runs
 * that came before it (UI-1, UI-4).
 *
 * Four screens in one activity rather than four activities, because the
 * pipeline owns a camera, three interpreters and an audio track — handing all
 * of that across an activity boundary to show a list of text would be a lot
 * of lifecycle for no benefit.
 *
 * ## Built for someone who cannot see it
 *
 * The controls are deliberately crude. A blind user cannot aim at a button,
 * so on the start screen the *entire screen* starts a run — anywhere is a hit
 * — and the visible rectangle exists for the sighted person setting the
 * device up. Text is large and high-contrast for partially sighted users,
 * every control carries a contentDescription for TalkBack, and the canvas
 * view is marked unimportant for accessibility so a screen reader does not
 * try to describe a bitmap of boxes.
 *
 * While running, the stop control is a bar across the bottom edge rather than
 * the whole screen: stopping by accident is worse than taking a moment to
 * find it, and a screen edge is findable by touch.
 */
class Shell(
    private val context: Context,
    private val pipelineView: PipelineView,
    private val onStart: () -> Unit,
    private val onStop: () -> Unit,
    private val onOpenHistory: () -> Unit,
    private val onOpenRun: (String) -> Unit,
    private val onBackToStart: () -> Unit,
) {

    enum class Screen { IDLE, RUNNING, REPORT, HISTORY }

    private val density = context.resources.displayMetrics.density
    private fun dp(v: Int) = (v * density).toInt()

    // Not named `background`: inside a View's apply block that resolves to
    // View.background, which is a Drawable, and the colour silently loses.
    private val bgColour = context.getColor(R.color.va_background)
    private val surface = context.getColor(R.color.va_surface)
    private val textColour = context.getColor(R.color.va_text)
    private val muted = context.getColor(R.color.va_muted)

    // ---- start screen -------------------------------------------------

    private val startButton = bigButton(R.string.start_detection, R.color.va_start) { onStart() }

    private val historyButton = Button(context).apply {
        text = context.getString(R.string.previous_runs)
        contentDescription = context.getString(R.string.previous_runs)
        setTextColor(textColour)
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f)
        isAllCaps = false
        background = GradientDrawable().apply {
            setColor(surface)
            cornerRadius = dp(10).toFloat()
        }
        setOnClickListener { onOpenHistory() }
    }

    private val idlePanel = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        gravity = Gravity.CENTER
        setBackgroundColor(bgColour)
        setPadding(dp(24), dp(24), dp(24), dp(24))
        addView(logo(dp(128)), LinearLayout.LayoutParams(dp(128), dp(128)).also {
            it.gravity = Gravity.CENTER_HORIZONTAL
            it.bottomMargin = dp(12)
        })
        addView(
            text(context.getString(R.string.app_name), 34f, textColour, medium = true)
                .apply { gravity = Gravity.CENTER },
            wrap().also { it.bottomMargin = dp(10) },
        )
        addView(
            text(context.getString(R.string.start_hint), 17f, muted)
                .apply { gravity = Gravity.CENTER },
            wrap().also { it.bottomMargin = dp(36) },
        )
        addView(startButton, LinearLayout.LayoutParams(MATCH, dp(140)))
        addView(historyButton, LinearLayout.LayoutParams(MATCH, dp(66)).also { it.topMargin = dp(16) })
        // The whole screen starts a run. The history button sits on top of it
        // and consumes its own taps, so it stays reachable.
        isClickable = true
        contentDescription = context.getString(R.string.start_detection)
        setOnClickListener { onStart() }
    }

    // ---- running ------------------------------------------------------

    private val stopBar = FrameLayout(context).apply {
        addView(
            bigButton(R.string.stop_detection, R.color.va_stop) { onStop() },
            FrameLayout.LayoutParams(MATCH, dp(104)),
        )
    }

    // ---- report -------------------------------------------------------

    private val reportView = ReportView(context)

    private val reportAction = bigButton(R.string.start_again, R.color.va_start) { onStart() }

    /**
     * The way out that is not "do it again".
     *
     * Without this the only control on a finished run restarts the camera,
     * so a user who stopped in order to read the report had no way to reach
     * anything else without leaving the app.
     */
    private val reportSecondary = Button(context).apply {
        text = context.getString(R.string.previous_runs)
        contentDescription = context.getString(R.string.previous_runs)
        setTextColor(textColour)
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f)
        isAllCaps = false
        background = GradientDrawable().apply {
            setColor(surface)
            cornerRadius = dp(10).toFloat()
        }
        setOnClickListener { onOpenHistory() }
    }

    private val reportPanel = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        setBackgroundColor(bgColour)
        setPadding(dp(20), dp(26), dp(20), dp(16))
        addView(brandBar(), LinearLayout.LayoutParams(MATCH, WRAP).also { it.bottomMargin = dp(14) })
        addView(
            ScrollView(context).apply { addView(reportView, ViewGroup.LayoutParams(MATCH, WRAP)) },
            LinearLayout.LayoutParams(MATCH, 0, 1f).also { it.bottomMargin = dp(14) },
        )
        addView(reportAction, LinearLayout.LayoutParams(MATCH, dp(104)))
        addView(
            reportSecondary,
            LinearLayout.LayoutParams(MATCH, dp(60)).also { it.topMargin = dp(10) },
        )
    }

    // ---- history ------------------------------------------------------

    private val historyList = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }

    private val historyPanel = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        setBackgroundColor(bgColour)
        setPadding(dp(20), dp(26), dp(20), dp(16))
        addView(brandBar(), LinearLayout.LayoutParams(MATCH, WRAP).also { it.bottomMargin = dp(14) })
        addView(
            text(context.getString(R.string.previous_runs), 24f, textColour, medium = true),
            wrap().also { it.bottomMargin = dp(16) },
        )
        addView(
            ScrollView(context).apply { addView(historyList, ViewGroup.LayoutParams(MATCH, WRAP)) },
            LinearLayout.LayoutParams(MATCH, 0, 1f).also { it.bottomMargin = dp(14) },
        )
        addView(
            bigButton(R.string.back, R.color.va_surface) { onBackToStart() },
            LinearLayout.LayoutParams(MATCH, dp(86)),
        )
    }

    // ---- root ---------------------------------------------------------

    val root: FrameLayout = FrameLayout(context).apply {
        setBackgroundColor(bgColour)
        addView(pipelineView, FrameLayout.LayoutParams(MATCH, MATCH))
        addView(stopBar, FrameLayout.LayoutParams(MATCH, WRAP).also { it.gravity = Gravity.BOTTOM })
        addView(reportPanel, FrameLayout.LayoutParams(MATCH, MATCH))
        addView(historyPanel, FrameLayout.LayoutParams(MATCH, MATCH))
        addView(idlePanel, FrameLayout.LayoutParams(MATCH, MATCH))
    }

    init {
        // A canvas of boxes and numbers; TalkBack has nothing to say about it
        // and should not interrupt the spoken cues trying.
        pipelineView.importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        // The stop bar is drawn over the view, so the view needs to know not
        // to put readings underneath it.
        pipelineView.bottomInsetPx = dp(104)
        show(Screen.IDLE)
    }

    fun show(screen: Screen) {
        current = screen
        idlePanel.visibility = vis(screen == Screen.IDLE)
        reportPanel.visibility = vis(screen == Screen.REPORT)
        historyPanel.visibility = vis(screen == Screen.HISTORY)
        stopBar.visibility = vis(screen == Screen.RUNNING)
        pipelineView.visibility = vis(screen == Screen.RUNNING)
    }

    /**
     * @param live true for the run that just finished, false when reading an
     *   old one back — which changes only what the bottom control does, since
     *   "Start again" is wrong when you arrived here from the history list.
     */
    fun showReport(
        title: String,
        durationMillis: Long,
        encounters: List<SessionLog.Encounter>,
        summary: List<SessionLog.Tally>,
        savedTo: String?,
        live: Boolean,
    ) {
        reportView.render(title, durationMillis, encounters, summary, savedTo)
        val labelRes = if (live) R.string.start_again else R.string.back
        reportAction.text = context.getString(labelRes)
        reportAction.contentDescription = context.getString(labelRes)
        reportAction.setBackgroundColor(
            context.getColor(if (live) R.color.va_start else R.color.va_surface)
        )
        reportAction.setOnClickListener { if (live) onStart() else onOpenHistory() }
        // Reading an old run, the primary control already goes back to the
        // list, so a second button saying the same thing is noise.
        reportSecondary.visibility = vis(live)
        show(Screen.REPORT)
    }

    /** Which screen is showing, so the activity can route the back button. */
    var current: Screen = Screen.IDLE
        private set

    fun showHistory(runs: List<RunStore.RunMeta>) {
        historyList.removeAllViews()
        if (runs.isEmpty()) {
            historyList.addView(
                text("No runs yet. Start a detection and stop it to record one.", 16f, muted),
                LinearLayout.LayoutParams(MATCH, WRAP),
            )
        } else {
            runs.forEach { historyList.addView(runRow(it)) }
        }
        show(Screen.HISTORY)
    }

    /** One past run: when it was, and what it saw. */
    private fun runRow(meta: RunStore.RunMeta) = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        background = GradientDrawable().apply {
            setColor(surface)
            cornerRadius = dp(12).toFloat()
        }
        setPadding(dp(16), dp(14), dp(16), dp(14))
        layoutParams = LinearLayout.LayoutParams(MATCH, WRAP).also { it.bottomMargin = dp(10) }

        val occurred = RunStore.LABEL_FORMAT.format(meta.startedAt)
        val detail = "%s  ·  %d announcement%s".format(
            durationWords(meta.durationMillis),
            meta.announcements,
            if (meta.announcements == 1) "" else "s",
        )
        addView(text(occurred, 19f, textColour, medium = true), LinearLayout.LayoutParams(MATCH, WRAP))
        addView(text(detail, 14f, muted), LinearLayout.LayoutParams(MATCH, WRAP))
        if (meta.headline.isNotBlank()) {
            addView(
                text(meta.headline, 14f, context.getColor(R.color.va_accent)),
                LinearLayout.LayoutParams(MATCH, WRAP),
            )
        }

        isClickable = true
        contentDescription = "Run of $occurred, $detail"
        setOnClickListener { onOpenRun(meta.id) }
    }

    // ---- helpers ------------------------------------------------------

    /**
     * The mark on its own. Decorative, so it is hidden from screen readers:
     * the app's name is already announced by the text beside it, and a second
     * "Vision Assist v2" would just be in the way.
     */
    private fun logo(size: Int) = ImageView(context).apply {
        setImageResource(R.drawable.ic_logo)
        contentDescription = null
        importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        layoutParams = ViewGroup.LayoutParams(size, size)
    }

    /** Small mark plus wordmark, for the top of the secondary screens. */
    private fun brandBar() = LinearLayout(context).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        addView(logo(dp(30)), LinearLayout.LayoutParams(dp(30), dp(30)))
        addView(
            text(context.getString(R.string.app_name), 15f, muted),
            LinearLayout.LayoutParams(WRAP, WRAP).also { it.leftMargin = dp(10) },
        )
    }

    private fun text(s: String, sizeSp: Float, colour: Int, medium: Boolean = false) =
        TextView(context).apply {
            text = s
            setTextColor(colour)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, sizeSp)
            if (medium) typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        }

    private fun bigButton(labelRes: Int, colourRes: Int, onClick: () -> Unit) =
        Button(context).apply {
            text = context.getString(labelRes)
            contentDescription = context.getString(labelRes)
            setTextColor(0xFFFFFFFF.toInt())
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 26f)
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            setBackgroundColor(context.getColor(colourRes))
            isAllCaps = false
            setOnClickListener { onClick() }
        }

    private fun wrap() = LinearLayout.LayoutParams(MATCH, WRAP)

    private fun vis(on: Boolean) = if (on) View.VISIBLE else View.GONE

    private companion object {
        const val MATCH = ViewGroup.LayoutParams.MATCH_PARENT
        const val WRAP = ViewGroup.LayoutParams.WRAP_CONTENT

        fun durationWords(ms: Long): String {
            val total = ms / 1000
            return if (total < 60) "$total s" else "${total / 60} min ${total % 60} s"
        }
    }
}
