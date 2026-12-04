package org.mitwpu.visionassist.core.telemetry

import kotlin.math.roundToInt

/**
 * What the device told the user during one detection run (FR-E5, UI-4).
 *
 * The spoken cue is gone the moment it is said. A user who wants to know what
 * they walked past, an examiner who wants evidence the device was doing
 * something, and anyone trying to work out why it said what it said all need
 * the run written down. This is that record.
 *
 * Only *announced* encounters are logged, not every detection. A frame at
 * four per second produces thousands of detections a minute, almost all of
 * them the same object seen again; the announcements are already de-duplicated
 * per track by the pipeline's speech rate limit, so they are the honest unit
 * of "things the user was told about".
 */
class SessionLog(private val capacity: Int = 2000) {

    /**
     * One thing the user was told about.
     *
     * @param subject what it was: "person", "vehicle approaching", "door"
     * @param phrase exactly what was spoken, so the report cannot drift from
     *   what the user actually heard
     * @param distanceMetres range when it was announced, NaN if it had none
     * @param azimuthDegrees bearing, negative left
     * @param atMillis milliseconds since the run started
     */
    data class Encounter(
        val subject: String,
        val phrase: String,
        val distanceMetres: Float,
        val azimuthDegrees: Float,
        val atMillis: Long,
    )

    private val items = ArrayList<Encounter>()
    private var startedNanos: Long? = null
    private var endedNanos: Long? = null

    /** Encounters dropped because the run outlasted [capacity]. */
    var overflowed: Int = 0
        private set

    val isRunning: Boolean get() = startedNanos != null && endedNanos == null

    fun start(nowNanos: Long) {
        items.clear()
        overflowed = 0
        startedNanos = nowNanos
        endedNanos = null
    }

    fun stop(nowNanos: Long) {
        if (startedNanos != null) endedNanos = nowNanos
    }

    fun record(
        subject: String,
        phrase: String,
        distanceMetres: Float,
        azimuthDegrees: Float,
        nowNanos: Long,
    ) {
        val began = startedNanos ?: return
        if (endedNanos != null) return
        if (items.size >= capacity) {
            // Keep the beginning rather than the end: the first time
            // something was seen is the interesting one, and a run long
            // enough to overflow is a run nobody will read to the bottom of.
            overflowed++
            return
        }
        items.add(
            Encounter(
                subject = subject,
                phrase = phrase,
                distanceMetres = distanceMetres,
                azimuthDegrees = azimuthDegrees,
                atMillis = (nowNanos - began) / 1_000_000L,
            )
        )
    }

    fun encounters(): List<Encounter> = items.toList()

    fun durationMillis(nowNanos: Long): Long {
        val began = startedNanos ?: return 0L
        return ((endedNanos ?: nowNanos) - began) / 1_000_000L
    }

    /**
     * Counts per subject, commonest first, with the nearest range each got to.
     *
     * The nearest approach is the summary figure that matters: that a person
     * was announced eleven times says little, that one of those was at a
     * metre says a lot.
     */
    fun summary(): List<Tally> = summarise(items)

    /**
     * The same tally, over encounters from anywhere — a run read back off
     * disk included. Kept here rather than stored alongside the record so
     * there is one definition of what a summary means.
     */
    fun summarise(encounters: List<Encounter>): List<Tally> = encounters
        .groupBy { it.subject }
        .map { (subject, group) ->
            Tally(
                subject = subject,
                count = group.size,
                nearestMetres = group.mapNotNull { it.distanceMetres.takeIf { d -> d.isFinite() } }
                    .minOrNull() ?: Float.NaN,
            )
        }
        .sortedWith(compareByDescending<Tally> { it.count }.thenBy { it.subject })

    data class Tally(val subject: String, val count: Int, val nearestMetres: Float)

    /** Plain-text report, for the screen and for `adb logcat` alike. */
    fun report(nowNanos: Long): String = buildString {
        val seconds = durationMillis(nowNanos) / 1000.0
        appendLine("Run length    %.0f s".format(seconds))
        appendLine("Announcements ${items.size}${if (overflowed > 0) " (+$overflowed not kept)" else ""}")
        appendLine()
        if (items.isEmpty()) {
            appendLine("Nothing was announced during this run.")
            return@buildString
        }
        appendLine("What was detected")
        for (t in summary()) {
            val near = if (t.nearestMetres.isFinite()) "nearest %.1f m".format(t.nearestMetres) else "no range"
            appendLine("  %-20s %3d x   %s".format(t.subject, t.count, near))
        }
        appendLine()
        appendLine("In order")
        for (e in items) {
            val at = "%d:%02d".format(e.atMillis / 60000, (e.atMillis % 60000) / 1000)
            val range = if (e.distanceMetres.isFinite()) "%.1f m".format(e.distanceMetres) else "   -  "
            appendLine("  %5s  %8s  %s".format(at, range, e.phrase))
        }
    }

    /** CSV for the report, so a run can leave the device (SI-5). */
    fun csv(): String = buildString {
        appendLine("at_ms,subject,distance_m,azimuth_deg,phrase")
        for (e in items) {
            val d = if (e.distanceMetres.isFinite()) "%.2f".format(e.distanceMetres) else ""
            appendLine(
                "${e.atMillis},\"${e.subject}\",$d,${e.azimuthDegrees.roundToInt()}," +
                    "\"${e.phrase.replace("\"", "'")}\""
            )
        }
    }
}
