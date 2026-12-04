package org.mitwpu.visionassist.android.storage

import android.content.Context
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import org.mitwpu.visionassist.core.telemetry.SessionLog
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Past runs, kept on the device and listed by when they happened (UI-4, SI-5).
 *
 * Two files per run, deliberately:
 *
 *  - a JSON record the app reads back, because parsing a format we wrote for
 *    humans is how a report starts disagreeing with the run it describes;
 *  - a CSV beside it, because the point of recording a run is that it can
 *    leave the device and be opened in something else.
 *
 * The run id is its timestamp, so the directory sorts chronologically and a
 * file pulled off the device still says when it was made.
 */
class RunStore(context: Context) {

    private val dir: File = File(context.getExternalFilesDir(null), "runs").apply { mkdirs() }

    /** Enough to list a run without reading its encounters back. */
    data class RunMeta(
        val id: String,
        val startedAt: Date,
        val durationMillis: Long,
        val announcements: Int,
        /** Commonest subjects, for the one-line preview in the list. */
        val headline: String,
    )

    data class SavedRun(val meta: RunMeta, val encounters: List<SessionLog.Encounter>)

    fun save(log: SessionLog, nowNanos: Long, startedAt: Date = Date()): RunMeta? = runCatching {
        val id = ID_FORMAT.format(startedAt)
        val encounters = log.encounters()
        val tallies = log.summary()
        val meta = RunMeta(
            id = id,
            startedAt = startedAt,
            durationMillis = log.durationMillis(nowNanos),
            announcements = encounters.size,
            headline = tallies.take(3).joinToString(", ") { "${it.subject} x${it.count}" },
        )

        File(dir, "$id.json").writeText(
            JSONObject().apply {
                put("id", id)
                put("started_at", startedAt.time)
                put("duration_ms", meta.durationMillis)
                put("headline", meta.headline)
                put(
                    "encounters",
                    JSONArray().apply {
                        encounters.forEach { e ->
                            put(
                                JSONObject().apply {
                                    put("subject", e.subject)
                                    put("phrase", e.phrase)
                                    // JSON has no NaN, so absence is absence.
                                    if (e.distanceMetres.isFinite()) put("distance_m", e.distanceMetres.toDouble())
                                    put("azimuth_deg", e.azimuthDegrees.toDouble())
                                    put("at_ms", e.atMillis)
                                }
                            )
                        }
                    },
                )
            }.toString()
        )
        File(dir, "$id.csv").writeText(log.csv())
        meta
    }.onFailure { Log.w(TAG, "could not save the run: ${it.message}") }.getOrNull()

    /** Newest first, which is the order anyone looking for a run wants. */
    fun list(): List<RunMeta> = runCatching {
        dir.listFiles { f -> f.extension == "json" }
            ?.mapNotNull { readMeta(it) }
            ?.sortedByDescending { it.startedAt.time }
            ?: emptyList()
    }.getOrDefault(emptyList())

    fun load(id: String): SavedRun? = runCatching {
        val file = File(dir, "$id.json")
        val meta = readMeta(file) ?: return null
        val root = JSONObject(file.readText())
        val array = root.optJSONArray("encounters") ?: JSONArray()
        val encounters = (0 until array.length()).map { i ->
            val o = array.getJSONObject(i)
            SessionLog.Encounter(
                subject = o.optString("subject"),
                phrase = o.optString("phrase"),
                distanceMetres = if (o.has("distance_m")) o.getDouble("distance_m").toFloat()
                else Float.NaN,
                azimuthDegrees = o.optDouble("azimuth_deg", 0.0).toFloat(),
                atMillis = o.optLong("at_ms"),
            )
        }
        SavedRun(meta, encounters)
    }.onFailure { Log.w(TAG, "could not read run $id: ${it.message}") }.getOrNull()

    /** Where a run's CSV lives, for telling the user what to pull. */
    fun csvPath(id: String): String = File(dir, "$id.csv").absolutePath

    private fun readMeta(file: File): RunMeta? = runCatching {
        val o = JSONObject(file.readText())
        RunMeta(
            id = o.getString("id"),
            startedAt = Date(o.getLong("started_at")),
            durationMillis = o.optLong("duration_ms"),
            announcements = o.optJSONArray("encounters")?.length() ?: 0,
            headline = o.optString("headline"),
        )
    }.getOrNull()

    companion object {
        private const val TAG = "RunStore"

        /** Sorts chronologically as text, and is legible in a file listing. */
        private val ID_FORMAT = SimpleDateFormat("yyyy-MM-dd_HH-mm-ss", Locale.US)

        /** How a run is named on screen. */
        val LABEL_FORMAT = SimpleDateFormat("d MMM yyyy, h:mm a", Locale.getDefault())
    }
}
