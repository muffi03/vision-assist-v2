package org.mitwpu.visionassist.core.telemetry

/**
 * Latency instrumentation (PF-9, FR-A5, FR-E3).
 *
 * NFR-P1 is stated at p95, not mean, and that choice drives this design: a
 * pipeline with a good average and a heavy tail is unsafe, because the tail is
 * where a warning arrives after the user has already reached the obstacle.
 * Percentiles therefore have to be measured directly rather than inferred from
 * a running mean.
 *
 * Reservoir is bounded so a 15-minute soak run (FR-E6) cannot grow memory
 * without limit.
 */
class LatencyRecorder(private val capacity: Int = 4096) {

    enum class Stage { CAPTURE, DETECT, DEPTH, SEGMENT, FUSE, AUDIO, GLASS_TO_AUDIO }

    private val samples = HashMap<Stage, DoubleArray>()
    private val counts = HashMap<Stage, Int>()

    fun record(stage: Stage, millis: Double) {
        val buf = samples.getOrPut(stage) { DoubleArray(capacity) }
        val n = counts.getOrDefault(stage, 0)
        buf[n % capacity] = millis
        counts[stage] = n + 1
    }

    /** Convenience for the end-to-end measurement NFR-P1 is written against. */
    fun recordGlassToAudio(capturedAtNanos: Long, audioStartNanos: Long) {
        record(Stage.GLASS_TO_AUDIO, (audioStartNanos - capturedAtNanos) / 1_000_000.0)
    }

    /**
     * Nearest-rank percentile: the smallest value at or below which at least
     * `p` percent of samples fall.
     *
     * Uses `ceil(p/100 * n) - 1` rather than truncating `p/100 * (n-1)`. The
     * truncating form under-reports on small sample counts — with 10 samples it
     * returns the 9th-largest as p95 instead of the largest. For a latency
     * budget that error points the wrong way: it reports the pipeline as faster
     * than it is, and NFR-P1 is a safety bound, not a performance boast.
     */
    fun percentile(stage: Stage, p: Double): Double? {
        val n = counts.getOrDefault(stage, 0)
        if (n == 0) return null
        val size = minOf(n, capacity)
        val sorted = samples[stage]!!.copyOf(size).apply { sort() }
        val rank = kotlin.math.ceil((p / 100.0) * size).toInt()
        return sorted[(rank - 1).coerceIn(0, size - 1)]
    }

    fun p50(stage: Stage): Double? = percentile(stage, 50.0)
    fun p95(stage: Stage): Double? = percentile(stage, 95.0)
    fun count(stage: Stage): Int = counts.getOrDefault(stage, 0)

    /** One CSV row per stage, matching the harness schema (FR-E7). */
    fun toCsvRows(configId: String): List<String> =
        Stage.entries.mapNotNull { stage ->
            val p50 = p50(stage) ?: return@mapNotNull null
            val p95 = p95(stage) ?: return@mapNotNull null
            "$configId,${stage.name},${count(stage)},${"%.3f".format(p50)},${"%.3f".format(p95)}"
        }

    fun reset() {
        samples.clear()
        counts.clear()
    }

    companion object {
        const val CSV_HEADER = "config_id,stage,samples,p50_ms,p95_ms"
    }
}
