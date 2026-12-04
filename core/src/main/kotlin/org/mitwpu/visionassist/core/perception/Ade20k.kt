package org.mitwpu.visionassist.core.perception

import org.mitwpu.visionassist.core.domain.BoundingBox
import org.mitwpu.visionassist.core.domain.Detection
import org.mitwpu.visionassist.core.domain.ObstacleClass

/**
 * ADE20K labels, and the hazards they reveal that no detector can (FR-B8).
 *
 * FR-B8 names nine obstacle classes. COCO supplies five, and Cityscapes
 * recovered only pole, which left door and stairs permanently out of reach —
 * the two hazards a cane finds latest and a wrong step costs most.
 *
 * ADE20K has both, so the segmenter can answer a question the detector
 * cannot. It also keeps doing the job the Cityscapes model was doing: floor,
 * road, sidewalk and earth are the walkable surface, so this replaces that
 * model rather than joining it, which matters when three models already
 * contend for one accelerator (C-2).
 */

/** The 150 ADE20K classes, in label order. */
val ADE20K: List<String> = (
        "wall building sky floor tree ceiling road bed windowpane grass " +
        "cabinet sidewalk person earth door table mountain plant curtain " +
        "chair car water painting sofa shelf house sea mirror rug field " +
        "armchair seat fence desk rock wardrobe lamp bathtub railing " +
        "cushion base box column signboard chest_of_drawers counter sand " +
        "sink skyscraper fireplace refrigerator grandstand path stairs " +
        "runway case pool_table pillow screen_door stairway river bridge " +
        "bookcase blind coffee_table toilet flower book hill bench " +
        "countertop stove palm kitchen_island computer swivel_chair boat " +
        "bar arcade_machine hovel bus towel light truck tower chandelier " +
        "awning streetlight booth television_receiver airplane dirt_track " +
        "apparel pole land bannister escalator ottoman bottle buffet " +
        "poster stage van ship fountain conveyer_belt canopy washer " +
        "plaything swimming_pool stool barrel basket waterfall tent bag " +
        "minibike cradle oven ball food step tank trade_name microwave " +
        "pot animal bicycle lake dishwasher screen blanket sculpture hood " +
        "sconce vase traffic_light tray ashcan fan pier crt_screen plate " +
        "monitor bulletin_board shower radiator glass clock flag "
    ).trim().split(" ")

/** Surfaces a person may walk on (FR-B3). */
val ADE_WALKABLE: Set<String> = setOf("floor", "road", "sidewalk", "earth", "path", "runway")

/**
 * Label groups worth reporting as obstacles, and what they map to.
 *
 * Deliberately narrow. A segmenter will label a wall, a ceiling and the sky
 * in every frame, and reporting them would bury the hazards that matter —
 * the first product principle is that silence is a feature. These are the
 * classes whose presence ahead changes what the user does.
 */
val ADE_HAZARDS: Map<String, ObstacleClass> = mapOf(
    // The FR-B8 gaps COCO could never fill.
    "door" to ObstacleClass.DOOR,
    "screen_door" to ObstacleClass.DOOR,
    "stairs" to ObstacleClass.STAIRS,
    "stairway" to ObstacleClass.STAIRS,
    "step" to ObstacleClass.STAIRS,
    "escalator" to ObstacleClass.STAIRS,

    // Slender vertical obstructions, which are the head-height hazards a
    // cane sweeps straight past.
    "pole" to ObstacleClass.POLE,
    "column" to ObstacleClass.POLE,
    "streetlight" to ObstacleClass.POLE,
    "railing" to ObstacleClass.POLE,
    "traffic_light" to ObstacleClass.POLE,

    // Fixed furniture at body height.
    "bench" to ObstacleClass.CHAIR,
    "chair" to ObstacleClass.CHAIR,
    "armchair" to ObstacleClass.CHAIR,
    "sofa" to ObstacleClass.CHAIR,
    "table" to ObstacleClass.TABLE,
    "desk" to ObstacleClass.TABLE,

    // Things that move.
    "person" to ObstacleClass.PERSON,
    "car" to ObstacleClass.VEHICLE,
    "truck" to ObstacleClass.VEHICLE,
    "bus" to ObstacleClass.VEHICLE,
    "van" to ObstacleClass.VEHICLE,
    "minibike" to ObstacleClass.BICYCLE,
    "bicycle" to ObstacleClass.BICYCLE,
)

/**
 * Turns a label map into obstacles.
 *
 * One obstacle per class, from the bounding box of that class's pixels. Two
 * doors side by side therefore merge into one, which is a real limitation and
 * an acceptable one here: the cue conveys "a door, that way, that far", and
 * two adjacent doors warrant one such cue rather than two competing ones.
 * Separating them needs connected components, which costs a pass the frame
 * budget does not have.
 *
 * @param margins per-pixel gap between the best and second-best logit
 * @param minFraction smallest share of the frame a class must occupy. Below
 *   this it is more likely a mislabelled edge than an obstacle, and a false
 *   urgent alert costs more than several missed low-risk ones.
 * @param minMargin how decisively a region must be labelled before it is
 *   believed. Dense segmentation labels every pixel regardless of how
 *   uncertain it is, so this is what stands in for a detector's confidence.
 *
 *   The value is low because margin is not comparable across classes. A
 *   person scores above 3 — people look like nothing else — while a real
 *   door measured 0.4 to 1.6 on this device, because a door, a wall and a
 *   windowpane are genuinely similar to the model. A threshold set from the
 *   person's margin rejects every door. Coverage and shape carry most of the
 *   discrimination here; margin only rejects the weakest noise.
 */
/**
 * What the label map contained and how each candidate fared, for diagnosis.
 *
 * A rejected hazard is invisible otherwise: "no door" and "a door that missed
 * the margin threshold by 0.2" look identical in the output, and they call
 * for opposite responses.
 */
data class LabelAudit(
    val label: String,
    val coverage: Float,
    val margin: Float,
    val verdict: String,
)

/** Populated by the most recent [hazardsFromLabels] call. */
@Volatile
var lastAudit: List<LabelAudit> = emptyList()
    private set

/**
 * Turns a dense label map into hazard detections (FR-B8).
 *
 * @param sourceAspect width/height of the camera frame the mask was made
 *   from. The mask is a fixed 512x384 and the frame is stretched to fill it,
 *   so shape in mask pixels is not shape in the world — see [maskToWorldRatio].
 */
fun hazardsFromLabels(
    labels: ByteArray,
    margins: FloatArray,
    width: Int,
    height: Int,
    sourceAspect: Float = width.toFloat() / height,
    minFraction: Float = 0.03f,
    minMargin: Float = 0.5f,
): List<Detection> {
    val total = width * height
    val minPixels = (total * minFraction).toInt().coerceAtLeast(1)

    // Anisotropy between the mask and the frame it came from. The encoder
    // scales the camera frame to fill 512x384 without preserving aspect, so a
    // portrait frame is squashed vertically by about this much. Comparing a
    // region's height against its width in mask pixels therefore answers a
    // question about the mask, not about the world: a door measured 0.84 tall
    // by 0.83 wide here, which read as "not a door", was 1.8 times taller
    // than wide in the room.
    val maskToWorldRatio = (width.toFloat() / height) / sourceAspect

    val out = ArrayList<Detection>()
    val audit = ArrayList<LabelAudit>()
    val seen = BooleanArray(total)
    val stack = IntArray(total)

    // Per-class totals, for the audit lines about labels that never formed a
    // region big enough to consider.
    val classPixels = IntArray(ADE20K.size)
    val classMargin = DoubleArray(ADE20K.size)
    for (p in 0 until total) {
        val k = labels[p].toInt() and 0xFF
        if (k < ADE20K.size && ADE20K[k] in ADE_HAZARDS) {
            classPixels[k]++
            classMargin[k] += margins[p]
        }
    }
    val reported = HashSet<Int>()

    for (seed in 0 until total) {
        if (seen[seed]) continue
        val k = labels[seed].toInt() and 0xFF
        if (k >= ADE20K.size) continue
        val name = ADE20K[k]
        val cls = ADE_HAZARDS[name] ?: continue

        // One region at a time, not one class at a time. Accumulating a
        // bounding box over every pixel of a class merges two doors on
        // opposite walls into one box spanning both — which fails every shape
        // test and, worse, would aim the cue at the wall between them.
        var count = 0
        var marginSum = 0.0
        var left = width
        var right = -1
        var top = height
        var bottom = -1

        var sp = 0
        stack[sp++] = seed
        seen[seed] = true
        while (sp > 0) {
            val q = stack[--sp]
            val x = q % width
            val y = q / width
            count++
            marginSum += margins[q]
            if (x < left) left = x
            if (x > right) right = x
            if (y < top) top = y
            if (y > bottom) bottom = y

            // Four-connectivity: diagonals would bridge separate regions
            // through a single touching corner. Written out rather than
            // factored into a helper, because this runs about 800,000 times
            // per frame and a helper returning anything allocates.
            var n: Int
            if (x > 0) {
                n = q - 1
                if (!seen[n] && (labels[n].toInt() and 0xFF) == k) { seen[n] = true; stack[sp++] = n }
            }
            if (x < width - 1) {
                n = q + 1
                if (!seen[n] && (labels[n].toInt() and 0xFF) == k) { seen[n] = true; stack[sp++] = n }
            }
            if (y > 0) {
                n = q - width
                if (!seen[n] && (labels[n].toInt() and 0xFF) == k) { seen[n] = true; stack[sp++] = n }
            }
            if (y < height - 1) {
                n = q + width
                if (!seen[n] && (labels[n].toInt() and 0xFF) == k) { seen[n] = true; stack[sp++] = n }
            }
        }

        val cov = count.toFloat() / total
        val mgn = (marginSum / count).toFloat()
        val first = reported.add(k)

        if (count < minPixels) {
            if (first && classPixels[k] >= minPixels) {
                // The class covers enough of the frame but no single region
                // does: scattered label noise, which is worth distinguishing
                // from a class that simply is not there.
                audit.add(
                    LabelAudit(
                        name, classPixels[k].toFloat() / total,
                        (classMargin[k] / classPixels[k]).toFloat(),
                        "scattered — largest patch %.1f%% of frame".format(cov * 100),
                    )
                )
            } else if (first) {
                audit.add(LabelAudit(name, cov, mgn, "too small (<%.0f%%)".format(minFraction * 100)))
            }
            continue
        }

        // Segmentation always labels every pixel, so unlike a detector it can
        // never answer "nothing". The margin between the winning logit and
        // the runner-up is what separates a confident call from the model's
        // least-bad guess, and without it a dark rectangular laptop lid reads
        // as a door with full confidence.
        if (mgn < minMargin) {
            audit.add(LabelAudit(name, cov, mgn, "margin %.1f < %.1f".format(mgn, minMargin)))
            continue
        }

        val boxW = (right + 1 - left)
        val boxH = (bottom + 1 - top)
        val fill = count.toFloat() / (boxW * boxH)

        // A door, a stairway and a wall are solid things: their pixels fill
        // most of the box around them. A ragged scatter that happens to span
        // a door-shaped area does not, and this is the test that catches it —
        // the old aspect check was doing this job by accident, and doing it
        // to real doors as well.
        if (fill < MIN_FILL) {
            audit.add(LabelAudit(name, cov, mgn, "patchy — fills %.0f%% of its box".format(fill * 100)))
            continue
        }

        val w = boxW.toFloat() / width
        val h = boxH.toFloat() / height
        // Corrected into world proportions before being judged as a shape.
        val tallness = (h / w) * maskToWorldRatio

        // A door is a tall opening. Something labelled door that is wider
        // than it is tall is something else wearing the label.
        if (cls == ObstacleClass.DOOR && tallness < MIN_DOOR_TALLNESS) {
            audit.add(
                LabelAudit(name, cov, mgn, "wider than tall (%.2f:1 in the room)".format(tallness))
            )
            continue
        }

        out.add(
            Detection(
                cls = cls,
                box = BoundingBox(
                    left = left.toFloat() / width,
                    top = top.toFloat() / height,
                    right = (right + 1).toFloat() / width,
                    bottom = (bottom + 1).toFloat() / height,
                ),
                // Blends how much of the frame the region occupies with how
                // decisively it was labelled. Not a probability, and not
                // presented as one.
                confidence = (0.25f + 0.5f * cov.coerceAtMost(1f) + 0.05f * mgn).coerceAtMost(0.95f),
            )
        )
        audit.add(LabelAudit(name, cov, mgn, "ACCEPTED as ${cls.name.lowercase()}"))
    }
    lastAudit = audit.sortedByDescending { it.coverage }
    return out
}

/** Share of its bounding box a region must occupy to count as a solid thing. */
private const val MIN_FILL = 0.45f

/**
 * How many times taller than wide a door must be, in world proportions.
 *
 * Only just taller: a doorway seen from close up is cropped by the frame, and
 * one seen at an angle is foreshortened, so demanding a textbook 2:1 rejects
 * exactly the doors a user is about to walk through.
 */
private const val MIN_DOOR_TALLNESS = 1.15f
