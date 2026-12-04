package org.mitwpu.visionassist.android.perception

import android.content.Context
import java.io.File
import java.io.FileInputStream
import java.io.FileNotFoundException
import java.nio.ByteBuffer
import java.nio.channels.FileChannel

/**
 * Resolves a model by name, preferring one pushed to device storage over one
 * bundled in the APK.
 *
 * Bundling is what ships (SI-4). Bundling is also what made the edit-build-run
 * loop unusable: the three fp32 models are 94 MB, and Gradle repackages all of
 * them on every source change, which measured at ten minutes against three
 * seconds for the compile itself. Pushing them once to app-private external
 * storage takes the payload out of the build entirely.
 *
 *     adb push models/tflite/<name>.tflite \
 *         /sdcard/Android/data/org.mitwpu.visionassist/files/models/
 *
 * Both paths are memory-mapped, so nothing is copied into the heap either way
 * and NFR-P6 behaviour is unchanged. [sourceOf] reports which path was taken
 * so a benchmark run can never quietly attribute numbers to the wrong one.
 */
class ModelStore(private val context: Context) {

    private fun pushed(name: String): File? =
        context.getExternalFilesDir(DIR)?.let { File(it, name) }?.takeIf { it.isFile }

    /** "device" when the model was pushed over adb, "apk" when bundled. */
    fun sourceOf(name: String): String = if (pushed(name) != null) "device" else "apk"

    /** Memory-maps the model. Nothing is copied to storage or onto the heap. */
    fun map(name: String): ByteBuffer {
        pushed(name)?.let { f ->
            return FileInputStream(f).use { it.channel.map(FileChannel.MapMode.READ_ONLY, 0, f.length()) }
        }
        return try {
            context.assets.openFd(name).use { fd ->
                FileInputStream(fd.fileDescriptor).use {
                    it.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                }
            }
        } catch (e: FileNotFoundException) {
            // Debug builds do not bundle the models, so a fresh checkout hits
            // this before anything has been pushed. A bare FileNotFoundException
            // names the asset and nothing else; say what to actually do.
            throw IllegalStateException(
                "$name is neither pushed to the device nor bundled in this APK. Run:\n" +
                    "  adb push models/tflite/$name ${externalDir()}/",
                e,
            )
        }
    }

    /** The on-device directory models are pushed to, for error messages. */
    private fun externalDir(): String =
        context.getExternalFilesDir(DIR)?.absolutePath
            ?: "/sdcard/Android/data/${context.packageName}/files/$DIR"

    /** Bytes of the mapped model, for reporting. */
    fun sizeOf(name: String): Long =
        pushed(name)?.length()
            ?: runCatching { context.assets.openFd(name).use { it.declaredLength } }.getOrDefault(0L)

    private companion object {
        const val DIR = "models"
    }
}
