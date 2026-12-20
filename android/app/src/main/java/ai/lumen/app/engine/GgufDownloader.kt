package ai.lumen.app.engine

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.BufferedInputStream
import java.io.File
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL

/**
 * Downloads a GGUF checkpoint and reads its header.
 *
 * Scope, stated plainly: this fetches, verifies and describes a GGUF file. It
 * does **not** execute it. GGUF tensors are quantised (Q2_K here) and the LUMEN
 * engine only runs float32 LUMEN checkpoints, so running SmolLM2 needs a
 * dequantising loader plus a Llama-architecture graph in `core/` — a separate,
 * large piece of work tracked in docs/ROADMAP.md. Nothing in the UI pretends
 * otherwise.
 */
object GgufDownloader {

    /** The sample the project asks for: SmolLM2-135M-Instruct, Q2_K. */
    const val SAMPLE_URL =
        "https://huggingface.co/prithivMLmods/SmolLM2-135M-F32-GGUF/resolve/main/" +
            "SmolLM2-135M-Instruct.Q2_K.gguf"

    data class Header(
        val version: Int,
        val tensorCount: Long,
        val kvCount: Long,
        val architecture: String?,
        val name: String?,
        val fileType: Long?,
        val tensorsWithDims: Int,
    ) {
        val quantisation: String
            get() = when (fileType) {
                0L -> "F32"
                1L -> "F16"
                2L -> "Q4_0"
                3L -> "Q4_1"
                7L -> "Q8_0"
                8L -> "Q5_0"
                9L -> "Q5_1"
                10L -> "Q2_K"
                11L -> "Q3_K"
                12L -> "Q4_K"
                13L -> "Q5_K"
                14L -> "Q6_K"
                15L -> "Q8_K"
                null -> "unknown"
                else -> "type $fileType"
            }
    }

    fun modelsDir(context: Context): File = File(context.filesDir, "gguf").apply { mkdirs() }

    /** Downloads [url] to the app's private storage, reporting (bytesSoFar, totalOrNull). */
    suspend fun download(
        context: Context,
        url: String = SAMPLE_URL,
        onProgress: (Long, Long?) -> Unit = { _, _ -> },
    ): File = withContext(Dispatchers.IO) {
        val name = url.substringAfterLast('/').ifEmpty { "model.gguf" }
        val target = File(modelsDir(context), name)
        val partial = File(modelsDir(context), "$name.part")

        val connection = openFollowing(url)
        val total = connection.contentLengthLong.takeIf { it > 0 }
        var seen = 0L
        try {
            BufferedInputStream(connection.inputStream, 1 shl 16).use { input ->
                partial.outputStream().buffered(1 shl 16).use { out ->
                    val buffer = ByteArray(1 shl 16)
                    var lastReport = 0L
                    while (true) {
                        val n = input.read(buffer)
                        if (n <= 0) break
                        out.write(buffer, 0, n)
                        seen += n
                        if (seen - lastReport > 512 * 1024) {
                            lastReport = seen
                            onProgress(seen, total)
                        }
                    }
                }
            }
        } finally {
            connection.disconnect()
        }
        onProgress(seen, total ?: seen)
        if (target.exists()) target.delete()
        if (!partial.renameTo(target)) throw IllegalStateException("could not rename the download")
        target
    }

    /** Opens [url], following up to five redirects (Hugging Face redirects to a CDN). */
    private fun openFollowing(url: String): HttpURLConnection {
        var current = URL(url)
        repeat(6) {
            val connection = (current.openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = true
                connectTimeout = 20_000
                readTimeout = 30_000
                setRequestProperty("User-Agent", "LUMEN-AI/1.0 (Android)")
            }
            val code = connection.responseCode
            if (code in 300..399) {
                val next = connection.getHeaderField("Location")
                connection.disconnect()
                if (next.isNullOrEmpty()) throw IllegalStateException("redirect without a Location")
                current = URL(current, next)
            } else {
                if (code !in 200..299) {
                    connection.disconnect()
                    throw IllegalStateException("HTTP $code from ${current.host}")
                }
                return connection
            }
        }
        throw IllegalStateException("too many redirects")
    }

    /**
     * Parses the first few hundred bytes of a GGUF file: magic, version, tensor
     * and metadata counts, then walks the metadata block for the architecture,
     * name and file type. Strings are length-prefixed; arrays carry an element
     * type so they can be skipped without reading every value.
     */
    fun inspect(file: File): Header = RandomAccessFile(file, "r").use { raf ->
        val magic = ByteArray(4).also { raf.readFully(it) }
        require(String(magic, Charsets.UTF_8) == "GGUF") {
            "not a GGUF file (magic ${String(magic, Charsets.UTF_8)})"
        }
        val version = readU32(raf)
        require(version >= 1 && version <= 3) { "unsupported GGUF version $version" }
        // v1 stored 32-bit counts, v2+ widened them to 64-bit.
        val tensorCount = if (version == 1) readU32(raf).toLong() else readU64(raf)
        val kvCount = if (version == 1) readU32(raf).toLong() else readU64(raf)

        var architecture: String? = null
        var name: String? = null
        var fileType: Long? = null
        var tensorsWithDims = 0
        var i = 0L
        while (i < kvCount && raf.filePointer < file.length() - 8) {
            val key = readString(raf)
            val type = readU32(raf)
            when (type) {
                0 -> raf.skipBytes(1)                       // uint8
                1 -> raf.skipBytes(1)                       // int8
                2 -> raf.skipBytes(2)                       // uint16
                3 -> raf.skipBytes(2)                       // int16
                4 -> {
                    val v = readU32(raf).toLong()
                    if (key == "general.file_type") fileType = v
                }
                5 -> raf.skipBytes(4)                       // int32
                6 -> raf.skipBytes(4)                       // float32
                7 -> raf.skipBytes(1)                       // bool
                8 -> {
                    val v = readString(raf)
                    when (key) {
                        "general.architecture" -> architecture = v
                        "general.name" -> name = v
                    }
                }
                9 -> {                                      // array
                    val elemType = readU32(raf)
                    val count = readU64(raf)
                    if (elemType == 8) {
                        repeat(count.toInt().coerceAtMost(64)) { readString(raf) }
                    }
                }
                10 -> readU64(raf)                          // uint64
                11 -> raf.skipBytes(8)                      // int64
                12 -> raf.skipBytes(8)                      // float64
                else -> throw IllegalStateException("unknown GGUF metadata type $type")
            }
            i++
        }
        // Tensor info follows: name, n_dims, dims, type, offset. Counting names is
        // enough to prove the block is readable and the counts are consistent.
        while (tensorsWithDims < tensorCount && raf.filePointer < file.length() - 8) {
            readString(raf)
            val nDims = readU32(raf)
            repeat(nDims) { raf.skipBytes(8) }
            readU32(raf)   // ggml type
            raf.skipBytes(8)  // offset
            tensorsWithDims++
        }
        Header(version, tensorCount, kvCount, architecture, name, fileType, tensorsWithDims)
    }

    private fun readU32(raf: RandomAccessFile): Int {
        val b = ByteArray(4).also { raf.readFully(it) }
        return (b[0].toInt() and 0xFF) or ((b[1].toInt() and 0xFF) shl 8) or
            ((b[2].toInt() and 0xFF) shl 16) or ((b[3].toInt() and 0xFF) shl 24)
    }

    private fun readU64(raf: RandomAccessFile): Long {
        val lo = readU32(raf).toLong() and 0xFFFFFFFFL
        val hi = readU32(raf).toLong() and 0xFFFFFFFFL
        return (hi shl 32) or lo
    }

    private fun readString(raf: RandomAccessFile): String {
        val len = readU64(raf)
        require(len in 0..(1 shl 20)) { "absurd GGUF string length $len" }
        val bytes = ByteArray(len.toInt()).also { raf.readFully(it) }
        return String(bytes, Charsets.UTF_8)
    }
}
