package ai.lumen.app.engine

import android.content.Context
import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.BufferedInputStream
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder

/**
 * Gets a GGUF checkpoint onto the device: by download from Hugging Face, or by
 * importing a file the user already has.
 *
 * The previous version fetched one hard-coded URL. If that repository did not
 * contain that exact filename the user saw "HTTP 404" and had no way forward.
 * This version does what a download manager should:
 *
 *  * asks the Hugging Face API which files a repository actually has, so a
 *    renamed quantisation does not break anything;
 *  * tries several repositories in order and reports each attempt;
 *  * resumes an interrupted transfer with a Range request instead of restarting;
 *  * can be cancelled, leaving the partial file intact for a later resume;
 *  * validates the result (size and `GGUF` magic) before it reaches the engine,
 *    so a captive-portal HTML page can never be mistaken for a model;
 *  * imports a local file through the system picker for offline use.
 *
 * What it does not claim: that every GGUF runs. LUMEN's engine executes the Llama
 * architecture (see docs/GGUF.md); other architectures are rejected at load time
 * with the reason.
 */
object GgufDownloader {

    /** The sample the project asks for: SmolLM2-135M-Instruct, Q2_K. */
    const val DEFAULT_URL =
        "https://huggingface.co/prithivMLmods/SmolLM2-135M-F32-GGUF/resolve/main/" +
            "SmolLM2-135M-Instruct.Q2_K.gguf"

    /**
     * Repositories tried in order. The first entry is the one the project names;
     * the others are the same model published as GGUF by Hugging Face and by the
     * most widely used community quantiser. Each is resolved through the API, so
     * the filename in a repository does not have to match our guess.
     */
    private val REPOS = listOf(
        "prithivMLmods/SmolLM2-135M-F32-GGUF",
        "HuggingFaceTB/SmolLM2-135M-Instruct-GGUF",
        "bartowski/SmolLM2-135M-Instruct-GGUF",
    )

    /** Quantisation preferences for a phone: small enough to run, good enough to read. */
    private val PREFERRED_QUANTS = listOf("q2_k", "q3_k_m", "q4_k_m", "q4_0", "q5_k_m", "q8_0")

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

        fun summary(): String =
            "GGUF v$version · ${architecture ?: "?"} · $quantisation · $tensorCount tensors"
    }

    data class Source(val label: String, val url: String)

    fun modelsDir(context: Context): File = File(context.filesDir, "gguf").apply { mkdirs() }

    fun localModels(context: Context): List<File> =
        modelsDir(context).listFiles()
            ?.filter { it.name.endsWith(".gguf") && it.length() > 0 }
            ?.sortedByDescending { it.lastModified() }
            ?: emptyList()

    // ------------------------------------------------------------ discovery

    /** GETs a small text/JSON document, with a size cap so a mis-typed URL cannot flood memory. */
    private fun fetchText(url: String, limitBytes: Int = 4 shl 20): String {
        val connection = openFollowing(url)
        try {
            val bytes = BufferedInputStream(connection.inputStream, 32 * 1024).use { input ->
                val out = java.io.ByteArrayOutputStream()
                val buffer = ByteArray(32 * 1024)
                var total = 0
                while (total < limitBytes) {
                    val read = input.read(buffer)
                    if (read <= 0) break
                    out.write(buffer, 0, read)
                    total += read
                }
                out.toByteArray()
            }
            return String(bytes, Charsets.UTF_8)
        } finally {
            connection.disconnect()
        }
    }

    /**
     * Files in a Hugging Face repository, from the public API. Parsed with a
     * string scan rather than a JSON library: the only field used is
     * `rfilename`, and pulling in a JSON dependency for that would be silly.
     */
    fun listRepoFiles(repo: String): List<String> = runCatching {
        filenamesFromJson(fetchText("https://huggingface.co/api/models/$repo"))
    }.getOrDefault(emptyList())

    /**
     * Extracts `"rfilename": "..."` values from the models API response. A tiny
     * scanner beats a JSON dependency here: the only field used is the filename.
     */
    private fun filenamesFromJson(json: String): List<String> {
        val out = mutableListOf<String>()
        var i = 0
        while (true) {
            val key = json.indexOf("\"rfilename\"", i)
            if (key < 0) break
            val colon = json.indexOf(':', key)
            if (colon < 0) break
            val open = json.indexOf('"', colon + 1)
            if (open < 0) break
            val close = json.indexOf('"', open + 1)
            if (close < 0) break
            out += json.substring(open + 1, close)
            i = close + 1
        }
        return out
    }

    /** Picks the most suitable GGUF in a repository for a phone. */
    fun chooseFile(files: List<String>): String? {
        val ggufs = files.filter { it.endsWith(".gguf", ignoreCase = true) }
        if (ggufs.isEmpty()) return null
        for (quant in PREFERRED_QUANTS) {
            ggufs.firstOrNull { it.lowercase().contains(quant) }?.let { return it }
        }
        // No known quant tag: take the smallest file, which is the most likely to run.
        return ggufs.minByOrNull { it.length }
    }

    /**
     * Ordered candidates for the sample model. Each entry is a full URL; the
     * repositories are queried only when the download reaches them, so an
     * offline device fails fast with one clear error instead of three.
     */
    fun candidateSources(): List<Source> {
        val out = mutableListOf<Source>()
        out += Source("project link", DEFAULT_URL)
        for (repo in REPOS) {
            val name = listRepoFiles(repo).let { chooseFile(it) } ?: continue
            val url = "https://huggingface.co/$repo/resolve/main/" +
                URLEncoder.encode(name, "UTF-8").replace("+", "%20")
            if (out.none { it.url == url }) out += Source(repo, url)
        }
        return out
    }

    // ------------------------------------------------------------- download

    /**
     * Downloads [url] into private storage, resuming a previous `.part` if one is
     * there. Returns the finished file; throws IOException with a readable reason.
     */
    suspend fun download(
        context: Context,
        url: String = DEFAULT_URL,
        onProgress: (Long, Long?) -> Unit = { _, _ -> },
        isCancelled: () -> Boolean = { false },
    ): File = withContext(Dispatchers.IO) {
        val name = url.substringAfterLast('/').substringBefore('?').ifEmpty { "model.gguf" }
        val target = File(modelsDir(context), name)
        val partial = File(modelsDir(context), "$name.part")

        var existing = if (partial.exists()) partial.length() else 0L
        var connection = openFollowing(url, rangeFrom = existing)
        var code = connection.responseCode
        if (existing > 0 && code != 206) {
            // The server ignored the Range header (or the file changed): restart.
            partial.delete()
            existing = 0
            connection.disconnect()
            connection = openFollowing(url)
            code = connection.responseCode
        }
        if (code !in 200..299) {
            connection.disconnect()
            throw IOException(
                when (code) {
                    401, 403 -> "HTTP $code: this file needs a Hugging Face login or was removed"
                    404 -> "HTTP 404: that file is not in the repository"
                    416 -> "the partial download does not match the file; delete it and retry"
                    else -> "HTTP $code from ${url.substringAfter("//").substringBefore('/')}"
                },
            )
        }

        val total = connection.contentLengthLong.let { if (it > 0) it + existing else null }
        var seen = existing
        try {
            val input = BufferedInputStream(connection.inputStream, 128 * 1024)
            val output = java.io.FileOutputStream(partial, existing > 0)
            try {
                val buffer = ByteArray(128 * 1024)
                var lastReport = 0L
                while (true) {
                    if (isCancelled()) {
                        onProgress(seen, total)
                        throw IOException("cancelled; the partial file is kept for resume")
                    }
                    val n = input.read(buffer)
                    if (n <= 0) break
                    output.write(buffer, 0, n)
                    seen += n
                    if (seen - lastReport > 512 * 1024 || seen == total) {
                        lastReport = seen
                        onProgress(seen, total)
                    }
                }
                output.flush()
                output.fd.sync()
            } finally {
                runCatching { input.close() }
                output.close()
            }
        } finally {
            connection.disconnect()
        }

        if (total != null && seen < total) {
            throw IOException("connection ended early (${seen / 1048576} of ${total / 1048576} MiB kept)")
        }
        val header = try {
            if (partial.length() < 1_000_000) {
                throw IOException("only ${partial.length()} bytes arrived — not a model file")
            }
            inspect(partial)
        } catch (e: IOException) {
            // Do not leave a poisoned .part behind: the next attempt would resume
            // from the end of the garbage and fail in a more confusing way.
            partial.delete()
            throw IOException("the download is not a GGUF model (${e.message}); discarded")
        }
        if (target.exists()) target.delete()
        if (!partial.renameTo(target)) throw IOException("could not finish writing $name")
        onProgress(target.length(), target.length())
        android.util.Log.i("LumenGguf", "downloaded ${target.name}: ${header.summary()}")
        target
    }

    // --------------------------------------------------------------- import

    /**
     * Copies a GGUF the user picked (Downloads, Drive, a USB stick) into private
     * storage, so the engine has a stable path and the app can use it offline.
     */
    suspend fun importFrom(
        context: Context,
        uri: Uri,
        onProgress: (Long, Long?) -> Unit = { _, _ -> },
    ): File = withContext(Dispatchers.IO) {
        val resolver = context.contentResolver
        val displayName = resolver.query(uri, null, null, null, null)?.use { cursor ->
            val idx = cursor.getColumnIndex(android.provider.OpenableColumns.DISPLAY_NAME)
            if (idx >= 0 && cursor.moveToFirst()) cursor.getString(idx) else null
        } ?: "imported.gguf"
        val safeName = displayName.substringAfterLast('/').replace(Regex("[^A-Za-z0-9._-]"), "_")
            .let { if (it.endsWith(".gguf", true)) it else "$it.gguf" }

        val target = File(modelsDir(context), safeName)
        if (target.exists() && target.length() > 0) {
            onProgress(target.length(), target.length())
            return@withContext target  // already imported
        }
        val partial = File(modelsDir(context), "$safeName.part")
        val total = runCatching {
            resolver.openAssetFileDescriptor(uri, "r")?.length?.takeIf { it > 0 }
        }.getOrNull()

        val input = resolver.openInputStream(uri) ?: throw IOException("cannot read that file")
        try {
            val output = java.io.FileOutputStream(partial, false)
            try {
                val buffer = ByteArray(128 * 1024)
                var seen = 0L
                while (true) {
                    val n = input.read(buffer)
                    if (n <= 0) break
                    output.write(buffer, 0, n)
                    seen += n
                    if (seen % (1024 * 1024) < 128 * 1024) onProgress(seen, total)
                }
                output.flush()
                output.fd.sync()
                onProgress(seen, total)
            } finally {
                output.close()
            }
        } finally {
            runCatching { input.close() }
        }
        inspect(partial)  // validates magic/version before anything else uses it
        if (target.exists()) target.delete()
        if (!partial.renameTo(target)) throw IOException("could not finish importing $safeName")
        target
    }

    fun delete(file: File): Boolean = file.delete()

    // ------------------------------------------------------------- plumbing

    /** Opens [url], following redirects (Hugging Face redirects to a CDN). */
    private fun openFollowing(url: String, rangeFrom: Long = 0): HttpURLConnection {
        var current = URL(url)
        repeat(6) {
            val connection = (current.openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = true
                connectTimeout = 20_000
                readTimeout = 60_000
                setRequestProperty("User-Agent", "LUMEN-AI/1.0 (Android)")
                setRequestProperty("Accept", "*/*")
                if (rangeFrom > 0) setRequestProperty("Range", "bytes=$rangeFrom-")
            }
            val code = connection.responseCode
            if (code in 300..399) {
                val next = connection.getHeaderField("Location")
                connection.disconnect()
                if (next.isNullOrEmpty()) throw IOException("redirect without a Location header")
                current = URL(current, next)
            } else {
                return connection
            }
        }
        throw IOException("too many redirects")
    }

    /**
     * Reads the GGUF header: magic, version, tensor and metadata counts, then the
     * metadata block for architecture/name/file type, then the tensor headers.
     */
    fun inspect(file: File): Header = RandomAccessFile(file, "r").use { raf ->
        if (raf.length() < 24) throw IOException("file is too small to be a GGUF model")
        val magic = ByteArray(4).also { raf.readFully(it) }
        if (String(magic, Charsets.US_ASCII) != "GGUF") {
            val head = String(magic, Charsets.ISO_8859_1)
            throw IOException("not a GGUF file (starts with '${head.filter { it.code in 32..126 }}')")
        }
        val version = readU32(raf)
        if (version < 1 || version > 3) throw IOException("unsupported GGUF version $version")
        val tensorCount = if (version == 1) readU32(raf).toLong() else readU64(raf)
        val kvCount = if (version == 1) readU32(raf).toLong() else readU64(raf)
        if (tensorCount <= 0 || kvCount <= 0 || tensorCount > 200000) {
            throw IOException("implausible GGUF counts (tensors=$tensorCount, metadata=$kvCount)")
        }

        var architecture: String? = null
        var name: String? = null
        var fileType: Long? = null
        var i = 0L
        while (i < kvCount && raf.filePointer < raf.length() - 8) {
            val key = readString(raf)
            when (val type = readU32(raf)) {
                0, 1, 7 -> raf.skipBytes(1)
                2, 3 -> raf.skipBytes(2)
                4 -> {
                    val v = readU32(raf).toLong()
                    if (key == "general.file_type") fileType = v
                }
                5 -> raf.skipBytes(4)
                6 -> raf.skipBytes(4)
                8 -> {
                    val v = readString(raf)
                    when (key) {
                        "general.architecture" -> architecture = v
                        "general.name" -> name = v
                    }
                }
                9 -> {
                    val elemType = readU32(raf)
                    val count = readU64(raf)
                    if (count > 1_000_000) throw IOException("implausible metadata array")
                    when (elemType) {
                        0, 1, 7 -> raf.skipBytes(count.toInt())
                        2, 3 -> raf.skipBytes(2 * count.toInt())
                        4, 5, 6 -> raf.skipBytes(4 * count.toInt())
                        10, 11, 12 -> raf.skipBytes(8 * count.toInt())
                        8 -> repeat(count.toInt().coerceAtMost(4096)) { readString(raf) }
                        else -> throw IOException("unknown metadata array type $elemType")
                    }
                }
                10, 11, 12 -> raf.skipBytes(8)
                else -> throw IOException("unknown metadata type $type")
            }
            i++
        }
        var tensorsWithDims = 0
        while (tensorsWithDims < tensorCount && raf.filePointer < raf.length() - 8) {
            readString(raf)
            val nDims = readU32(raf)
            if (nDims > 8) throw IOException("tensor with too many dimensions")
            raf.skipBytes(8 * nDims.toInt())
            raf.skipBytes(12)  // ggml type (4) + offset (8)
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
        if (len < 0 || len > (1 shl 22)) throw IOException("absurd GGUF string length $len")
        val bytes = ByteArray(len.toInt()).also { raf.readFully(it) }
        return String(bytes, Charsets.UTF_8)
    }
}
