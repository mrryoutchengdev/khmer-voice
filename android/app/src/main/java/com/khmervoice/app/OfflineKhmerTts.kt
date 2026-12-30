package com.khmervoice.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Metadata describing an offline on-device Khmer VITS ONNX voice.
 * Multiple voices sharing the same [packId]/[dirName] share a single ONNX download and session.
 */
data class OfflineVoice(
    val id: String,
    val packId: String,
    val packLabel: String,
    val displayName: String,
    val shortLabel: String,
    val dirName: String,
    val modelFileName: String,
    val metaFileName: String,
    val primaryModelUrl: String,
    val primaryMetaUrl: String,
    val primaryLabel: String,
    val fallbackModelUrl: String? = null,
    val fallbackMetaUrl: String? = null,
    val fallbackLabel: String? = null,
    val speakerId: Long? = null,
    val useKhmerNormalizer: Boolean = false,
    val approxSizeLabel: String,
    val creditText: String,
)

/**
 * 100% offline, on-device multi-voice Khmer Text-to-Speech engine powered by ONNX Runtime.
 *
 * Default pack: **6-Voice Multi-Speaker Khmer VITS (`khmer_multi_v1.onnx`, 22,050 Hz, CC-BY-SA-4.0)**
 * exported from `Lykheang/khmer_vits_tts_v1` (36.6 h, Khmer ASR Cultural Dataset by Digital Divide Data).
 * Also keeps legacy single-speaker packs (`sengtha/khmer-tts-female-v2` & `sengtha/khmer-tts-male-v2`).
 */
class OfflineKhmerTts(private val filesDir: File) {

    companion object {
        const val DEFAULT_SAMPLE_RATE = 22_050

        private const val MULTI_PACK_ID = "multi_v1"
        private const val MULTI_PACK_LABEL = "6-Voice Pack (22.05 kHz)"
        private const val MULTI_DIR = "khmer_multi_v1"
        private const val MULTI_MODEL_FILE = "khmer_multi_v1.onnx"
        private const val MULTI_META_FILE = "khmer_multi_v1_meta.json"
        private const val MULTI_MODEL_URL =
            "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/khmer_multi_v1.onnx"
        private const val MULTI_META_URL =
            "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/khmer_multi_v1_meta.json"
        private const val MULTI_CREDIT =
            "6-Voice Pack: mrryoutchengdev/khmer-voice-tts-small/khmer_multi_v1.onnx (Lykheang/khmer_vits_tts_v1, 36.6h DDD Khmer ASR Cultural Dataset, 22.05 kHz, CC-BY-SA-4.0)."

        private fun multiVoice(
            id: String,
            displayName: String,
            shortLabel: String,
            speakerId: Long,
        ) = OfflineVoice(
            id = id,
            packId = MULTI_PACK_ID,
            packLabel = MULTI_PACK_LABEL,
            displayName = displayName,
            shortLabel = shortLabel,
            dirName = MULTI_DIR,
            modelFileName = MULTI_MODEL_FILE,
            metaFileName = MULTI_META_FILE,
            primaryModelUrl = MULTI_MODEL_URL,
            primaryMetaUrl = MULTI_META_URL,
            primaryLabel = "6-Voice Pack",
            speakerId = speakerId,
            useKhmerNormalizer = true,
            approxSizeLabel = "~115 MB",
            creditText = MULTI_CREDIT,
        )

        val MALE_MAIN_1 = multiVoice("multi_m2", "Male 1 — Deep & Rich (ប្រុស 9.6h ★)", "Male 1", 9L)
        val MALE_MAIN_2 = multiVoice("multi_m1", "Male 2 — Warm & Clear (ប្រុស 7.0h ★)", "Male 2", 5L)
        val MALE_MAIN_3 = multiVoice("multi_m3", "Male 3 — Steady (ប្រុស 1.8h)", "Male 3", 6L)
        val MALE_MAIN_4 = multiVoice("multi_m4", "Male 4 — Crisp (ប្រុស 1.2h)", "Male 4", 7L)
        val FEMALE_MAIN_1 = multiVoice("multi_f2", "Female 1 — Natural (ស្រី 8.5h ★)", "Female 1", 3L)
        val FEMALE_MAIN_2 = multiVoice("multi_f1", "Female 2 — Friendly (ស្រី 8.3h ★)", "Female 2", 1L)

        val FEMALE_LEGACY = OfflineVoice(
            id = "female",
            packId = "female_v2",
            packLabel = "Female v2 (22.05 kHz)",
            displayName = "Legacy Female — sengtha v2 (22 kHz)",
            shortLabel = "Female v2",
            dirName = "khmer_tts_v2",
            modelFileName = "model.onnx",
            metaFileName = "tts_meta.json",
            primaryModelUrl = "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/model.onnx",
            primaryMetaUrl = "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/tts_meta.json",
            primaryLabel = "khmer-voice-tts-small (female v2)",
            fallbackModelUrl = "https://huggingface.co/sengtha/khmer-tts-female-v2/resolve/main/khmer_tts_v3.onnx",
            fallbackMetaUrl = "https://huggingface.co/sengtha/khmer-tts-female-v2/resolve/main/tts_meta.json",
            fallbackLabel = "sengtha/khmer-tts-female-v2",
            approxSizeLabel = "~78 MB",
            creditText = "Legacy Female: mrryoutchengdev/khmer-voice-tts-small/model.onnx (sengtha/khmer-tts-female-v2, DDD-Cambodia, CC-BY-SA-4.0).",
        )

        val MALE_LEGACY = OfflineVoice(
            id = "male",
            packId = "male_v2",
            packLabel = "Male v2 (16 kHz)",
            displayName = "Legacy Male — sengtha v2 (16 kHz)",
            shortLabel = "Male v2",
            dirName = "khmer_tts_male_v2",
            modelFileName = "male.onnx",
            metaFileName = "male_meta.json",
            primaryModelUrl = "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/male.onnx",
            primaryMetaUrl = "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/male_meta.json",
            primaryLabel = "khmer-voice-tts-small (male v2)",
            approxSizeLabel = "~109 MB",
            creditText = "Legacy Male: mrryoutchengdev/khmer-voice-tts-small/male.onnx (sengtha/khmer-tts-male-v2, 16 kHz VITS; upstream license unspecified).",
        )

        val AVAILABLE_VOICES: List<OfflineVoice> = listOf(
            MALE_MAIN_1,
            MALE_MAIN_2,
            FEMALE_MAIN_1,
            FEMALE_MAIN_2,
            MALE_MAIN_3,
            MALE_MAIN_4,
            FEMALE_LEGACY,
            MALE_LEGACY,
        )

        val DEFAULT_VOICE: OfflineVoice = MALE_MAIN_1

        fun voiceById(id: String?): OfflineVoice =
            AVAILABLE_VOICES.firstOrNull { it.id == id } ?: DEFAULT_VOICE

        private val SENTENCE_SPLIT_REGEX = Regex("""(?<=[។៕?!])\s*""")
    }

    private var ortEnv: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var loadedPackId: String? = null
    private var vocabMap: Map<String, Long> = emptyMap()
    private var addBlank: Boolean = true
    private var blankId: Long = 0L
    private var unkId: Long? = null
    private var doLowerCase: Boolean = false
    private var defaultNoiseScale: Float = 0.667f
    private var defaultLengthScale: Float = 1.0f
    private var defaultNoiseScaleW: Float = 0.8f
    var sampleRate: Int = DEFAULT_SAMPLE_RATE
        private set

    private fun modelDir(voice: OfflineVoice): File = File(filesDir, "models/${voice.dirName}")
    private fun modelFile(voice: OfflineVoice): File = File(modelDir(voice), voice.modelFileName)
    private fun metaFile(voice: OfflineVoice): File = File(modelDir(voice), voice.metaFileName)

    fun isDownloaded(voice: OfflineVoice = DEFAULT_VOICE): Boolean {
        val mf = modelFile(voice)
        val meta = metaFile(voice)
        return mf.isFile && mf.length() > 1_000_000L && meta.isFile && meta.length() > 10L
    }

    fun modelSizeMb(voice: OfflineVoice = DEFAULT_VOICE): Double {
        val mf = modelFile(voice)
        return if (mf.isFile) mf.length() / (1024.0 * 1024.0) else 0.0
    }

    fun installedPackLabels(): List<String> {
        val seen = LinkedHashSet<String>()
        for (v in AVAILABLE_VOICES) {
            if (isDownloaded(v)) seen.add(v.packLabel)
        }
        return seen.toList()
    }

    fun downloadModel(
        voice: OfflineVoice = DEFAULT_VOICE,
        onProgress: (label: String, percent: Int) -> Unit,
    ) {
        val dir = modelDir(voice).apply { mkdirs() }
        val mf = modelFile(voice)
        val meta = metaFile(voice)

        val sources = ArrayList<Pair<Pair<String, String>, String>>()
        sources.add(Pair(voice.primaryMetaUrl, voice.primaryModelUrl) to voice.primaryLabel)
        val fbMeta = voice.fallbackMetaUrl
        val fbModel = voice.fallbackModelUrl
        if (!fbMeta.isNullOrBlank() && !fbModel.isNullOrBlank()) {
            sources.add(Pair(fbMeta, fbModel) to (voice.fallbackLabel ?: "fallback"))
        }

        var lastError: Exception? = null
        for ((urls, labelName) in sources) {
            try {
                onProgress("Downloading vocabulary ($labelName)...", 2)
                downloadFile(urls.first, File(dir, "${voice.metaFileName}.tmp"), meta) { _, _ -> }

                onProgress("Downloading ${voice.packLabel}...", 5)
                downloadFile(urls.second, File(dir, "${voice.modelFileName}.tmp"), mf) { read, total ->
                    val pct = if (total > 0L) ((read * 95L) / total).toInt().coerceIn(5, 99) else 50
                    val mbRead = read / (1024.0 * 1024.0)
                    if (total > 0L) {
                        val mbTotal = total / (1024.0 * 1024.0)
                        onProgress(
                            String.format("Downloading %s: %.1f / %.1f MB", labelName, mbRead, mbTotal),
                            pct,
                        )
                    } else {
                        onProgress(String.format("Downloading %s: %.1f MB", labelName, mbRead), pct)
                    }
                }
                close()
                ensureLoaded(voice)
                onProgress("${voice.packLabel} ready offline!", 100)
                return
            } catch (e: Exception) {
                lastError = e
                if (sources.size > 1) {
                    onProgress("Primary source unavailable, trying fallback...", 5)
                }
            }
        }
        throw lastError ?: IllegalStateException("Failed to download ${voice.packLabel}.")
    }

    @Synchronized
    fun ensureLoaded(voice: OfflineVoice = DEFAULT_VOICE) {
        if (session != null && loadedPackId == voice.packId && vocabMap.isNotEmpty()) return
        check(isDownloaded(voice)) { "${voice.packLabel} is not downloaded yet." }

        if (loadedPackId != voice.packId) {
            close()
        }

        val meta = JSONObject(metaFile(voice).readText(Charsets.UTF_8))
        val map = HashMap<String, Long>()
        val vocabArr = meta.optJSONArray("vocab")
        if (vocabArr != null) {
            for (i in 0 until vocabArr.length()) {
                val sym = vocabArr.getString(i)
                if (sym.isNotEmpty() && !map.containsKey(sym)) {
                    map[sym] = i.toLong()
                }
            }
        }
        vocabMap = map
        addBlank = meta.optBoolean("add_blank", true)
        val blankSym = meta.optString("blank", "@")
        blankId = if (meta.has("blank_id") && !meta.isNull("blank_id")) {
            meta.getLong("blank_id")
        } else {
            map[blankSym] ?: 0L
        }
        unkId = if (meta.has("unk_id") && !meta.isNull("unk_id")) {
            meta.getLong("unk_id")
        } else {
            null
        }
        doLowerCase = meta.optBoolean("do_lower_case", false)
        sampleRate = meta.optInt("sample_rate", DEFAULT_SAMPLE_RATE)
        defaultNoiseScale = meta.optDouble("default_noise_scale", 0.667).toFloat()
        defaultLengthScale = meta.optDouble("default_length_scale", 1.0).toFloat()
        defaultNoiseScaleW = meta.optDouble("default_noise_scale_w", 0.8).toFloat()

        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
        }
        ortEnv = env
        session = env.createSession(modelFile(voice).absolutePath, opts)
        loadedPackId = voice.packId
    }

    fun tokenize(text: String, skipBlankChar: Boolean = false): LongArray {
        val rawIds = ArrayList<Long>(text.length * 2)
        val normalized = if (doLowerCase) text.trim().lowercase() else text.trim()
        var offset = 0
        while (offset < normalized.length) {
            val cp = normalized.codePointAt(offset)
            val ch = String(Character.toChars(cp))
            val id = vocabMap[ch] ?: unkId
            if (id != null && !(skipBlankChar && id == blankId)) {
                rawIds.add(id)
            }
            offset += Character.charCount(cp)
        }
        if (rawIds.isEmpty()) {
            throw IllegalArgumentException("No supported Khmer characters found in text.")
        }
        if (!addBlank) return rawIds.toLongArray()

        val interleaved = LongArray(rawIds.size * 2 + 1)
        interleaved[0] = blankId
        var idx = 1
        for (id in rawIds) {
            interleaved[idx++] = id
            interleaved[idx++] = blankId
        }
        return interleaved
    }

    private fun splitSentences(text: String, maxChars: Int = 260): List<String> {
        val parts = text.split(SENTENCE_SPLIT_REGEX).map { it.trim() }.filter { it.isNotEmpty() }
        val out = ArrayList<String>()
        for (part in parts) {
            var remaining = part
            while (remaining.length > maxChars) {
                var cut = remaining.lastIndexOf(' ', startIndex = maxChars)
                if (cut < maxChars / 3) cut = maxChars
                out.add(remaining.substring(0, cut).trim())
                remaining = remaining.substring(cut).trim()
            }
            if (remaining.isNotEmpty()) out.add(remaining)
        }
        return out
    }

    @Synchronized
    fun synthesizeToWav(
        text: String,
        outputFile: File,
        voice: OfflineVoice = DEFAULT_VOICE,
        pitchSemitones: Float = 0f,
        speed: Float = 1f,
    ): File {
        ensureLoaded(voice)
        val env = ortEnv ?: error("ONNX Runtime environment unavailable.")
        val activeSession = session ?: error("ONNX session not initialized.")
        val inputNames = activeSession.inputNames
        val usesNativeScales = "scales" in inputNames
        val usesSid = "sid" in inputNames && voice.speakerId != null

        val prepared = if (voice.useKhmerNormalizer) KhmerTextNormalizer.normalize(text) else text.trim()
        val sentences = if (voice.useKhmerNormalizer) splitSentences(prepared) else listOf(prepared)

        val pieces = ArrayList<FloatArray>()
        val pauseSamples = (0.22f * sampleRate).roundToInt()

        for (sent in sentences) {
            val ids = try {
                tokenize(sent, skipBlankChar = voice.useKhmerNormalizer)
            } catch (_: IllegalArgumentException) {
                continue
            }
            if (ids.size < 3) continue

            val xTensor = OnnxTensor.createTensor(env, arrayOf(ids))
            val lenTensor = OnnxTensor.createTensor(env, longArrayOf(ids.size.toLong()))
            val sidTensor = if (usesSid) {
                OnnxTensor.createTensor(env, longArrayOf(voice.speakerId ?: 0L))
            } else {
                null
            }
            val scalesTensor = if (usesNativeScales) {
                val neuralLenScale = (defaultLengthScale / speed.coerceIn(0.5f, 2.0f)).coerceIn(0.5f, 2.0f)
                OnnxTensor.createTensor(
                    env,
                    floatArrayOf(defaultNoiseScale, neuralLenScale, defaultNoiseScaleW),
                )
            } else {
                null
            }

            val wavePiece: FloatArray = try {
                val inputs = HashMap<String, OnnxTensor>()
                inputs[if ("x" in inputNames) "x" else inputNames.first()] = xTensor
                inputs[if ("x_lengths" in inputNames) "x_lengths" else inputNames.last()] = lenTensor
                if (sidTensor != null) inputs["sid"] = sidTensor
                if (scalesTensor != null) inputs["scales"] = scalesTensor

                activeSession.run(inputs).use { results ->
                    val outTensor = results[0] as OnnxTensor
                    val fb = outTensor.floatBuffer
                    val arr = FloatArray(fb.remaining())
                    fb.get(arr)
                    arr
                }
            } finally {
                xTensor.close()
                lenTensor.close()
                sidTensor?.close()
                scalesTensor?.close()
            }
            pieces.add(wavePiece)
        }

        if (pieces.isEmpty()) {
            throw IllegalArgumentException("No supported Khmer characters found in text.")
        }

        val combined = if (pieces.size == 1) {
            pieces[0]
        } else {
            val totalLen = pieces.sumOf { it.size } + pauseSamples * (pieces.size - 1)
            val out = FloatArray(totalLen)
            var cursor = 0
            for (i in pieces.indices) {
                pieces[i].copyInto(out, cursor)
                cursor += pieces[i].size
                if (i < pieces.lastIndex) cursor += pauseSamples
            }
            out
        }

        // When the model supports native VITS length_scale, only resample for non-zero pitch shifts.
        val resampleSpeed = if (usesNativeScales) 1f else speed
        val adjusted = applyPitchAndSpeed(combined, pitchSemitones, resampleSpeed)
        writePcm16Wav(adjusted, sampleRate, outputFile)
        return outputFile
    }

    private fun applyPitchAndSpeed(
        samples: FloatArray,
        pitchSemitones: Float,
        speed: Float,
    ): FloatArray {
        if (samples.isEmpty()) return samples
        val pitchFactor = 2.0.pow(pitchSemitones.toDouble() / 12.0)
        val rateRatio = (speed.toDouble() * pitchFactor).coerceIn(0.4, 2.5)
        if (kotlin.math.abs(rateRatio - 1.0) < 1e-3) return samples

        val newLen = (samples.size / rateRatio).roundToInt().coerceAtLeast(1)
        val out = FloatArray(newLen)
        val maxIdx = samples.size - 1
        for (i in 0 until newLen) {
            val pos = i * rateRatio
            val idx0 = pos.toInt().coerceIn(0, maxIdx)
            val idx1 = (idx0 + 1).coerceAtMost(maxIdx)
            val frac = (pos - idx0).toFloat()
            out[i] = samples[idx0] * (1f - frac) + samples[idx1] * frac
        }
        return out
    }

    private fun writePcm16Wav(samples: FloatArray, sr: Int, target: File) {
        target.parentFile?.mkdirs()
        var maxAbs = 0f
        for (s in samples) {
            val a = kotlin.math.abs(s)
            if (a > maxAbs) maxAbs = a
        }
        val gain = if (maxAbs > 0.99f) 0.95f / maxAbs else 1f

        val dataSize = samples.size * 2
        val buffer = ByteBuffer.allocate(44 + dataSize).order(ByteOrder.LITTLE_ENDIAN)
        buffer.put("RIFF".toByteArray(Charsets.US_ASCII))
        buffer.putInt(36 + dataSize)
        buffer.put("WAVE".toByteArray(Charsets.US_ASCII))
        buffer.put("fmt ".toByteArray(Charsets.US_ASCII))
        buffer.putInt(16)
        buffer.putShort(1)
        buffer.putShort(1)
        buffer.putInt(sr)
        buffer.putInt(sr * 2)
        buffer.putShort(2)
        buffer.putShort(16)
        buffer.put("data".toByteArray(Charsets.US_ASCII))
        buffer.putInt(dataSize)
        for (s in samples) {
            val pcm = (s * gain * 32767f).roundToInt().coerceIn(-32768, 32767).toShort()
            buffer.putShort(pcm)
        }
        target.writeBytes(buffer.array())
    }

    private fun downloadFile(
        urlString: String,
        tmpFile: File,
        destFile: File,
        onProgress: (bytesRead: Long, totalBytes: Long) -> Unit,
    ) {
        var currentUrl = urlString
        var redirects = 0
        var conn: HttpURLConnection? = null
        try {
            while (redirects < 6) {
                val c = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = true
                    connectTimeout = 30_000
                    readTimeout = 120_000
                    requestMethod = "GET"
                    setRequestProperty("User-Agent", "KhmerVoiceAndroid/0.5.0")
                }
                val code = c.responseCode
                if (code in listOf(301, 302, 303, 307, 308)) {
                    val loc = c.getHeaderField("Location")
                        ?: error("Redirect without Location header from $currentUrl")
                    c.disconnect()
                    currentUrl = URL(URL(currentUrl), loc).toString()
                    redirects++
                    continue
                }
                conn = c
                if (code !in 200..299) {
                    error("Download failed (HTTP $code) from $currentUrl")
                }
                val total = c.contentLengthLong
                var readTotal = 0L
                val buf = ByteArray(32 * 1024)
                BufferedInputStream(c.inputStream).use { input ->
                    FileOutputStream(tmpFile).use { output ->
                        var lastReport = 0L
                        while (true) {
                            val n = input.read(buf)
                            if (n < 0) break
                            output.write(buf, 0, n)
                            readTotal += n
                            if (readTotal - lastReport >= 256 * 1024L || (total > 0 && readTotal == total)) {
                                lastReport = readTotal
                                onProgress(readTotal, total)
                            }
                        }
                    }
                }
                if (destFile.exists()) destFile.delete()
                if (!tmpFile.renameTo(destFile)) {
                    tmpFile.copyTo(destFile, overwrite = true)
                    tmpFile.delete()
                }
                return
            }
            error("Too many redirects while downloading $urlString")
        } finally {
            conn?.disconnect()
            if (tmpFile.exists()) tmpFile.delete()
        }
    }

    @Synchronized
    fun close() {
        session?.close()
        session = null
        loadedPackId = null
        vocabMap = emptyMap()
    }
}
