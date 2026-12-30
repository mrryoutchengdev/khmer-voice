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
 * Metadata describing an offline on-device Khmer VITS ONNX voice model.
 */
data class OfflineVoice(
    val id: String,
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
    val approxSizeLabel: String,
    val creditText: String,
)

/**
 * 100% offline, on-device multi-voice Khmer Text-to-Speech engine powered by ONNX Runtime.
 *
 * Supports:
 * - Female voice: mrryoutchengdev/khmer-voice-tts-small/model.onnx
 *   (adapted from sengtha/khmer-tts-female-v2, DDD-Cambodia corpus, CC-BY-SA-4.0, 22,050 Hz)
 * - Male voice: mrryoutchengdev/khmer-voice-tts-small/male.onnx
 *   (exported from sengtha/khmer-tts-male-v2, Transformers VITS, 16,000 Hz)
 */
class OfflineKhmerTts(private val filesDir: File) {

    companion object {
        const val DEFAULT_SAMPLE_RATE = 22_050

        val FEMALE_VOICE = OfflineVoice(
            id = "female",
            displayName = "Female — Natural (សំឡេងស្រី)",
            shortLabel = "Female",
            dirName = "khmer_tts_v2",
            modelFileName = "model.onnx",
            metaFileName = "tts_meta.json",
            primaryModelUrl = "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/model.onnx",
            primaryMetaUrl = "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/tts_meta.json",
            primaryLabel = "khmer-voice-tts-small (female)",
            fallbackModelUrl = "https://huggingface.co/sengtha/khmer-tts-female-v2/resolve/main/khmer_tts_v3.onnx",
            fallbackMetaUrl = "https://huggingface.co/sengtha/khmer-tts-female-v2/resolve/main/tts_meta.json",
            fallbackLabel = "sengtha/khmer-tts-female-v2",
            approxSizeLabel = "~78 MB",
            creditText = "Female voice: mrryoutchengdev/khmer-voice-tts-small/model.onnx (adapted from sengtha/khmer-tts-female-v2, DDD-Cambodia corpus, CC-BY-SA-4.0).",
        )

        val MALE_VOICE = OfflineVoice(
            id = "male",
            displayName = "Male — Natural (សំឡេងប្រុស)",
            shortLabel = "Male",
            dirName = "khmer_tts_male_v2",
            modelFileName = "male.onnx",
            metaFileName = "male_meta.json",
            primaryModelUrl = "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/male.onnx",
            primaryMetaUrl = "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/male_meta.json",
            primaryLabel = "khmer-voice-tts-small (male)",
            approxSizeLabel = "~109 MB",
            creditText = "Male voice: mrryoutchengdev/khmer-voice-tts-small/male.onnx (exported from sengtha/khmer-tts-male-v2, Transformers VITS 16 kHz; upstream license unspecified).",
        )

        val AVAILABLE_VOICES: List<OfflineVoice> = listOf(FEMALE_VOICE, MALE_VOICE)

        fun voiceById(id: String?): OfflineVoice =
            AVAILABLE_VOICES.firstOrNull { it.id == id } ?: FEMALE_VOICE
    }

    private var ortEnv: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var loadedVoiceId: String? = null
    private var vocabMap: Map<String, Long> = emptyMap()
    private var addBlank: Boolean = true
    private var blankId: Long = 0L
    private var unkId: Long? = null
    private var doLowerCase: Boolean = false
    var sampleRate: Int = DEFAULT_SAMPLE_RATE
        private set

    private fun modelDir(voice: OfflineVoice): File = File(filesDir, "models/${voice.dirName}")
    private fun modelFile(voice: OfflineVoice): File = File(modelDir(voice), voice.modelFileName)
    private fun metaFile(voice: OfflineVoice): File = File(modelDir(voice), voice.metaFileName)

    fun isDownloaded(voice: OfflineVoice = FEMALE_VOICE): Boolean {
        val mf = modelFile(voice)
        val meta = metaFile(voice)
        return mf.isFile && mf.length() > 1_000_000L && meta.isFile && meta.length() > 10L
    }

    fun modelSizeMb(voice: OfflineVoice = FEMALE_VOICE): Double {
        val mf = modelFile(voice)
        return if (mf.isFile) mf.length() / (1024.0 * 1024.0) else 0.0
    }

    fun downloadModel(
        voice: OfflineVoice = FEMALE_VOICE,
        onProgress: (label: String, percent: Int) -> Unit,
    ) {
        val dir = modelDir(voice).apply { mkdirs() }
        val mf = modelFile(voice)
        val meta = metaFile(voice)

        val sources = buildList {
            add(Pair(voice.primaryMetaUrl, voice.primaryModelUrl) to voice.primaryLabel)
            if (!voice.fallbackMetaUrl.isNullOrBlank() && !voice.fallbackModelUrl.isNullOrBlank()) {
                add(
                    Pair(voice.fallbackMetaUrl, voice.fallbackModelUrl)
                        to (voice.fallbackLabel ?: "fallback")
                )
            }
        }

        var lastError: Exception? = null
        for ((urls, labelName) in sources) {
            try {
                onProgress("Downloading vocabulary ($labelName)...", 2)
                downloadFile(urls.first, File(dir, "${voice.metaFileName}.tmp"), meta) { _, _ -> }

                onProgress("Downloading ${voice.shortLabel} ONNX model ($labelName)...", 5)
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
                onProgress("${voice.shortLabel} offline voice ready ($labelName)!", 100)
                return
            } catch (e: Exception) {
                lastError = e
                if (sources.size > 1) {
                    onProgress("Primary source unavailable, trying fallback...", 5)
                }
            }
        }
        throw lastError ?: IllegalStateException("Failed to download offline Khmer TTS model (${voice.shortLabel}).")
    }

    @Synchronized
    fun ensureLoaded(voice: OfflineVoice = FEMALE_VOICE) {
        if (session != null && loadedVoiceId == voice.id && vocabMap.isNotEmpty()) return
        check(isDownloaded(voice)) { "Offline ${voice.shortLabel} model is not downloaded yet." }

        // Release the previously loaded voice session to keep phone RAM usage low.
        if (loadedVoiceId != voice.id) {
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

        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
        }
        ortEnv = env
        session = env.createSession(modelFile(voice).absolutePath, opts)
        loadedVoiceId = voice.id
    }

    fun tokenize(text: String): LongArray {
        val rawIds = ArrayList<Long>(text.length * 2)
        val normalized = if (doLowerCase) text.trim().lowercase() else text.trim()
        // Iterate Unicode code points so Khmer combining characters map cleanly.
        var offset = 0
        while (offset < normalized.length) {
            val cp = normalized.codePointAt(offset)
            val ch = String(Character.toChars(cp))
            val id = vocabMap[ch] ?: unkId
            if (id != null) {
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

    @Synchronized
    fun synthesizeToWav(
        text: String,
        outputFile: File,
        voice: OfflineVoice = FEMALE_VOICE,
        pitchSemitones: Float = 0f,
        speed: Float = 1f,
    ): File {
        ensureLoaded(voice)
        val env = ortEnv ?: error("ONNX Runtime environment unavailable.")
        val activeSession = session ?: error("ONNX session not initialized.")

        val ids = tokenize(text)
        val xTensor = OnnxTensor.createTensor(env, arrayOf(ids))
        val lenTensor = OnnxTensor.createTensor(env, longArrayOf(ids.size.toLong()))

        val waveform: FloatArray = try {
            val inputNames = activeSession.inputNames
            val xName = if ("x" in inputNames) "x" else inputNames.first()
            val lenName = if ("x_lengths" in inputNames) "x_lengths" else inputNames.last()
            val inputs = mapOf(xName to xTensor, lenName to lenTensor)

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
        }

        val adjusted = applyPitchAndSpeed(waveform, pitchSemitones, speed)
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
        // Mild peak normalization if waveform exceeds [-1, 1]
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
        buffer.putInt(16)          // PCM chunk size
        buffer.putShort(1)         // AudioFormat: PCM
        buffer.putShort(1)         // Mono
        buffer.putInt(sr)          // SampleRate
        buffer.putInt(sr * 2)      // ByteRate
        buffer.putShort(2)         // BlockAlign
        buffer.putShort(16)        // BitsPerSample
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
                    setRequestProperty("User-Agent", "KhmerVoiceAndroid/0.4.0")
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
        loadedVoiceId = null
        vocabMap = emptyMap()
    }
}
