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
 * 100% offline, on-device Khmer Text-to-Speech engine powered by ONNX Runtime.
 *
 * Uses the open-source grapheme-based VITS Khmer model:
 *   sengtha/khmer-tts-female-v2 (CC-BY-SA-4.0, trained on DDD-Cambodia corpus).
 */
class OfflineKhmerTts(filesDir: File) {

    companion object {
        const val PRIMARY_MODEL_URL =
            "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/model.onnx"
        const val PRIMARY_META_URL =
            "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/tts_meta.json"
        const val FALLBACK_MODEL_URL =
            "https://huggingface.co/sengtha/khmer-tts-female-v2/resolve/main/khmer_tts_v3.onnx"
        const val FALLBACK_META_URL =
            "https://huggingface.co/sengtha/khmer-tts-female-v2/resolve/main/tts_meta.json"
        const val DEFAULT_SAMPLE_RATE = 22_050
    }

    private val modelDir = File(filesDir, "models/khmer_tts_v2")
    private val modelFile = File(modelDir, "model.onnx")
    private val metaFile = File(modelDir, "tts_meta.json")

    private var ortEnv: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var vocabMap: Map<String, Long> = emptyMap()
    private var addBlank: Boolean = true
    private var blankId: Long = 0L
    var sampleRate: Int = DEFAULT_SAMPLE_RATE
        private set

    fun isDownloaded(): Boolean =
        modelFile.isFile && modelFile.length() > 1_000_000L && metaFile.isFile && metaFile.length() > 10L

    fun modelSizeMb(): Double =
        if (modelFile.isFile) modelFile.length() / (1024.0 * 1024.0) else 0.0

    fun downloadModel(onProgress: (label: String, percent: Int) -> Unit) {
        modelDir.mkdirs()
        val sources = listOf(
            Pair(PRIMARY_META_URL, PRIMARY_MODEL_URL) to "khmer-voice-tts-small",
            Pair(FALLBACK_META_URL, FALLBACK_MODEL_URL) to "sengtha/khmer-tts-female-v2",
        )
        var lastError: Exception? = null
        for ((urls, labelName) in sources) {
            try {
                onProgress("Downloading vocabulary ($labelName)...", 2)
                downloadFile(urls.first, File(modelDir, "tts_meta.json.tmp"), metaFile) { _, _ -> }

                onProgress("Downloading Khmer ONNX model ($labelName)...", 5)
                downloadFile(urls.second, File(modelDir, "model.onnx.tmp"), modelFile) { read, total ->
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
                ensureLoaded()
                onProgress("Offline model ready ($labelName)!", 100)
                return
            } catch (e: Exception) {
                lastError = e
                onProgress("Primary source unavailable, trying fallback...", 5)
            }
        }
        throw lastError ?: IllegalStateException("Failed to download offline Khmer TTS model.")
    }

    @Synchronized
    fun ensureLoaded() {
        if (session != null && vocabMap.isNotEmpty()) return
        check(isDownloaded()) { "Offline model is not downloaded yet." }

        val meta = JSONObject(metaFile.readText(Charsets.UTF_8))
        val map = HashMap<String, Long>()
        val vocabArr = meta.optJSONArray("vocab")
        if (vocabArr != null) {
            for (i in 0 until vocabArr.length()) {
                map[vocabArr.getString(i)] = i.toLong()
            }
        }
        vocabMap = map
        addBlank = meta.optBoolean("add_blank", true)
        val blankSym = meta.optString("blank", "@")
        blankId = map[blankSym] ?: 0L
        sampleRate = meta.optInt("sample_rate", DEFAULT_SAMPLE_RATE)

        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
        }
        ortEnv = env
        session = env.createSession(modelFile.absolutePath, opts)
    }

    fun tokenize(text: String): LongArray {
        val rawIds = ArrayList<Long>(text.length * 2)
        val normalized = text.trim()
        // Iterate Unicode code points so Khmer combining characters map cleanly.
        var offset = 0
        while (offset < normalized.length) {
            val cp = normalized.codePointAt(offset)
            val ch = String(Character.toChars(cp))
            vocabMap[ch]?.let { rawIds.add(it) }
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
        pitchSemitones: Float = 0f,
        speed: Float = 1f,
    ): File {
        ensureLoaded()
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
                    setRequestProperty("User-Agent", "KhmerVoiceAndroid/0.3.0")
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
    }
}
