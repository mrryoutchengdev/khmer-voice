package com.khmervoice.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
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
    val isMale: Boolean = true,
    val basePitchOffset: Float = 0.0f,
    val baseSpeedScale: Float = 1.00f,
    val baseNoiseScale: Float = 0.48f,
    val baseNoiseScaleW: Float = 0.56f,
    val masteringProfile: VoiceMasteringProfile = VoiceMasteringProfile.NARRATOR,
    val useKhmerNormalizer: Boolean = false,
    val approxSizeLabel: String,
    val creditText: String,
)

/**
 * 100% offline, on-device multi-character Khmer Storytelling TTS engine powered by ONNX Runtime.
 *
 * Uses **`khmer_multi_v1.onnx` (22,050 Hz, CC-BY-SA-4.0)** exported from
 * `Lykheang/khmer_vits_tts_v1` (36.6 h Khmer ASR Cultural Dataset by Digital Divide Data).
 *
 * Storytelling cast separation (zero overlap between Narrator, Lead Male/Prince,
 * Lead Female/Princess, Elder, and Villain — all from the exact same downloaded file!):
 * - `អ្នកនិទាន` (Narrator): **speaker 9** (9.6h richest voice, mature warm radio EQ)
 * - `តួឯកប្រុស` / `ព្រះអង្គម្ចាស់` / `សង្សារប្រុស` (Lead Male): **speaker 5** (7.0h distinct voice!)
 * - `តួឯកស្រី` / `ព្រះនាង` / `សង្សារស្រី` (Lead Female): **speaker 3** (8.5h silky warm EQ)
 * - `អ្នកនិទានស្រី` / `តួរងស្រី` (Female Narrator / Support): **speaker 1** (8.3h)
 * - `លោកតា` / `ព្រះរាជា` / `ឥសី` (Elder Male): **speaker 7** (1.2h mature deep EQ)
 * - `តួកាច` / `យក្ស` / `តួរងប្រុស` (Villain / Support Male): **speaker 6** (1.8h)
 */
class OfflineKhmerTts(private val filesDir: File) {

    companion object {
        const val DEFAULT_SAMPLE_RATE = 22_050

        private const val MULTI_PACK_ID = "multi_v1"
        private const val MULTI_PACK_LABEL = "Story Voice Pack (22.05 kHz)"
        private const val MULTI_DIR = "khmer_multi_v1"
        private const val MULTI_MODEL_FILE = "khmer_multi_v1.onnx"
        private const val MULTI_META_FILE = "khmer_multi_v1_meta.json"
        private const val MULTI_MODEL_URL =
            "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/khmer_multi_v1.onnx"
        private const val MULTI_META_URL =
            "https://huggingface.co/mrryoutchengdev/khmer-voice-tts-small/resolve/main/khmer_multi_v1_meta.json"
        private const val MULTI_CREDIT =
            "Story Voice Pack (6 distinct voices, 0 extra download): mrryoutchengdev/khmer-voice-tts-small/khmer_multi_v1.onnx (Lykheang/khmer_vits_tts_v1, 36.6h DDD, 22.05 kHz, CC-BY-SA-4.0)."

        private fun multiVoice(
            id: String,
            displayName: String,
            shortLabel: String,
            speakerId: Long,
            isMale: Boolean,
            basePitchOffset: Float = 0.0f,
            baseSpeedScale: Float = 1.00f,
            baseNoiseScale: Float = 0.46f,
            baseNoiseScaleW: Float = 0.56f,
            masteringProfile: VoiceMasteringProfile = if (isMale) VoiceMasteringProfile.MALE_LEAD else VoiceMasteringProfile.FEMALE_LEAD,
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
            primaryLabel = "Story Voice Pack",
            speakerId = speakerId,
            isMale = isMale,
            basePitchOffset = basePitchOffset,
            baseSpeedScale = baseSpeedScale,
            baseNoiseScale = baseNoiseScale,
            baseNoiseScaleW = baseNoiseScaleW,
            masteringProfile = masteringProfile,
            useKhmerNormalizer = true,
            approxSizeLabel = "~115 MB",
            creditText = MULTI_CREDIT,
        )

        // Core 2 voices for Single Reading Mode (highest-data speakers)
        val MALE_VOICE = multiVoice(
            "male_main", "ប្រុស (អ្នកនិទាន)", "ប្រុស", 9L,
            isMale = true, basePitchOffset = -0.6f, baseSpeedScale = 0.94f,
            baseNoiseScale = 0.44f, baseNoiseScaleW = 0.54f,
            masteringProfile = VoiceMasteringProfile.NARRATOR,
        )
        val FEMALE_VOICE = multiVoice(
            "female_main", "ស្រី (តួឯកស្រី)", "តួឯកស្រី", 3L,
            isMale = false, basePitchOffset = -0.1f, baseSpeedScale = 0.97f,
            baseNoiseScale = 0.46f, baseNoiseScaleW = 0.55f,
            masteringProfile = VoiceMasteringProfile.FEMALE_LEAD,
        )

        // Full Khmer Storytelling Cast — Narrator (sid=9) is DISTINCT from Lead Male (sid=5)!
        val NARRATOR_VOICE = multiVoice(
            "narrator", "អ្នកនិទាន", "អ្នកនិទាន", 9L,
            isMale = true, basePitchOffset = -0.9f, baseSpeedScale = 0.89f,
            baseNoiseScale = 0.40f, baseNoiseScaleW = 0.52f,
            masteringProfile = VoiceMasteringProfile.NARRATOR,
        )
        val NARRATOR_FEMALE_VOICE = multiVoice(
            "narrator_female", "អ្នកនិទានស្រី", "អ្នកនិទានស្រី", 1L,
            isMale = false, basePitchOffset = -0.8f, baseSpeedScale = 0.90f,
            baseNoiseScale = 0.40f, baseNoiseScaleW = 0.52f,
            masteringProfile = VoiceMasteringProfile.NARRATOR,
        )
        val STORY_MALE_VOICE = multiVoice(
            "story_male", "តួឯកប្រុស / ព្រះអង្គម្ចាស់", "តួឯកប្រុស", 5L,
            isMale = true, basePitchOffset = 0.0f, baseSpeedScale = 0.97f,
            baseNoiseScale = 0.46f, baseNoiseScaleW = 0.56f,
            masteringProfile = VoiceMasteringProfile.MALE_LEAD,
        )
        val SUPPORT_MALE_VOICE = multiVoice(
            "support_male", "តួរងប្រុស", "តួរងប្រុស", 6L,
            isMale = true, basePitchOffset = 0.5f, baseSpeedScale = 1.02f,
            baseNoiseScale = 0.50f, baseNoiseScaleW = 0.58f,
            masteringProfile = VoiceMasteringProfile.MALE_LEAD,
        )
        val SUPPORT_FEMALE_VOICE = multiVoice(
            "support_female", "តួរងស្រី", "តួរងស្រី", 1L,
            isMale = false, basePitchOffset = 0.5f, baseSpeedScale = 1.01f,
            baseNoiseScale = 0.48f, baseNoiseScaleW = 0.57f,
            masteringProfile = VoiceMasteringProfile.FEMALE_LEAD,
        )
        val VILLAIN_VOICE = multiVoice(
            "villain", "តួកាច / យក្ស", "តួកាច", 6L,
            isMale = true, basePitchOffset = -1.7f, baseSpeedScale = 0.94f,
            baseNoiseScale = 0.58f, baseNoiseScaleW = 0.62f,
            masteringProfile = VoiceMasteringProfile.VILLAIN,
        )
        val ELDER_MALE_VOICE = multiVoice(
            "elder_male", "លោកតា / ព្រះរាជា / ប៉ា", "លោកតា", 7L,
            isMale = true, basePitchOffset = -2.0f, baseSpeedScale = 0.86f,
            baseNoiseScale = 0.40f, baseNoiseScaleW = 0.52f,
            masteringProfile = VoiceMasteringProfile.ELDER,
        )
        val ELDER_FEMALE_VOICE = multiVoice(
            "elder_female", "លោកយាយ / ព្រះមាតា / ម៉ែ", "លោកយាយ", 1L,
            isMale = false, basePitchOffset = -1.7f, baseSpeedScale = 0.88f,
            baseNoiseScale = 0.42f, baseNoiseScaleW = 0.52f,
            masteringProfile = VoiceMasteringProfile.ELDER,
        )
        val BOY_VOICE = multiVoice(
            "boy", "ក្មេងប្រុស", "ក្មេងប្រុស", 5L,
            isMale = true, basePitchOffset = 2.4f, baseSpeedScale = 1.05f,
            baseNoiseScale = 0.52f, baseNoiseScaleW = 0.58f,
            masteringProfile = VoiceMasteringProfile.YOUNG,
        )
        val GIRL_VOICE = multiVoice(
            "girl", "ក្មេងស្រី", "ក្មេងស្រី", 3L,
            isMale = false, basePitchOffset = 2.4f, baseSpeedScale = 1.05f,
            baseNoiseScale = 0.52f, baseNoiseScaleW = 0.58f,
            masteringProfile = VoiceMasteringProfile.YOUNG,
        )

        val MALE_CAST_POOL: List<OfflineVoice> = listOf(
            STORY_MALE_VOICE,
            ELDER_MALE_VOICE,
            VILLAIN_VOICE,
            SUPPORT_MALE_VOICE,
        )
        val FEMALE_CAST_POOL: List<OfflineVoice> = listOf(
            FEMALE_VOICE,
            SUPPORT_FEMALE_VOICE,
            ELDER_FEMALE_VOICE,
        )

        val AVAILABLE_VOICES: List<OfflineVoice> = listOf(
            MALE_VOICE,
            FEMALE_VOICE,
        )

        val MALE_OPTIONS: List<OfflineVoice> = listOf(
            NARRATOR_VOICE.copy(displayName = "ប្រុស ១ — កក់ក្តៅ (អ្នកនិទាន)"),
            STORY_MALE_VOICE.copy(displayName = "ប្រុស ២ — តួឯក / ព្រះអង្គម្ចាស់"),
            ELDER_MALE_VOICE.copy(displayName = "ប្រុស ៣ — តួចាស់ / លោកតា"),
            VILLAIN_VOICE.copy(displayName = "ប្រុស ៤ — ធ្ងន់ / តួកាច"),
        )

        val FEMALE_OPTIONS: List<OfflineVoice> = listOf(
            FEMALE_VOICE.copy(displayName = "ស្រី ១ — ស្រទន់ (តួឯកស្រី)"),
            NARRATOR_FEMALE_VOICE.copy(displayName = "ស្រី ២ — កក់ក្តៅ (អ្នកនិទានស្រី)"),
            ELDER_FEMALE_VOICE.copy(displayName = "ស្រី ៣ — តួចាស់ / លោកយាយ"),
        )

        val DEFAULT_VOICE: OfflineVoice = MALE_VOICE

        fun voiceById(id: String?): OfflineVoice = when (id) {
            "female_main", "multi_f2", "multi_f1", "female" -> FEMALE_VOICE
            else -> MALE_VOICE
        }

        fun maleOptionById(id: String?): OfflineVoice =
            MALE_OPTIONS.firstOrNull { it.id == id } ?: MALE_OPTIONS.first()

        fun femaleOptionById(id: String?): OfflineVoice =
            FEMALE_OPTIONS.firstOrNull { it.id == id } ?: FEMALE_OPTIONS.first()

        const val PREVIEW_MALE_TEXT = "សួស្តី! នេះគឺជាសំឡេងតួអង្គប្រុស សម្រាប់និទានរឿងខ្មែរ។"
        const val PREVIEW_FEMALE_TEXT = "សួស្តីចា៎! នេះគឺជាសំឡេងតួអង្គស្រី សម្រាប់និទានរឿងខ្មែរ។"

        private val SENTENCE_SPLIT_REGEX = Regex("""(?<=[។៕?!…])\s*""")
        private const val SCENE_BREAK_PAUSE_SEC = 0.82f

        private const val CUSTOM_PACK_ID = "custom_v1"
        private const val CUSTOM_PACK_LABEL = "Custom Voice Model (My ONNX)"
        private const val CUSTOM_DIR = "custom_voice"
        private const val CUSTOM_MODEL_FILE = "custom_voice.onnx"
        private const val CUSTOM_META_FILE = "custom_voice_meta.json"
        private const val CUSTOM_CREDIT = "Custom trained Khmer VITS model imported locally (100% Offline)."
    }

    private var ortEnv: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var loadedPackId: String? = null
    private var vocabMap: Map<String, Long> = emptyMap()
    private var addBlank: Boolean = true
    private var blankId: Long = 0L
    private var unkId: Long? = null
    private var doLowerCase: Boolean = false
    private var numSpeakers: Int = 1
    private var defaultNoiseScale: Float = 0.667f
    private var defaultLengthScale: Float = 1.0f
    private var defaultNoiseScaleW: Float = 0.8f
    var sampleRate: Int = DEFAULT_SAMPLE_RATE
        private set

    var useCustomModel: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                close()
            }
        }

    private fun modelDir(voice: OfflineVoice): File = File(filesDir, "models/${voice.dirName}")
    private fun modelFile(voice: OfflineVoice): File = File(modelDir(voice), voice.modelFileName)
    private fun metaFile(voice: OfflineVoice): File = File(modelDir(voice), voice.metaFileName)

    private fun customDir(): File = File(filesDir, "models/$CUSTOM_DIR")
    private fun customModelFile(): File = File(customDir(), CUSTOM_MODEL_FILE)
    private fun customMetaFile(): File = File(customDir(), CUSTOM_META_FILE)

    fun hasCustomOnnx(): Boolean = customModelFile().let { it.isFile && it.length() > 1_000_000L }
    fun hasCustomMeta(): Boolean = customMetaFile().let { it.isFile && it.length() > 10L }
    fun isCustomInstalled(): Boolean = hasCustomOnnx() && hasCustomMeta()

    fun customModelSizeMb(): Double {
        val mf = customModelFile()
        return if (mf.isFile) mf.length() / (1024.0 * 1024.0) else 0.0
    }

    fun customModelLabel(): String {
        if (!hasCustomMeta()) return "My Voice"
        return try {
            val meta = JSONObject(customMetaFile().readText(Charsets.UTF_8))
            meta.optString("model_id", "My Voice").ifBlank { "My Voice" }
        } catch (_: Exception) {
            "My Voice"
        }
    }

    fun importCustomOnnx(input: InputStream): Double {
        val dir = customDir().apply { mkdirs() }
        val tmp = File(dir, "$CUSTOM_MODEL_FILE.tmp")
        val dest = customModelFile()
        try {
            input.use { src ->
                FileOutputStream(tmp).use { out ->
                    src.copyTo(out, bufferSize = 32 * 1024)
                }
            }
            require(tmp.length() > 1_000_000L) { "Selected .onnx file looks too small/invalid." }
            if (dest.exists()) dest.delete()
            if (!tmp.renameTo(dest)) {
                tmp.copyTo(dest, overwrite = true)
                tmp.delete()
            }
            close()
            return dest.length() / (1024.0 * 1024.0)
        } finally {
            if (tmp.exists()) tmp.delete()
        }
    }

    fun importCustomMeta(input: InputStream): String {
        val dir = customDir().apply { mkdirs() }
        val text = input.bufferedReader(Charsets.UTF_8).use { it.readText() }
        val json = JSONObject(text)
        val vocab = json.optJSONArray("vocab")
        require(vocab != null && vocab.length() >= 10) { "Meta JSON must contain a valid 'vocab' array." }
        customMetaFile().writeText(text, Charsets.UTF_8)
        close()
        return json.optString("model_id", "My Voice").ifBlank { "My Voice" }
    }

    fun clearCustomModel() {
        useCustomModel = false
        customDir().deleteRecursively()
        close()
    }

    fun isActiveEngineReady(): Boolean =
        if (useCustomModel && isCustomInstalled()) true else isDownloaded(DEFAULT_VOICE)

    private fun resolveVoice(baseVoice: OfflineVoice): OfflineVoice {
        if (useCustomModel && isCustomInstalled()) {
            return baseVoice.copy(
                packId = CUSTOM_PACK_ID,
                packLabel = CUSTOM_PACK_LABEL,
                dirName = CUSTOM_DIR,
                modelFileName = CUSTOM_MODEL_FILE,
                metaFileName = CUSTOM_META_FILE,
                creditText = CUSTOM_CREDIT,
            )
        }
        return baseVoice
    }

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
        if (isCustomInstalled()) seen.add(CUSTOM_PACK_LABEL)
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
                onProgress("កំពុងទាញយកវចនានុក្រម ($labelName)...", 1)
                downloadFile(urls.first, File(dir, "${voice.metaFileName}.tmp"), meta) { _, _ -> }

                onProgress("កំពុងទាញយក ${voice.packLabel}...", 3)
                downloadFile(urls.second, File(dir, "${voice.modelFileName}.tmp"), mf) { read, total ->
                    val pct = if (total > 0L) (3 + ((read * 95L) / total).toInt()).coerceIn(3, 98) else 50
                    val mbRead = read / (1024.0 * 1024.0)
                    if (total > 0L) {
                        val mbTotal = total / (1024.0 * 1024.0)
                        onProgress(
                            String.format("កំពុងទាញយក %s: %.1f / %.1f MB", labelName, mbRead, mbTotal),
                            pct,
                        )
                    } else {
                        onProgress(String.format("កំពុងទាញយក %s: %.1f MB", labelName, mbRead), pct)
                    }
                }
                onProgress("កំពុងរៀបចំ Model ឲ្យដំណើរការ...", 99)
                close()
                ensureLoaded(voice)
                onProgress("ទាញយករួចរាល់! ប្រើបាន 100% Offline", 100)
                return
            } catch (e: Exception) {
                lastError = e
                if (sources.size > 1) {
                    onProgress("ប្រភពទី 1 មានបញ្ហា កំពុងសាកល្បងប្រភពបម្រុង...", 2)
                }
            }
        }
        throw lastError ?: IllegalStateException("Failed to download ${voice.packLabel}.")
    }

    @Synchronized
    fun ensureLoaded(voice: OfflineVoice = DEFAULT_VOICE) {
        val active = resolveVoice(voice)
        if (session != null && loadedPackId == active.packId && vocabMap.isNotEmpty()) return
        check(isDownloaded(active)) { "${active.packLabel} is not downloaded yet." }

        if (loadedPackId != active.packId) {
            close()
        }

        val meta = JSONObject(metaFile(active).readText(Charsets.UTF_8))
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
        val speakersArr = meta.optJSONArray("speakers")
        numSpeakers = (speakersArr?.length() ?: meta.optInt("num_speakers", 1)).coerceAtLeast(1)
        sampleRate = meta.optInt("sample_rate", DEFAULT_SAMPLE_RATE)
        defaultNoiseScale = meta.optDouble("default_noise_scale", 0.667).toFloat()
        defaultLengthScale = meta.optDouble("default_length_scale", 1.0).toFloat()
        defaultNoiseScaleW = meta.optDouble("default_noise_scale_w", 0.8).toFloat()

        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
        }
        ortEnv = env
        session = env.createSession(modelFile(active).absolutePath, opts)
        loadedPackId = active.packId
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

    private fun splitSentencesWithPauses(text: String, maxChars: Int = 240): List<Pair<String, Float>> {
        val parts = text.split(SENTENCE_SPLIT_REGEX).map { it.trim() }.filter { it.isNotEmpty() }
        val out = ArrayList<Pair<String, Float>>()
        for (part in parts) {
            val pauseAfter = when {
                part.endsWith("…") -> 0.58f
                part.endsWith("?") || part.endsWith("!") -> 0.40f
                part.endsWith("។") || part.endsWith("៕") -> 0.34f
                else -> 0.28f
            }
            val cleanPart = part.replace("…", "។").trim()
            var remaining = cleanPart
            while (remaining.length > maxChars) {
                var cut = remaining.lastIndexOf(' ', startIndex = maxChars)
                if (cut < maxChars / 3) cut = maxChars
                out.add(remaining.substring(0, cut).trim() to 0.16f)
                remaining = remaining.substring(cut).trim()
            }
            if (remaining.isNotEmpty()) out.add(remaining to pauseAfter)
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
        noiseScale: Float = 0.46f,
        masterAudio: Boolean = true,
    ): File {
        val finalSamples = synthesizeSamples(
            text = text,
            voice = voice,
            pitchSemitones = pitchSemitones,
            speed = speed,
            noiseScale = noiseScale,
            noiseScaleW = voice.baseNoiseScaleW,
            sentencePauseScale = 1.15f,
            roomMixOverride = null,
            masterAudio = masterAudio,
        )
        writePcm16Wav(finalSamples, sampleRate, outputFile)
        return outputFile
    }

    /**
     * Synthesize an ordered multi-character Khmer story / dialogue into one cohesive,
     * loudness-matched WAV file with distinct speaker voices, per-role mastering EQ,
     * dramatic ellipsis pauses, and blank-line scene breaks.
     */
    @Synchronized
    fun synthesizeDialogueToWav(
        lines: List<DialogueLine>,
        outputFile: File,
        preset: StoryPreset = StoryPreset.STORYTELLING,
        masterAudio: Boolean = true,
        onProgress: (current: Int, total: Int, line: DialogueLine) -> Unit = { _, _, _ -> },
        onPercentSpan: (startPct: Int, endPct: Int, label: String) -> Unit = { _, _, _ -> },
    ): File {
        if (lines.isEmpty()) {
            throw IllegalArgumentException("Dialogue script is empty.")
        }
        onPercentSpan(1, 3, "កំពុងរៀបចំសាច់រឿង និងផ្ទុកសំឡេង...")
        val weights = lines.map { it.text.trim().length.coerceAtLeast(10) }
        val totalWeight = weights.sum().coerceAtLeast(1)
        var cumWeight = 0

        val rendered = ArrayList<Pair<FloatArray, Int>>(lines.size)
        for ((idx, line) in lines.withIndex()) {
            onProgress(idx + 1, lines.size, line)
            val lineStartPct = (3 + ((cumWeight * 91L) / totalWeight).toInt()).coerceIn(3, 93)
            cumWeight += weights[idx]
            val lineEndPct = (3 + ((cumWeight * 91L) / totalWeight).toInt()).coerceIn(lineStartPct + 1, 94)
            val lineLabel = "កំពុងបង្កើត ${idx + 1}/${lines.size} • ${line.displayRole} [${line.tone.khmerLabel}]"
            onPercentSpan(lineStartPct, lineEndPct, lineLabel)

            val combinedPitch = (
                line.voice.basePitchOffset + line.tone.pitchSemitones + preset.pitchOffset
            ).coerceIn(-4.2f, 4.2f)
            val combinedSpeed = (
                line.voice.baseSpeedScale * line.tone.speed * preset.speedScale
            ).coerceIn(0.76f, 1.28f)
            val combinedNoise = (
                ((line.voice.baseNoiseScale + line.tone.noiseScale) * 0.5f) + preset.noiseDelta
            ).coerceIn(0.32f, 0.72f)
            val combinedNoiseW = ((line.voice.baseNoiseScaleW + preset.noiseScaleW) * 0.5f)
                .coerceIn(0.45f, 0.70f)

            val samples = try {
                synthesizeSamples(
                    text = line.text,
                    voice = line.voice,
                    pitchSemitones = combinedPitch,
                    speed = combinedSpeed,
                    noiseScale = combinedNoise,
                    noiseScaleW = combinedNoiseW,
                    sentencePauseScale = preset.pauseScale,
                    roomMixOverride = preset.roomMix,
                    masterAudio = masterAudio,
                    onSentenceSpan = { sentIdx, sentTotal ->
                        if (sentTotal > 1) {
                            val span = (lineEndPct - lineStartPct).coerceAtLeast(1)
                            val sStart = (lineStartPct + ((sentIdx * span) / sentTotal)).coerceIn(lineStartPct, lineEndPct - 1)
                            val sEnd = (lineStartPct + (((sentIdx + 1) * span) / sentTotal)).coerceIn(sStart + 1, lineEndPct)
                            onPercentSpan(sStart, sEnd, "$lineLabel (${sentIdx + 1}/$sentTotal)")
                        }
                    },
                )
            } catch (_: IllegalArgumentException) {
                continue
            }
            val pauseSec = if (idx < lines.lastIndex) {
                val nextLine = lines[idx + 1]
                val sameSpeaker = nextLine.voice.id == line.voice.id
                when {
                    nextLine.sceneBreakBefore ->
                        (SCENE_BREAK_PAUSE_SEC * preset.pauseScale).coerceIn(0.65f, 1.35f)
                    nextLine.tone == DialogueTone.ANGRY || line.tone == DialogueTone.ANGRY ->
                        preset.angryCutInSec
                    nextLine.tone == DialogueTone.TENSE || line.tone == DialogueTone.TENSE ->
                        (0.24f * preset.pauseScale).coerceIn(0.16f, 0.65f)
                    sameSpeaker -> (0.28f * preset.pauseScale).coerceIn(0.18f, 0.72f)
                    else -> (line.tone.pauseAfterSec * preset.pauseScale).coerceIn(0.22f, 0.95f)
                }
            } else {
                0f
            }
            rendered.add(samples to (pauseSec * sampleRate).roundToInt())
        }
        if (rendered.isEmpty()) {
            throw IllegalArgumentException("No supported Khmer characters found in dialogue script.")
        }
        onPercentSpan(95, 98, "កំពុងផ្សំសំឡេង & កែគុណភាព Audiobook...")
        val totalLen = rendered.sumOf { it.first.size + it.second }
        val combined = FloatArray(totalLen)
        var cursor = 0
        for ((wav, pauseLen) in rendered) {
            wav.copyInto(combined, cursor)
            cursor += wav.size + pauseLen
        }
        onPercentSpan(98, 99, "កំពុងរក្សាទុកឯកសារសំឡេង...")
        writePcm16Wav(combined, sampleRate, outputFile)
        onPercentSpan(100, 100, "បង្កើតរឿងនិទានរួចរាល់!")
        return outputFile
    }

    private fun synthesizeSamples(
        text: String,
        voice: OfflineVoice,
        pitchSemitones: Float,
        speed: Float,
        noiseScale: Float,
        noiseScaleW: Float,
        sentencePauseScale: Float,
        roomMixOverride: Float?,
        masterAudio: Boolean,
        onSentenceSpan: (sentIdx: Int, sentTotal: Int) -> Unit = { _, _ -> },
    ): FloatArray {
        ensureLoaded(voice)
        val env = ortEnv ?: error("ONNX Runtime environment unavailable.")
        val activeSession = session ?: error("ONNX session not initialized.")
        val inputNames = activeSession.inputNames
        val usesNativeScales = "scales" in inputNames
        val usesSid = "sid" in inputNames && voice.speakerId != null

        val prepared = if (voice.useKhmerNormalizer) KhmerTextNormalizer.normalize(text) else text.trim()
        val sentencePairs = if (voice.useKhmerNormalizer) {
            splitSentencesWithPauses(prepared)
        } else {
            listOf(prepared to 0.26f)
        }

        val pieces = ArrayList<Pair<FloatArray, Int>>(sentencePairs.size)
        val pitchFactor = 2.0.pow(pitchSemitones.toDouble() / 12.0).toFloat()
        val clampedSpeed = speed.coerceIn(0.65f, 1.65f)
        // Smooth, balanced VITS tuning: gives Khmer consonants & vowels clear breathing room.
        val tunedNoiseScale = noiseScale.coerceIn(0.28f, 0.78f)
        val tunedNoiseScaleW = noiseScaleW.coerceIn(0.45f, 0.72f)
        val tunedBaseLength = 1.08f

        for ((sentIdx, pair) in sentencePairs.withIndex()) {
            val (sent, basePauseSec) = pair
            onSentenceSpan(sentIdx, sentencePairs.size)
            val ids = try {
                tokenize(sent, skipBlankChar = voice.useKhmerNormalizer)
            } catch (_: IllegalArgumentException) {
                continue
            }
            if (ids.size < 3) continue

            val xTensor = OnnxTensor.createTensor(env, arrayOf(ids))
            val lenTensor = OnnxTensor.createTensor(env, longArrayOf(ids.size.toLong()))
            val sidTensor = if (usesSid) {
                val rawSid = voice.speakerId ?: 0L
                val safeSid = rawSid.mod(numSpeakers.toLong().coerceAtLeast(1L))
                OnnxTensor.createTensor(env, longArrayOf(safeSid))
            } else {
                null
            }
            val scalesTensor = if (usesNativeScales) {
                // Compensate VITS duration for pitch resampling so final speaking speed stays exact.
                val neuralLenScale = ((tunedBaseLength * pitchFactor) / clampedSpeed).coerceIn(0.58f, 1.85f)
                OnnxTensor.createTensor(
                    env,
                    floatArrayOf(tunedNoiseScale, neuralLenScale, tunedNoiseScaleW),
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
            val scaledPause = (basePauseSec * sentencePauseScale).coerceIn(0.16f, 0.95f)
            pieces.add(wavePiece to (scaledPause * sampleRate).roundToInt())
        }

        if (pieces.isEmpty()) {
            throw IllegalArgumentException("No supported Khmer characters found in text.")
        }

        val combined = if (pieces.size == 1) {
            pieces[0].first
        } else {
            val totalLen = pieces.withIndex().sumOf { (idx, pair) ->
                pair.first.size + if (idx < pieces.lastIndex) pair.second else 0
            }
            val out = FloatArray(totalLen)
            var cursor = 0
            for (i in pieces.indices) {
                val (wav, pauseLen) = pieces[i]
                wav.copyInto(out, cursor)
                cursor += wav.size
                if (i < pieces.lastIndex) cursor += pauseLen
            }
            out
        }

        // When native VITS length_scale handled speed + pitch compensation, resample only by pitchFactor.
        val resampleSpeed = if (usesNativeScales) 1f else clampedSpeed
        val adjusted = applyPitchAndSpeedCubic(combined, pitchSemitones, resampleSpeed)
        return if (masterAudio) {
            AudioMastering.master(
                rawSamples = adjusted,
                sampleRate = sampleRate,
                isMale = voice.isMale,
                profile = voice.masteringProfile,
                roomMixOverride = roomMixOverride,
            )
        } else {
            adjusted
        }
    }

    /**
     * High-quality 4-point Catmull-Rom cubic interpolation resampling.
     * Preserves consonant crispness much better than linear interpolation.
     */
    private fun applyPitchAndSpeedCubic(
        samples: FloatArray,
        pitchSemitones: Float,
        speed: Float,
    ): FloatArray {
        val n = samples.size
        if (n < 4) return samples
        val pitchFactor = 2.0.pow(pitchSemitones.toDouble() / 12.0)
        val rateRatio = (speed.toDouble() * pitchFactor).coerceIn(0.5, 2.2)
        if (kotlin.math.abs(rateRatio - 1.0) < 1e-3) return samples

        val newLen = (n / rateRatio).roundToInt().coerceAtLeast(1)
        val out = FloatArray(newLen)
        val maxIdx = n - 1
        for (i in 0 until newLen) {
            val pos = i * rateRatio
            val idx1 = pos.toInt().coerceIn(0, maxIdx)
            val t = (pos - idx1).toFloat()
            val p0 = samples[(idx1 - 1).coerceAtLeast(0)]
            val p1 = samples[idx1]
            val p2 = samples[(idx1 + 1).coerceAtMost(maxIdx)]
            val p3 = samples[(idx1 + 2).coerceAtMost(maxIdx)]
            val a = -0.5f * p0 + 1.5f * p1 - 1.5f * p2 + 0.5f * p3
            val b = p0 - 2.5f * p1 + 2.0f * p2 - 0.5f * p3
            val c = -0.5f * p0 + 0.5f * p2
            val d = p1
            out[i] = ((a * t + b) * t + c) * t + d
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
                    setRequestProperty("User-Agent", "KhmerVoiceAndroid/0.15.0")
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
