package com.khmervoice.app

/**
 * Expressive delivery tone tags tuned specifically for natural Khmer storytelling.
 * Pitch offsets are kept modest so VITS stays warm and natural without robotic artifacts.
 */
enum class DialogueTone(
    val khmerLabel: String,
    val pitchSemitones: Float,
    val speed: Float,
    val noiseScale: Float,
    val pauseAfterSec: Float,
) {
    NORMAL(
        khmerLabel = "ធម្មជាតិ",
        pitchSemitones = 0.0f,
        speed = 1.00f,
        noiseScale = 0.46f,
        pauseAfterSec = 0.38f,
    ),
    WARM(
        khmerLabel = "កក់ក្តៅ",
        pitchSemitones = -0.3f,
        speed = 0.94f,
        noiseScale = 0.42f,
        pauseAfterSec = 0.44f,
    ),
    SOFT(
        khmerLabel = "ស្រទន់",
        pitchSemitones = -0.2f,
        speed = 0.91f,
        noiseScale = 0.40f,
        pauseAfterSec = 0.46f,
    ),
    SAD(
        khmerLabel = "កម្សត់",
        pitchSemitones = -0.9f,
        speed = 0.88f,
        noiseScale = 0.42f,
        pauseAfterSec = 0.52f,
    ),
    HEAVY(
        khmerLabel = "ធ្ងន់",
        pitchSemitones = -1.6f,
        speed = 0.93f,
        noiseScale = 0.44f,
        pauseAfterSec = 0.44f,
    ),
    TENSE(
        khmerLabel = "តឹង",
        pitchSemitones = -0.5f,
        speed = 1.09f,
        noiseScale = 0.60f,
        pauseAfterSec = 0.24f,
    ),
    ANGRY(
        khmerLabel = "ខឹង",
        pitchSemitones = 0.7f,
        speed = 1.13f,
        noiseScale = 0.66f,
        pauseAfterSec = 0.20f,
    ),
    LIGHT(
        khmerLabel = "ស្រាល",
        pitchSemitones = 1.1f,
        speed = 1.03f,
        noiseScale = 0.50f,
        pauseAfterSec = 0.36f,
    );

    companion object {
        fun fromTag(rawTag: String): DialogueTone? {
            val t = rawTag.trim().lowercase()
            return when {
                t in listOf("កក់ក្តៅ", "warm", "story", "calm") -> WARM
                t in listOf("ស្រទន់", "ផ្អែម", "ខ្សឹប", "soft", "gentle", "sweet", "whisper", "romantic") -> SOFT
                t in listOf("កម្សត់", "សោកសៅ", "ក្រៀមក្រំ", "sad", "sorrow", "cry") -> SAD
                t in listOf("ធ្ងន់", "heavy", "deep", "serious", "bass") -> HEAVY
                t in listOf("តឹង", "tense", "firm", "stern", "strict") -> TENSE
                t in listOf("ខឹង", "angry", "shout", "arguing", "mad", "intense") -> ANGRY
                t in listOf("ស្រាល", "light", "bright", "happy", "cheerful") -> LIGHT
                t in listOf("ធម្មជាតិ", "normal", "natural", "default") -> NORMAL
                else -> null
            }
        }
    }
}

data class DialogueLine(
    val voice: OfflineVoice,
    val tone: DialogueTone,
    val text: String,
    val displayRole: String = voice.shortLabel,
    val sceneBreakBefore: Boolean = false,
) {
    fun formatScriptLine(): String = "$displayRole [${tone.khmerLabel}]: $text"
}

/**
 * Full automatic story & dialogue script parser tailored for Khmer storytelling (`រឿងនិទានខ្មែរ`).
 *
 * Distinct speaker IDs inside `khmer_multi_v1.onnx`:
 * - `អ្នកនិទាន` / `narrator` → **speaker 9** (rich warm mature male narrator)
 * - `អ្នកនិទានស្រី` → **speaker 1** (warm female narrator)
 * - `តួឯកប្រុស` / `ព្រះអង្គម្ចាស់` / `សង្សារប្រុស` / `បង` → **speaker 5** (distinct from narrator!)
 * - `តួឯកស្រី` / `ព្រះនាង` / `សង្សារស្រី` / `អូន` → **speaker 3** (silky lead female)
 * - `តួរងប្រុស` / `សេនា` → **speaker 6** (supporting male)
 * - `តួរងស្រី` → **speaker 1** (supporting female)
 * - `តួកាច` / `យក្ស` / `ស្ដេចកាច` → **speaker 6** (darker villain EQ)
 * - `លោកតា` / `ព្រះរាជា` / `ព្រះបិតា` / `ឥសី` / `ប៉ា` → **speaker 7** (elder male EQ)
 * - `លោកយាយ` / `ព្រះមាតា` / `ម៉ែ` → **speaker 1** (elder female EQ)
 * - `ក្មេងប្រុស` / `ក្មេងស្រី` → young EQ
 * - Blank lines between paragraphs trigger a cinematic **scene break pause**!
 */
object DialogueScript {

    const val SAMPLE_SCRIPT: String =
        "អ្នកនិទាន [កក់ក្តៅ]: នៅព្រឹកមួយនៅភូមិកំណើត រឿងរ៉ាវក៏បានចាប់ផ្តើម...\n" +
        "តួឯកប្រុស [តឹង]: ហេតុអ្វីថ្ងៃនេះអ្នកមកយឺតយ៉ាងនេះ?\n" +
        "តួឯកស្រី [ស្រទន់]: សុំទោស ផ្លូវស្ទះខ្លាំងណាស់ ខ្ញុំប្រញាប់មកហើយ។\n" +
        "តួរងប្រុស [ធម្មជាតិ]: កុំប្រកែកគ្នាអី! មានរឿងសំខាន់ត្រូវប្រាប់អ្នកទាំងពីរ។\n" +
        "តួកាច [ខឹង]: ឈប់នៅទីនោះភ្លាម! គ្មានអ្នកណាទៅណាបានទេ!\n" +
        "លោកតា [ធ្ងន់]: ស្ងប់ស្ងាត់សិនចៅ! ដោះស្រាយគ្នាដោយហេតុផល។"

    private val LABELED_LINE_REGEX = Regex(
        """^\s*([^:：\[\](（\n]{1,28}?)(?:\s*[\[(（]\s*([^\]\)）]+?)\s*[\])）])?\s*[:：]\s*(.+?)\s*$"""
    )

    private val SENTENCE_SPLIT_REGEX = Regex("""(?<=[។៕?!])\s+""")

    private val ANGRY_KEYWORDS = listOf(
        "ខឹង", "ស្អប់", "ឈប់", "កុំនិយាយ", "កុំមក", "ចេញទៅ", "ឆ្កួត", "មិនស្តាប់", "មិនអាច", "ឆាប់", "ល្មម", "ភ្លាម"
    )
    private val SAD_KEYWORDS = listOf(
        "កម្សត់", "សោកសៅ", "យំ", "ឈឺចាប់", "បែកគ្នា", "លាហើយ", "នឹកណាស់", "ក្រៀមក្រំ", "ស្តាយ", "បាត់បង់"
    )
    private val SOFT_KEYWORDS = listOf(
        "ស្រឡាញ់", "សង្សារ", "បេះដូង", "ផ្អែម", "ថ្នម", "ខ្សឹប", "សុំទោស", "នឹក", "ចាំបង", "ចាំអូន", "ជានិច្ច"
    )
    private val TENSE_KEYWORDS = listOf(
        "ហេតុអ្វី", "ម៉េច", "មិនយល់ព្រម", "កុំ", "ប៉ុន្តែ", "បាត់", "យឺត", "ជឿ", "ភ្លេច", "ខុស", "ប្រញាប់"
    )
    private val HEAVY_KEYWORDS = listOf(
        "សំខាន់", "ដាច់ខាត", "ពិតប្រាកដ", "ត្រូវតែ", "សន្យា", "ចាំទុក", "ម៉ឺងម៉ាត់", "ធ្ងន់", "យូរហើយ", "ស្ងប់ស្ងាត់"
    )
    private val LIGHT_KEYWORDS = listOf(
        "សូម", "ចា៎", "អរគុណ", "អត់អីទេ", "មែនទេ", "ណា", "តោះ", "រីករាយ", "សុខសប្បាយ", "អូ"
    )
    private val NARRATION_KEYWORDS = listOf(
        "កាលពី", "នៅថ្ងៃមួយ", "នៅព្រឹកមួយ", "នៅរាត្រី", "ក្រោយមក", "បន្ទាប់មក", "ភ្លាមនោះ", "តាំងពី", "រឿងរ៉ាវ",
        "បាននិយាយ", "បានសួរ", "បានឆ្លើយ", "បានដើរ", "បានឃើញ", "បានទៅ", "នៅភូមិ", "នៅនគរ", "មានយុវជន", "មាននារី",
        "មានព្រះ", "មានស្តេច"
    )
    private val FEMALE_NAME_HINTS = listOf(
        "ស្រី", "នារី", "ព្រះនាង", "ក្សត្រី", "បូផា", "បុប្ផា", "ចន្ទ្រា", "ម៉ាលី", "ដានី", "សុភា", "កញ្ញា",
        "ណារី", "ពិសី", "ធីតា", "ចរិយា", "នីតា", "រចនា", "លីនដា", "សោភា", "វត្តី", "ស្រីនី", "ស្រីមុំ", "អូន"
    )

    fun detectTone(text: String, isArgueTurn: Boolean = false): DialogueTone {
        val t = text.trim()
        if (ANGRY_KEYWORDS.any { t.contains(it) }) return DialogueTone.ANGRY
        if (SAD_KEYWORDS.any { t.contains(it) }) return DialogueTone.SAD
        if (SOFT_KEYWORDS.any { t.contains(it) }) return DialogueTone.SOFT
        if (TENSE_KEYWORDS.any { t.contains(it) }) return DialogueTone.TENSE
        if (HEAVY_KEYWORDS.any { t.contains(it) }) return DialogueTone.HEAVY
        if (LIGHT_KEYWORDS.any { t.contains(it) }) return DialogueTone.LIGHT
        if (t.endsWith("!")) return if (isArgueTurn) DialogueTone.ANGRY else DialogueTone.TENSE
        if (t.endsWith("?")) return DialogueTone.TENSE
        return DialogueTone.NORMAL
    }

    private fun looksLikeNarration(text: String): Boolean {
        val t = text.trim()
        if (t.contains("“") || t.contains("\"") || t.contains("«") || t.endsWith("?") || t.endsWith("!")) {
            return false
        }
        return NARRATION_KEYWORDS.any { t.contains(it) }
    }

    private fun guessExplicitRoleVoice(rawName: String): OfflineVoice? {
        val r = rawName.trim().lowercase()
        return when {
            r in listOf("អ្នកនិទានស្រី", "និទានស្រី", "អ្នកអានស្រី", "female_narrator") ->
                OfflineKhmerTts.NARRATOR_FEMALE_VOICE
            r in listOf("អ្នកនិទាន", "និទាន", "អ្នកអាន", "narrator", "storyteller", "story") ->
                OfflineKhmerTts.NARRATOR_VOICE
            r in listOf("តួកាច", "តួចិត្តអាក្រក់", "តួឈ្នានីស", "មេកាច", "យក្ស", "ស្តេចកាច", "ស្ដេចកាច", "អសុរៈ", "villain", "bad", "boss", "enemy") ->
                OfflineKhmerTts.VILLAIN_VOICE
            r in listOf("លោកតា", "តា", "ប៉ា", "ឪពុក", "ពូ", "អ៊ំប្រុស", "ព្រះរាជា", "ព្រះបិតា", "ស្តេច", "ស្ដេច", "ឥសី", "តាឥសី", "អ្នកតា", "elder", "grandpa", "father", "dad", "king") ->
                OfflineKhmerTts.ELDER_MALE_VOICE
            r in listOf("លោកយាយ", "យាយ", "ម៉ែ", "ម្តាយ", "ម្ដាយ", "មីង", "អ៊ំស្រី", "ព្រះមាតា", "ម្ចាស់ក្សត្រីមាតា", "grandma", "mother", "mom", "queen_mother") ->
                OfflineKhmerTts.ELDER_FEMALE_VOICE
            r in listOf("ក្មេងប្រុស", "កូនប្រុស", "boy", "kid") ->
                OfflineKhmerTts.BOY_VOICE
            r in listOf("ក្មេងស្រី", "កូនស្រី", "girl") ->
                OfflineKhmerTts.GIRL_VOICE
            r in listOf("តួរងស្រី", "មិត្តស្រី", "ប្អូនស្រី", "បងស្រី", "នាងស្នំ", "support_female", "sub_female", "side_f") ->
                OfflineKhmerTts.SUPPORT_FEMALE_VOICE
            r in listOf("តួរងប្រុស", "តួរង", "មិត្តប្រុស", "មិត្ត", "ប្អូនប្រុស", "បងប្រុស", "សេនា", "អាមាត្យ", "support", "support_male", "sub", "friend", "side_m") ->
                OfflineKhmerTts.SUPPORT_MALE_VOICE
            r in listOf(
                "តួឯកស្រី", "ស្រី", "នារី", "ព្រះនាង", "ម្ចាស់ក្សត្រី", "សង្សារស្រី", "អូន", "នាង", "កូនក្រមុំ",
                "heroine", "lead_female", "female", "woman", "princess", "girlfriend", "f",
            ) -> OfflineKhmerTts.FEMALE_VOICE
            r in listOf(
                "តួឯកប្រុស", "តួឯក", "ប្រុស", "ព្រះអង្គម្ចាស់", "ម្ចាស់ប្រុស", "រាជបុត្រ", "សង្សារប្រុស", "គូស្នេហ៍ប្រុស",
                "បង", "កំលោះ", "យុវជន", "hero", "lead", "lead_male", "male", "man", "prince", "boyfriend", "m",
            ) -> OfflineKhmerTts.STORY_MALE_VOICE
            else -> null
        }
    }

    private fun looksFemale(name: String, spokenText: String): Boolean {
        val low = name.lowercase()
        if (FEMALE_NAME_HINTS.any { low.contains(it) }) return true
        if (spokenText.contains("ចា៎") || spokenText.contains("ចាស")) return true
        return false
    }

    /**
     * Parse user text into ordered [DialogueLine] entries with full auto-cast support.
     * Blank lines between paragraphs mark a cinematic scene break (`sceneBreakBefore = true`).
     */
    fun parse(
        rawScript: String,
        startVoice: OfflineVoice = OfflineKhmerTts.STORY_MALE_VOICE,
        autoDetectTone: Boolean = true,
    ): List<DialogueLine> {
        val trimmedAll = rawScript.trim()
        if (trimmedAll.isEmpty()) return emptyList()

        val allLines = trimmedAll.lines().map { it.trim() }
        val nonEmptyCount = allLines.count { it.isNotEmpty() }
        val singleUnlabeled = nonEmptyCount == 1 && !LABELED_LINE_REGEX.matches(allLines.first { it.isNotEmpty() })

        val workingEntries: List<Pair<String, Boolean>> = if (singleUnlabeled) {
            allLines.first { it.isNotEmpty() }
                .split(SENTENCE_SPLIT_REGEX)
                .map { it.trim() }
                .filter { it.isNotEmpty() }
                .map { it to false }
        } else {
            val entries = ArrayList<Pair<String, Boolean>>(allLines.size)
            var pendingBreak = false
            for (ln in allLines) {
                if (ln.isEmpty()) {
                    if (entries.isNotEmpty()) pendingBreak = true
                } else {
                    entries.add(ln to pendingBreak)
                    pendingBreak = false
                }
            }
            entries
        }

        val out = ArrayList<DialogueLine>(workingEntries.size)
        val customCast = HashMap<String, OfflineVoice>()
        var malePoolIdx = 0
        var femalePoolIdx = 0
        var nextAutoVoice = if (startVoice.isMale) OfflineKhmerTts.STORY_MALE_VOICE else OfflineKhmerTts.FEMALE_VOICE

        fun assignCustomVoice(charName: String, spokenText: String): OfflineVoice {
            val key = charName.trim().lowercase()
            customCast[key]?.let { return it }
            val assigned = if (looksFemale(charName, spokenText)) {
                OfflineKhmerTts.FEMALE_CAST_POOL[femalePoolIdx++ % OfflineKhmerTts.FEMALE_CAST_POOL.size]
            } else {
                OfflineKhmerTts.MALE_CAST_POOL[malePoolIdx++ % OfflineKhmerTts.MALE_CAST_POOL.size]
            }
            customCast[key] = assigned
            return assigned
        }

        for ((raw, sceneBreak) in workingEntries) {
            val match = LABELED_LINE_REGEX.matchEntire(raw)
            if (match != null) {
                val rawSpeaker = match.groupValues[1].trim()
                val explicitTag = match.groupValues[2]
                val spoken = match.groupValues[3].trim()
                if (spoken.isEmpty()) continue

                val explicitVoice = guessExplicitRoleVoice(rawSpeaker)
                val voice = explicitVoice ?: assignCustomVoice(rawSpeaker, spoken)
                val label = rawSpeaker.ifEmpty { explicitVoice?.shortLabel ?: voice.shortLabel }
                val isNarrator = voice.id == OfflineKhmerTts.NARRATOR_VOICE.id ||
                    voice.id == OfflineKhmerTts.NARRATOR_FEMALE_VOICE.id
                val isArguePrev = out.lastOrNull()?.tone in listOf(DialogueTone.TENSE, DialogueTone.ANGRY)
                val tone = if (explicitTag.isNotBlank()) {
                    DialogueTone.fromTag(explicitTag) ?: if (isNarrator) DialogueTone.WARM else DialogueTone.NORMAL
                } else if (autoDetectTone && !isNarrator) {
                    detectTone(spoken, isArgueTurn = isArguePrev)
                } else if (isNarrator) {
                    DialogueTone.WARM
                } else {
                    DialogueTone.NORMAL
                }
                out.add(
                    DialogueLine(
                        voice = voice,
                        tone = tone,
                        text = spoken,
                        displayRole = label,
                        sceneBreakBefore = sceneBreak,
                    )
                )
                nextAutoVoice = if (voice.isMale) OfflineKhmerTts.FEMALE_VOICE else OfflineKhmerTts.STORY_MALE_VOICE
            } else if (looksLikeNarration(raw)) {
                out.add(
                    DialogueLine(
                        voice = OfflineKhmerTts.NARRATOR_VOICE,
                        tone = DialogueTone.WARM,
                        text = raw,
                        displayRole = OfflineKhmerTts.NARRATOR_VOICE.shortLabel,
                        sceneBreakBefore = sceneBreak,
                    )
                )
            } else {
                val isArguePrev = out.lastOrNull()?.tone in listOf(DialogueTone.TENSE, DialogueTone.ANGRY)
                val tone = if (autoDetectTone) detectTone(raw, isArgueTurn = isArguePrev) else DialogueTone.NORMAL
                val chosenVoice = if (looksFemale("", raw)) {
                    OfflineKhmerTts.FEMALE_VOICE
                } else {
                    nextAutoVoice
                }
                out.add(
                    DialogueLine(
                        voice = chosenVoice,
                        tone = tone,
                        text = raw,
                        displayRole = chosenVoice.shortLabel,
                        sceneBreakBefore = sceneBreak,
                    )
                )
                nextAutoVoice = when (chosenVoice.id) {
                    OfflineKhmerTts.STORY_MALE_VOICE.id -> OfflineKhmerTts.FEMALE_VOICE
                    OfflineKhmerTts.FEMALE_VOICE.id -> OfflineKhmerTts.SUPPORT_MALE_VOICE
                    else -> OfflineKhmerTts.STORY_MALE_VOICE
                }
            }
        }
        return out
    }

    /**
     * Format parsed dialogue/story lines back into an explicit editable Khmer script,
     * preserving scene breaks between paragraphs.
     */
    fun formatAutoScript(
        rawScript: String,
        startVoice: OfflineVoice = OfflineKhmerTts.STORY_MALE_VOICE,
    ): String {
        val lines = parse(rawScript, startVoice = startVoice, autoDetectTone = true)
        return buildString {
            lines.forEachIndexed { idx, line ->
                if (idx > 0) {
                    append(if (line.sceneBreakBefore) "\n\n" else "\n")
                }
                append(line.formatScriptLine())
            }
        }
    }
}
