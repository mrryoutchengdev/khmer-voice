package com.khmervoice.app

/**
 * Expressive delivery tone tags supported per dialogue/story line.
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
        noiseScale = 0.50f,
        pauseAfterSec = 0.36f,
    ),
    HEAVY(
        khmerLabel = "ធ្ងន់",
        pitchSemitones = -2.0f,
        speed = 0.93f,
        noiseScale = 0.45f,
        pauseAfterSec = 0.42f,
    ),
    TENSE(
        khmerLabel = "តឹង",
        pitchSemitones = -0.7f,
        speed = 1.12f,
        noiseScale = 0.65f,
        pauseAfterSec = 0.22f,
    ),
    ANGRY(
        khmerLabel = "ខឹង",
        pitchSemitones = 0.9f,
        speed = 1.16f,
        noiseScale = 0.72f,
        pauseAfterSec = 0.20f,
    ),
    LIGHT(
        khmerLabel = "ស្រាល",
        pitchSemitones = 1.6f,
        speed = 1.04f,
        noiseScale = 0.55f,
        pauseAfterSec = 0.34f,
    );

    companion object {
        fun fromTag(rawTag: String): DialogueTone? {
            val t = rawTag.trim().lowercase()
            return when {
                t in listOf("ធ្ងន់", "heavy", "deep", "serious", "bass") -> HEAVY
                t in listOf("តឹង", "tense", "firm", "stern", "strict") -> TENSE
                t in listOf("ខឹង", "angry", "shout", "arguing", "mad", "intense") -> ANGRY
                t in listOf("ស្រាល", "light", "soft", "gentle", "sweet", "calm", "sad") -> LIGHT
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
) {
    fun formatScriptLine(): String = "$displayRole [${tone.khmerLabel}]: $text"
}

/**
 * Full automatic story & dialogue script parser for Khmer storytelling.
 *
 * - Maps explicit role labels directly to distinct real voices inside `khmer_multi_v1.onnx`:
 *     * `អ្នកនិទាន` / `narrator` → Narrator (rich calm storyteller)
 *     * `តួឯក` / `តួឯកប្រុស` / `ប្រុស` / `hero` / `lead` → Lead Male (9.6h voice)
 *     * `តួឯកស្រី` / `ស្រី` / `heroine` → Lead Female (8.5h voice)
 *     * `តួរង` / `តួរងប្រុស` / `មិត្តប្រុស` / `support` → Supporting Male (7.0h distinct voice)
 *     * `តួរងស្រី` / `មិត្តស្រី` → Supporting Female (8.3h distinct voice)
 *     * `តួកាច` / `តួចិត្តអាក្រក់` / `villain` / `boss` → Villain (distinct darker male voice)
 *     * `លោកតា` / `ប៉ា` / `ឪពុក` / `ពូ` / `តា` / `elder` → Elder Male (distinct older male voice)
 *     * `លោកយាយ` / `ម៉ែ` / `ម្តាយ` / `មីង` / `យាយ` / `mom` → Elder Female (warm older female)
 *     * `ក្មេងប្រុស` / `boy` → Boy
 *     * `ក្មេងស្រី` / `girl` → Girl
 * - Automatically assigns consistent DISTINCT voices to ANY custom character name
 *   (e.g., `សុខ:`, `ដារ៉ា:`, `បូផា:`, `វិសាល:`) across the whole story!
 * - In Auto mode for plain unlabeled stories, automatically detects narration (`អ្នកនិទាន`)
 *   vs dialogue lines (`តួឯកប្រុស` / `តួឯកស្រី` / `តួរង`) and detects tense/angry/heavy/light tone.
 */
object DialogueScript {

    const val SAMPLE_SCRIPT: String =
        "អ្នកនិទាន [ធម្មជាតិ]: នៅព្រឹកមួយនៅភូមិកំណើត រឿងរ៉ាវក៏បានចាប់ផ្តើម។\n" +
        "តួឯកប្រុស [តឹង]: ហេតុអ្វីថ្ងៃនេះអ្នកមកយឺតយ៉ាងនេះ?\n" +
        "តួឯកស្រី [ស្រាល]: សុំទោស ផ្លូវស្ទះខ្លាំងណាស់ ខ្ញុំប្រញាប់មកហើយ។\n" +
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
    private val TENSE_KEYWORDS = listOf(
        "ហេតុអ្វី", "ម៉េច", "មិនយល់ព្រម", "កុំ", "ប៉ុន្តែ", "បាត់", "យឺត", "ជឿ", "ភ្លេច", "ខុស", "ប្រញាប់"
    )
    private val HEAVY_KEYWORDS = listOf(
        "សំខាន់", "ដាច់ខាត", "ពិតប្រាកដ", "ត្រូវតែ", "សន្យា", "ចាំទុក", "ម៉ឺងម៉ាត់", "ធ្ងន់", "យូរហើយ", "ស្ងប់ស្ងាត់"
    )
    private val LIGHT_KEYWORDS = listOf(
        "សុំទោស", "សូម", "ចា៎", "អរគុណ", "អត់អីទេ", "មែនទេ", "ណា", "តោះ", "រីករាយ", "សុខសប្បាយ", "អូ"
    )
    private val NARRATION_KEYWORDS = listOf(
        "នៅថ្ងៃមួយ", "នៅព្រឹកមួយ", "នៅរាត្រី", "ក្រោយមក", "បន្ទាប់មក", "ភ្លាមនោះ", "តាំងពី", "រឿងរ៉ាវ",
        "បាននិយាយ", "បានសួរ", "បានឆ្លើយ", "បានដើរ", "បានឃើញ", "បានទៅ", "នៅភូមិ", "មានយុវជន", "មាននារី"
    )
    private val FEMALE_NAME_HINTS = listOf(
        "ស្រី", "នារី", "បូផា", "បុប្ផា", "ចន្ទ្រា", "ម៉ាលី", "ដានី", "សុភា", "កញ្ញា",
        "ណារី", "ពិសី", "ធីតា", "ចរិយា", "នីតា", "រចនា", "លីនដា", "សោភា", "វត្តី", "ស្រីនី", "ស្រីមុំ"
    )

    fun detectTone(text: String, isArgueTurn: Boolean = false): DialogueTone {
        val t = text.trim()
        if (ANGRY_KEYWORDS.any { t.contains(it) }) return DialogueTone.ANGRY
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
            r in listOf("អ្នកនិទាន", "និទាន", "អ្នកអាន", "narrator", "storyteller", "story") ->
                OfflineKhmerTts.NARRATOR_VOICE
            r in listOf("តួកាច", "តួចិត្តអាក្រក់", "តួឈ្នានីស", "មេកាច", "villain", "bad", "boss", "enemy") ->
                OfflineKhmerTts.VILLAIN_VOICE
            r in listOf("លោកតា", "តា", "ប៉ា", "ឪពុក", "ពូ", "អ៊ំប្រុស", "elder", "grandpa", "father", "dad") ->
                OfflineKhmerTts.ELDER_MALE_VOICE
            r in listOf("លោកយាយ", "យាយ", "ម៉ែ", "ម្តាយ", "មីង", "អ៊ំស្រី", "grandma", "mother", "mom") ->
                OfflineKhmerTts.ELDER_FEMALE_VOICE
            r in listOf("ក្មេងប្រុស", "កូនប្រុស", "boy", "kid") ->
                OfflineKhmerTts.BOY_VOICE
            r in listOf("ក្មេងស្រី", "កូនស្រី", "girl") ->
                OfflineKhmerTts.GIRL_VOICE
            r in listOf("តួរងស្រី", "មិត្តស្រី", "ប្អូនស្រី", "បងស្រី", "support_female", "sub_female", "side_f") ->
                OfflineKhmerTts.SUPPORT_FEMALE_VOICE
            r in listOf("តួរងប្រុស", "តួរង", "មិត្តប្រុស", "មិត្ត", "ប្អូនប្រុស", "បងប្រុស", "support", "support_male", "sub", "friend", "side_m") ->
                OfflineKhmerTts.SUPPORT_MALE_VOICE
            r in listOf("តួឯកស្រី", "ស្រី", "នារី", "heroine", "lead_female", "female", "woman", "f") ->
                OfflineKhmerTts.FEMALE_VOICE
            r in listOf("តួឯកប្រុស", "តួឯក", "ប្រុស", "hero", "lead", "lead_male", "male", "man", "m") ->
                OfflineKhmerTts.MALE_VOICE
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
     */
    fun parse(
        rawScript: String,
        startVoice: OfflineVoice = OfflineKhmerTts.MALE_VOICE,
        autoDetectTone: Boolean = true,
    ): List<DialogueLine> {
        val trimmedAll = rawScript.trim()
        if (trimmedAll.isEmpty()) return emptyList()

        val rawLines = trimmedAll.lines().map { it.trim() }.filter { it.isNotEmpty() }
        val workingLines = if (rawLines.size == 1 && !LABELED_LINE_REGEX.matches(rawLines[0])) {
            rawLines[0].split(SENTENCE_SPLIT_REGEX).map { it.trim() }.filter { it.isNotEmpty() }
        } else {
            rawLines
        }

        val out = ArrayList<DialogueLine>(workingLines.size)
        val customCast = HashMap<String, OfflineVoice>()
        var malePoolIdx = 0
        var femalePoolIdx = 0
        var nextAutoVoice = startVoice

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

        for (raw in workingLines) {
            val match = LABELED_LINE_REGEX.matchEntire(raw)
            if (match != null) {
                val rawSpeaker = match.groupValues[1].trim()
                val explicitTag = match.groupValues[2]
                val spoken = match.groupValues[3].trim()
                if (spoken.isEmpty()) continue

                val explicitVoice = guessExplicitRoleVoice(rawSpeaker)
                val voice = explicitVoice ?: assignCustomVoice(rawSpeaker, spoken)
                val label = explicitVoice?.shortLabel ?: rawSpeaker
                val isArguePrev = out.lastOrNull()?.tone in listOf(DialogueTone.TENSE, DialogueTone.ANGRY)
                val tone = if (explicitTag.isNotBlank()) {
                    DialogueTone.fromTag(explicitTag) ?: DialogueTone.NORMAL
                } else if (autoDetectTone && voice.id != OfflineKhmerTts.NARRATOR_VOICE.id) {
                    detectTone(spoken, isArgueTurn = isArguePrev)
                } else {
                    DialogueTone.NORMAL
                }
                out.add(DialogueLine(voice = voice, tone = tone, text = spoken, displayRole = label))
                nextAutoVoice = if (voice.isMale) OfflineKhmerTts.FEMALE_VOICE else OfflineKhmerTts.MALE_VOICE
            } else if (looksLikeNarration(raw)) {
                out.add(
                    DialogueLine(
                        voice = OfflineKhmerTts.NARRATOR_VOICE,
                        tone = DialogueTone.NORMAL,
                        text = raw,
                        displayRole = OfflineKhmerTts.NARRATOR_VOICE.shortLabel,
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
                    )
                )
                nextAutoVoice = when (chosenVoice.id) {
                    OfflineKhmerTts.MALE_VOICE.id -> OfflineKhmerTts.FEMALE_VOICE
                    OfflineKhmerTts.FEMALE_VOICE.id -> OfflineKhmerTts.SUPPORT_MALE_VOICE
                    else -> OfflineKhmerTts.MALE_VOICE
                }
            }
        }
        return out
    }

    /**
     * Format parsed dialogue/story lines back into an explicit editable Khmer script.
     */
    fun formatAutoScript(
        rawScript: String,
        startVoice: OfflineVoice = OfflineKhmerTts.MALE_VOICE,
    ): String {
        val lines = parse(rawScript, startVoice = startVoice, autoDetectTone = true)
        return lines.joinToString("\n") { it.formatScriptLine() }
    }
}
