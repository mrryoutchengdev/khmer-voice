package com.khmervoice.app

/**
 * Expressive delivery tone tags supported per dialogue line.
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
        pitchSemitones = -2.2f,
        speed = 0.93f,
        noiseScale = 0.45f,
        pauseAfterSec = 0.42f,
    ),
    TENSE(
        khmerLabel = "តឹង",
        pitchSemitones = -0.8f,
        speed = 1.12f,
        noiseScale = 0.65f,
        pauseAfterSec = 0.22f,
    ),
    ANGRY(
        khmerLabel = "ខឹង",
        pitchSemitones = 1.0f,
        speed = 1.16f,
        noiseScale = 0.72f,
        pauseAfterSec = 0.20f,
    ),
    LIGHT(
        khmerLabel = "ស្រាល",
        pitchSemitones = 1.8f,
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
                t in listOf("ស្រាល", "light", "soft", "gentle", "sweet", "calm") -> LIGHT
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
) {
    fun formatScriptLine(): String {
        val spk = if (voice.id == OfflineKhmerTts.FEMALE_VOICE.id) "ស្រី" else "ប្រុស"
        return "$spk [${tone.khmerLabel}]: $text"
    }
}

/**
 * Parses sequential multi-character Khmer scripts with optional tone tags
 * and provides automatic speaker alternation + heuristic emotion/tone detection.
 *
 * Supported formats:
 *   - `ប្រុស [តឹង]: ហេតុអ្វីអ្នកមកយឺត?`
 *   - `ស្រី [ខឹង]: ខ្ញុំប្រញាប់មកហើយ!`
 *   - `ប្រុស: សួស្តី` / `M: ...` / `F: ...`
 *   - Plain lines without labels (auto-alternates Male/Female & detects tone).
 */
object DialogueScript {

    const val SAMPLE_SCRIPT: String =
        "ប្រុស [តឹង]: ហេតុអ្វីថ្ងៃនេះអ្នកមកយឺតយ៉ាងនេះ?\n" +
        "ស្រី [ស្រាល]: សុំទោស ផ្លូវស្ទះខ្លាំងណាស់ ខ្ញុំប្រញាប់មកហើយ។\n" +
        "ប្រុស [ធ្ងន់]: ដឹងទេថាខ្ញុំចាំអ្នកយូរហើយ វាសំខាន់ណាស់!\n" +
        "ស្រី [ខឹង]: បើអ្នកមិនស្តាប់ហេតុផលខ្ញុំសោះ កុំនិយាយទៀតអី!"

    private val LABELED_LINE_REGEX = Regex(
        """^\s*(ប្រុស|ស្រី|តួប្រុស|តួស្រី|male|female|man|woman|boy|girl|m|f)(?:\s*[\[(（]\s*([^\]\)）]+?)\s*[\])）])?\s*[:：\-–—]\s*(.+?)\s*$""",
        setOf(RegexOption.IGNORE_CASE),
    )

    private val SENTENCE_SPLIT_REGEX = Regex("""(?<=[។៕?!])\s+""")

    private val ANGRY_KEYWORDS = listOf(
        "ខឹង", "ស្អប់", "ឈប់", "កុំនិយាយ", "កុំមក", "ចេញទៅ", "ឆ្កួត", "មិនស្តាប់", "មិនអាច", "ឆាប់", "ល្មម"
    )
    private val TENSE_KEYWORDS = listOf(
        "ហេតុអ្វី", "ម៉េច", "មិនយល់ព្រម", "កុំ", "ប៉ុន្តែ", "បាត់", "យឺត", "ជឿ", "ភ្លេច", "ខុស"
    )
    private val HEAVY_KEYWORDS = listOf(
        "សំខាន់", "ដាច់ខាត", "ពិតប្រាកដ", "ត្រូវតែ", "សន្យា", "ចាំទុក", "ម៉ឺងម៉ាត់", "ធ្ងន់", "យូរហើយ"
    )
    private val LIGHT_KEYWORDS = listOf(
        "សុំទោស", "សូម", "ចា៎", "អរគុណ", "អត់អីទេ", "មែនទេ", "ណា", "តោះ", "រីករាយ", "សុខសប្បាយ"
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

    private fun resolveVoice(rawSpeaker: String): OfflineVoice {
        return when (rawSpeaker.trim().lowercase()) {
            "ស្រី", "តួស្រី", "female", "woman", "girl", "f" -> OfflineKhmerTts.FEMALE_VOICE
            else -> OfflineKhmerTts.MALE_VOICE
        }
    }

    /**
     * Parse user text into ordered [DialogueLine] entries.
     * Any unlabeled line automatically alternates speaker and auto-detects tone.
     */
    fun parse(
        rawScript: String,
        startVoice: OfflineVoice = OfflineKhmerTts.MALE_VOICE,
        autoDetectTone: Boolean = true,
    ): List<DialogueLine> {
        val trimmedAll = rawScript.trim()
        if (trimmedAll.isEmpty()) return emptyList()

        val rawLines = trimmedAll.lines().map { it.trim() }.filter { it.isNotEmpty() }
        // If user pasted a single paragraph with multiple sentences and no speaker tag, split by sentence.
        val workingLines = if (rawLines.size == 1 && !LABELED_LINE_REGEX.matches(rawLines[0])) {
            rawLines[0].split(SENTENCE_SPLIT_REGEX).map { it.trim() }.filter { it.isNotEmpty() }
        } else {
            rawLines
        }

        val out = ArrayList<DialogueLine>(workingLines.size)
        var nextAutoVoice = startVoice

        for (raw in workingLines) {
            val match = LABELED_LINE_REGEX.matchEntire(raw)
            if (match != null) {
                val voice = resolveVoice(match.groupValues[1])
                val explicitTag = match.groupValues[2]
                val spoken = match.groupValues[3].trim()
                if (spoken.isEmpty()) continue
                val tone = if (explicitTag.isNotBlank()) {
                    DialogueTone.fromTag(explicitTag) ?: DialogueTone.NORMAL
                } else if (autoDetectTone) {
                    detectTone(spoken, isArgueTurn = out.lastOrNull()?.tone in listOf(DialogueTone.TENSE, DialogueTone.ANGRY))
                } else {
                    DialogueTone.NORMAL
                }
                out.add(DialogueLine(voice = voice, tone = tone, text = spoken))
                nextAutoVoice = if (voice.id == OfflineKhmerTts.MALE_VOICE.id) {
                    OfflineKhmerTts.FEMALE_VOICE
                } else {
                    OfflineKhmerTts.MALE_VOICE
                }
            } else {
                val tone = if (autoDetectTone) {
                    detectTone(raw, isArgueTurn = out.lastOrNull()?.tone in listOf(DialogueTone.TENSE, DialogueTone.ANGRY))
                } else {
                    DialogueTone.NORMAL
                }
                out.add(DialogueLine(voice = nextAutoVoice, tone = tone, text = raw))
                nextAutoVoice = if (nextAutoVoice.id == OfflineKhmerTts.MALE_VOICE.id) {
                    OfflineKhmerTts.FEMALE_VOICE
                } else {
                    OfflineKhmerTts.MALE_VOICE
                }
            }
        }
        return out
    }

    /**
     * Format parsed dialogue lines back into an explicit editable Khmer script.
     */
    fun formatAutoScript(
        rawScript: String,
        startVoice: OfflineVoice = OfflineKhmerTts.MALE_VOICE,
    ): String {
        val lines = parse(rawScript, startVoice = startVoice, autoDetectTone = true)
        return lines.joinToString("\n") { it.formatScriptLine() }
    }
}
