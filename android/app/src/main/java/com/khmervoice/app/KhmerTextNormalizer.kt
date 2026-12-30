package com.khmervoice.app

import java.text.Normalizer

/**
 * Lightweight on-device Khmer text normalizer adapted from
 * LykheangPeng/Khmer_VITs_TTS (MIT license).
 *
 * Converts invisible characters, punctuation, Khmer/Arabic numerals, currencies
 * ($, ៛), percentages (%), and '&' into clean spoken Khmer words before TTS.
 * Preserves ellipsis (`…`) so the storytelling engine can insert dramatic pauses.
 */
object KhmerTextNormalizer {

    private val UNITS = arrayOf(
        "សូន្យ", "មួយ", "ពីរ", "បី", "បួន",
        "ប្រាំ", "ប្រាំមួយ", "ប្រាំពីរ", "ប្រាំបី", "ប្រាំបួន"
    )

    private val TENS = arrayOf(
        "", "ដប់", "ម្ភៃ", "សាមសិប", "សែសិប",
        "ហាសិប", "ហុកសិប", "ចិតសិប", "ប៉ែតសិប", "កៅសិប"
    )

    private val BIG = arrayOf(
        100_000L to "សែន",
        10_000L to "ម៉ឺន",
        1_000L to "ពាន់",
        100L to "រយ",
    )

    private val INVISIBLE_CHARS = setOf(
        '\u200B', '\u200C', '\u200D', '\u2060', '\uFEFF', '\u00AD', '\u17B4', '\u17B5'
    )

    private val DROP_PUNCT = setOf('“', '”', '„', '"', '«', '»', '‘', '’', '\'', '`', '´', '៙', '៘')
    private val SPACE_PUNCT = setOf(
        '(', ')', '[', ']', '{', '}', '<', '>', '•', '*', '#', '_', '/', '\\', '|', '~', '=',
        '\t', '\n', '\r'
    )

    private val ELLIPSIS_REGEX = Regex("""\.{3,}|…+""")
    private val THOUSANDS_REGEX = Regex("""(?<![\d.,])\d{1,3}(?:[,.]\d{3})+(?![\d]|[.,]\d)""")
    private val DOLLAR_PREFIX_REGEX = Regex("""\$\s*(\d+(?:[,.]\d{3})*)""")
    private val NUMBER_REGEX = Regex("""\d+""")
    private val DUP_PUNCT_REGEX = Regex("""([។៕?!,.:;\-])\1+""")
    private val MULTI_SPACE_REGEX = Regex("""\s+""")

    fun khmerNumber(value: Long): String {
        if (value == 0L) return UNITS[0]
        var n = value
        val sb = StringBuilder()
        if (n >= 1_000_000L) {
            sb.append(khmerNumber(n / 1_000_000L)).append("លាន")
            n %= 1_000_000L
        }
        for ((unitVal, word) in BIG) {
            val q = (n / unitVal).toInt()
            n %= unitVal
            if (q > 0) sb.append(UNITS[q]).append(word)
        }
        val tens = (n / 10L).toInt()
        val ones = (n % 10L).toInt()
        if (tens > 0) sb.append(TENS[tens])
        if (ones > 0) sb.append(UNITS[ones])
        return sb.toString()
    }

    private fun expandDigits(s: String): String {
        if ((s.length > 1 && s[0] == '0') || s.length > 12) {
            return buildString {
                for (ch in s) append(UNITS[ch - '0'])
            }
        }
        return khmerNumber(s.toLong())
    }

    fun normalize(text: String): String {
        val nfc = Normalizer.normalize(text, Normalizer.Form.NFC)
        val withEllipsis = ELLIPSIS_REGEX.replace(nfc, "…")
        val cleaned = buildString(withEllipsis.length) {
            for (ch in withEllipsis) {
                when {
                    ch in INVISIBLE_CHARS || ch in DROP_PUNCT -> Unit
                    ch in '០'..'៩' -> append(('0' + (ch - '០')))
                    ch in SPACE_PUNCT -> append(' ')
                    ch == '៚' || ch == '。' -> append('។')
                    ch == '–' || ch == '—' || ch == '‐' || ch == '‑' || ch == '−' -> append('-')
                    ch == '？' -> append('?')
                    ch == '！' -> append('!')
                    ch == '，' || ch == '、' -> append(',')
                    ch == '：' -> append(':')
                    ch == '；' -> append(';')
                    else -> append(ch)
                }
            }
        }

        var out = DOLLAR_PREFIX_REGEX.replace(cleaned) { "${it.groupValues[1]}ដុល្លារ" }
        out = out
            .replace("$", "ដុល្លារ")
            .replace("%", "ភាគរយ")
            .replace("៛", "រៀល")
            .replace("&", " និង ")

        out = THOUSANDS_REGEX.replace(out) { m ->
            m.value.replace(",", "").replace(".", "")
        }
        out = NUMBER_REGEX.replace(out) { m -> expandDigits(m.value) }
        out = DUP_PUNCT_REGEX.replace(out, "$1")
        out = MULTI_SPACE_REGEX.replace(out, " ").trim()
        return out
    }
}
