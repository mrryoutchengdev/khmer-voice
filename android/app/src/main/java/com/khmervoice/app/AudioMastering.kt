package com.khmervoice.app

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Zero-dependency, lightweight broadcast audio mastering pipeline for on-device Khmer TTS.
 *
 * Processing chain (runs in ~1–3 ms on phone CPU at 22,050 Hz):
 *  1. Trim excessive leading/trailing silence (keeps a 25 ms cushion).
 *  2. 75 Hz high-pass filter (removes DC offset and sub-bass rumble).
 *  3. Subtle low-shelf warmth EQ (180 Hz; warmer for male, lighter for female).
 *  4. Presence peaking EQ (3.2 kHz, +2.0 dB) for crisp Khmer consonants/vowels.
 *  5. Gentle high-shelf de-harsh filter (7.5 kHz, -1.5 dB) to tame VITS vocoder hiss.
 *  6. RMS loudness normalization (target 0.17) + smooth tanh soft-limiter (ceiling 0.95).
 *  7. Cosine fade-in (12 ms) and fade-out (20 ms) to prevent clicks/pops.
 */
object AudioMastering {

    private class Biquad(
        private val b0: Double,
        private val b1: Double,
        private val b2: Double,
        private val a1: Double,
        private val a2: Double,
    ) {
        private var z1 = 0.0
        private var z2 = 0.0

        fun process(input: FloatArray) {
            for (i in input.indices) {
                val x = input[i].toDouble()
                val y = b0 * x + z1
                z1 = b1 * x - a1 * y + z2
                z2 = b2 * x - a2 * y
                input[i] = y.toFloat()
            }
        }

        companion object {
            fun highPass(sr: Int, freqHz: Double, q: Double = 0.707): Biquad {
                val w0 = 2.0 * PI * freqHz / sr
                val cosW = cos(w0)
                val alpha = sin(w0) / (2.0 * q)
                val a0 = 1.0 + alpha
                return Biquad(
                    b0 = ((1.0 + cosW) * 0.5) / a0,
                    b1 = (-(1.0 + cosW)) / a0,
                    b2 = ((1.0 + cosW) * 0.5) / a0,
                    a1 = (-2.0 * cosW) / a0,
                    a2 = (1.0 - alpha) / a0,
                )
            }

            fun peaking(sr: Int, freqHz: Double, gainDb: Double, q: Double = 1.0): Biquad {
                val a = 10.0.pow(gainDb / 40.0)
                val w0 = 2.0 * PI * freqHz / sr
                val cosW = cos(w0)
                val alpha = sin(w0) / (2.0 * q)
                val a0 = 1.0 + alpha / a
                return Biquad(
                    b0 = (1.0 + alpha * a) / a0,
                    b1 = (-2.0 * cosW) / a0,
                    b2 = (1.0 - alpha * a) / a0,
                    a1 = (-2.0 * cosW) / a0,
                    a2 = (1.0 - alpha / a) / a0,
                )
            }

            fun lowShelf(sr: Int, freqHz: Double, gainDb: Double, slope: Double = 0.8): Biquad {
                val a = 10.0.pow(gainDb / 40.0)
                val w0 = 2.0 * PI * freqHz / sr
                val cosW = cos(w0)
                val sinW = sin(w0)
                val alpha = sinW / 2.0 * sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
                val twoSqrtAAlpha = 2.0 * sqrt(a) * alpha
                val a0 = (a + 1.0) + (a - 1.0) * cosW + twoSqrtAAlpha
                return Biquad(
                    b0 = (a * ((a + 1.0) - (a - 1.0) * cosW + twoSqrtAAlpha)) / a0,
                    b1 = (2.0 * a * ((a - 1.0) - (a + 1.0) * cosW)) / a0,
                    b2 = (a * ((a + 1.0) - (a - 1.0) * cosW - twoSqrtAAlpha)) / a0,
                    a1 = (-2.0 * ((a - 1.0) + (a + 1.0) * cosW)) / a0,
                    a2 = ((a + 1.0) + (a - 1.0) * cosW - twoSqrtAAlpha) / a0,
                )
            }

            fun highShelf(sr: Int, freqHz: Double, gainDb: Double, slope: Double = 0.8): Biquad {
                val a = 10.0.pow(gainDb / 40.0)
                val w0 = 2.0 * PI * freqHz / sr
                val cosW = cos(w0)
                val sinW = sin(w0)
                val alpha = sinW / 2.0 * sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
                val twoSqrtAAlpha = 2.0 * sqrt(a) * alpha
                val a0 = (a + 1.0) - (a - 1.0) * cosW + twoSqrtAAlpha
                return Biquad(
                    b0 = (a * ((a + 1.0) + (a - 1.0) * cosW + twoSqrtAAlpha)) / a0,
                    b1 = (-2.0 * a * ((a - 1.0) + (a + 1.0) * cosW)) / a0,
                    b2 = (a * ((a + 1.0) + (a - 1.0) * cosW - twoSqrtAAlpha)) / a0,
                    a1 = (2.0 * ((a - 1.0) - (a + 1.0) * cosW)) / a0,
                    a2 = ((a + 1.0) - (a - 1.0) * cosW - twoSqrtAAlpha) / a0,
                )
            }
        }
    }

    /**
     * Polish synthesized mono speech waveform in-place / returning trimmed mastered samples.
     */
    fun master(
        rawSamples: FloatArray,
        sampleRate: Int,
        isMale: Boolean,
        targetRms: Float = 0.17f,
    ): FloatArray {
        if (rawSamples.isEmpty()) return rawSamples

        val trimmed = trimSilence(rawSamples, sampleRate)
        if (trimmed.isEmpty()) return rawSamples

        // 1. Sub-bass & DC rumble removal
        Biquad.highPass(sampleRate, 75.0).process(trimmed)

        // 2. Gentle tonal shaping (body warmth + Khmer consonant clarity + tame vocoder buzz)
        val warmthDb = if (isMale) 1.8 else 0.6
        val warmthFreq = if (isMale) 165.0 else 220.0
        Biquad.lowShelf(sampleRate, warmthFreq, warmthDb).process(trimmed)

        val nyquist = sampleRate * 0.5
        if (nyquist > 3800.0) {
            Biquad.peaking(sampleRate, 3200.0, 2.0, q = 1.0).process(trimmed)
        }
        if (nyquist > 8200.0) {
            Biquad.highShelf(sampleRate, 7500.0, -1.6).process(trimmed)
        }

        // 3. RMS loudness normalization with safe gain cap
        var sumSq = 0.0
        for (s in trimmed) {
            sumSq += (s * s).toDouble()
        }
        val rms = sqrt(sumSq / trimmed.size).toFloat()
        if (rms > 1e-4f) {
            val gain = (targetRms / rms).coerceIn(0.4f, 4.5f)
            for (i in trimmed.indices) {
                val amplified = trimmed[i] * gain
                // Smooth soft limiter above 0.80 so peaks stay warm and clip-free.
                trimmed[i] = softLimit(amplified)
            }
        }

        // 4. Short cosine fade-in/out to eliminate clicks at utterance boundaries
        applyFade(trimmed, fadeInSamples = (sampleRate * 0.012).toInt(), fadeOutSamples = (sampleRate * 0.020).toInt())
        return trimmed
    }

    private fun trimSilence(samples: FloatArray, sampleRate: Int, threshold: Float = 0.004f): FloatArray {
        var start = 0
        while (start < samples.size && abs(samples[start]) < threshold) {
            start++
        }
        if (start >= samples.size) return samples

        var end = samples.size - 1
        while (end > start && abs(samples[end]) < threshold) {
            end--
        }
        val pad = (sampleRate * 0.025).toInt()
        val from = (start - pad).coerceAtLeast(0)
        val to = (end + 1 + pad).coerceAtMost(samples.size)
        return samples.copyOfRange(from, to)
    }

    private fun softLimit(x: Float, knee: Float = 0.80f, ceiling: Float = 0.95f): Float {
        val ax = abs(x)
        if (ax <= knee) return x
        val headroom = ceiling - knee
        val compressed = knee + headroom * tanh(((ax - knee) / headroom).toDouble()).toFloat()
        return if (x >= 0f) compressed else -compressed
    }

    private fun applyFade(samples: FloatArray, fadeInSamples: Int, fadeOutSamples: Int) {
        val n = samples.size
        val fIn = fadeInSamples.coerceAtMost(n / 4)
        for (i in 0 until fIn) {
            val w = (0.5 - 0.5 * cos(PI * i / fIn)).toFloat()
            samples[i] *= w
        }
        val fOut = fadeOutSamples.coerceAtMost(n / 4)
        for (i in 0 until fOut) {
            val w = (0.5 - 0.5 * cos(PI * i / fOut)).toFloat()
            samples[n - 1 - i] *= w
        }
    }
}
