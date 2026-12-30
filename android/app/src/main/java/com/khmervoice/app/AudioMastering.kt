package com.khmervoice.app

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Character-specific tonal mastering profiles so every role in a Khmer story
 * (Narrator, Lead Male/Prince, Lead Female/Princess, Elder, Villain, Young)
 * has a clearly distinct, warm, audiobook-style timbre instead of generic EQ.
 */
enum class VoiceMasteringProfile(
    val lowFreqHz: Double,
    val lowShelfDb: Double,
    val mudCutDb: Double,
    val presenceFreqHz: Double,
    val presenceDb: Double,
    val airDeHarshFreqHz: Double,
    val airDeHarshDb: Double,
    val defaultRoomMix: Float,
) {
    /** Warm, mature radio-storyteller chest with smooth anti-buzz top end. */
    NARRATOR(
        lowFreqHz = 150.0,
        lowShelfDb = 2.4,
        mudCutDb = -1.3,
        presenceFreqHz = 2900.0,
        presenceDb = 2.0,
        airDeHarshFreqHz = 6800.0,
        airDeHarshDb = -2.4,
        defaultRoomMix = 0.06f,
    ),
    /** Clear, distinct, youthful-mature lead male (Prince / Hero / Boyfriend). */
    MALE_LEAD(
        lowFreqHz = 175.0,
        lowShelfDb = 1.4,
        mudCutDb = -0.8,
        presenceFreqHz = 3200.0,
        presenceDb = 2.2,
        airDeHarshFreqHz = 7200.0,
        airDeHarshDb = -1.8,
        defaultRoomMix = 0.03f,
    ),
    /** Silky, warm, gentle lead female (Princess / Heroine / Girlfriend). */
    FEMALE_LEAD(
        lowFreqHz = 230.0,
        lowShelfDb = 1.2,
        mudCutDb = -0.6,
        presenceFreqHz = 3100.0,
        presenceDb = 1.6,
        airDeHarshFreqHz = 6500.0,
        airDeHarshDb = -2.4,
        defaultRoomMix = 0.035f,
    ),
    /** Deeper, older, calm authority for Grandpa/King/Grandma/Mother. */
    ELDER(
        lowFreqHz = 140.0,
        lowShelfDb = 2.8,
        mudCutDb = -1.5,
        presenceFreqHz = 2600.0,
        presenceDb = 1.1,
        airDeHarshFreqHz = 5800.0,
        airDeHarshDb = -3.0,
        defaultRoomMix = 0.05f,
    ),
    /** Focused, darker edge for Villain / Giant / Rival. */
    VILLAIN(
        lowFreqHz = 145.0,
        lowShelfDb = 2.2,
        mudCutDb = -0.4,
        presenceFreqHz = 2400.0,
        presenceDb = 2.4,
        airDeHarshFreqHz = 6400.0,
        airDeHarshDb = -1.8,
        defaultRoomMix = 0.04f,
    ),
    /** Bright, light clarity for children/young roles. */
    YOUNG(
        lowFreqHz = 260.0,
        lowShelfDb = -0.5,
        mudCutDb = 0.0,
        presenceFreqHz = 3600.0,
        presenceDb = 2.0,
        airDeHarshFreqHz = 7800.0,
        airDeHarshDb = -1.4,
        defaultRoomMix = 0.02f,
    ),
}

/**
 * Zero-dependency, lightweight broadcast / audiobook mastering pipeline for on-device Khmer TTS.
 *
 * Processing chain (runs in ~2–5 ms on phone CPU at 22,050 Hz):
 *  1. Trim excessive leading/trailing silence (keeps a 25 ms cushion).
 *  2. 75 Hz high-pass filter (removes DC offset and sub-bass rumble).
 *  3. Per-character [VoiceMasteringProfile] EQ: low-shelf warmth + 320 Hz mud cut +
 *     Khmer consonant presence + high-shelf VITS buzz smoothing.
 *  4. Gentle audiobook dynamic compressor (2.2:1 soft leveling) so quiet endings stay clear.
 *  5. Subtle damped early-reflection booth warmth (0–8% mix) so voices feel natural, not sterile.
 *  6. RMS loudness normalization (target 0.17) + smooth tanh soft-limiter (ceiling 0.95).
 *  7. Cosine fade-in (12 ms) and fade-out (24 ms) to prevent clicks/pops.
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
     * Polish synthesized mono speech waveform with per-character studio mastering.
     */
    fun master(
        rawSamples: FloatArray,
        sampleRate: Int,
        isMale: Boolean,
        profile: VoiceMasteringProfile = if (isMale) VoiceMasteringProfile.MALE_LEAD else VoiceMasteringProfile.FEMALE_LEAD,
        roomMixOverride: Float? = null,
        targetRms: Float = 0.17f,
    ): FloatArray {
        if (rawSamples.isEmpty()) return rawSamples

        val trimmed = trimSilence(rawSamples, sampleRate)
        if (trimmed.isEmpty()) return rawSamples

        // 1. Sub-bass & DC rumble removal
        Biquad.highPass(sampleRate, 75.0).process(trimmed)

        // 2. Per-character tonal shaping (body warmth + mud cleanup + consonant presence + anti-buzz)
        Biquad.lowShelf(sampleRate, profile.lowFreqHz, profile.lowShelfDb).process(trimmed)
        if (abs(profile.mudCutDb) > 0.05) {
            Biquad.peaking(sampleRate, 320.0, profile.mudCutDb, q = 1.2).process(trimmed)
        }

        val nyquist = sampleRate * 0.5
        if (nyquist > profile.presenceFreqHz + 600.0) {
            Biquad.peaking(sampleRate, profile.presenceFreqHz, profile.presenceDb, q = 1.0).process(trimmed)
        }
        if (nyquist > profile.airDeHarshFreqHz + 700.0) {
            Biquad.highShelf(sampleRate, profile.airDeHarshFreqHz, profile.airDeHarshDb).process(trimmed)
        }

        // 3. Gentle audiobook dynamic compression (levels soft Khmer endings & loud peaks)
        applyGentleCompressor(trimmed, sampleRate)

        // 4. Subtle damped studio-booth early reflections (keeps speech crisp, adds natural air)
        val roomMix = (roomMixOverride ?: profile.defaultRoomMix).coerceIn(0f, 0.10f)
        val withAir = if (roomMix > 0.005f) applyStudioAir(trimmed, sampleRate, roomMix) else trimmed

        // 5. RMS loudness normalization with safe gain cap
        var sumSq = 0.0
        for (s in withAir) {
            sumSq += (s * s).toDouble()
        }
        val rms = sqrt(sumSq / withAir.size).toFloat()
        if (rms > 1e-4f) {
            val gain = (targetRms / rms).coerceIn(0.4f, 4.5f)
            for (i in withAir.indices) {
                withAir[i] = softLimit(withAir[i] * gain)
            }
        }

        // 6. Smooth cosine fade-in/out to eliminate clicks at utterance boundaries
        applyFade(
            withAir,
            fadeInSamples = (sampleRate * 0.012).toInt(),
            fadeOutSamples = (sampleRate * 0.024).toInt(),
        )
        return withAir
    }

    /**
     * Gentle feedforward RMS-style compressor (threshold 0.18, ratio 2.2:1)
     * tailored for calm storytelling and audiobooks.
     */
    private fun applyGentleCompressor(
        samples: FloatArray,
        sampleRate: Int,
        threshold: Float = 0.18f,
        ratio: Float = 2.2f,
    ) {
        val attackCoeff = exp(-1.0 / (0.010 * sampleRate)).toFloat()
        val releaseCoeff = exp(-1.0 / (0.120 * sampleRate)).toFloat()
        val slope = 1f - 1f / ratio
        var env = 0f
        for (i in samples.indices) {
            val x = samples[i]
            val level = abs(x)
            env = if (level > env) {
                attackCoeff * env + (1f - attackCoeff) * level
            } else {
                releaseCoeff * env + (1f - releaseCoeff) * level
            }
            if (env > threshold) {
                val gain = (threshold / env).toDouble().pow(slope.toDouble()).toFloat()
                samples[i] = x * gain
            }
        }
    }

    /**
     * Ultra-subtle damped studio-booth early reflections (19 ms & 31 ms taps).
     * Adds organic storytelling presence without muddy echo.
     */
    private fun applyStudioAir(samples: FloatArray, sampleRate: Int, wetMix: Float): FloatArray {
        val tap1 = (sampleRate * 0.019).toInt().coerceAtLeast(1)
        val tap2 = (sampleRate * 0.031).toInt().coerceAtLeast(1)
        if (samples.size <= tap2) return samples
        val out = FloatArray(samples.size)
        var lpState = 0f
        for (i in samples.indices) {
            val dry = samples[i]
            val d1 = if (i >= tap1) samples[i - tap1] else 0f
            val d2 = if (i >= tap2) samples[i - tap2] else 0f
            val early = 0.65f * d1 + 0.35f * d2
            // One-pole low-pass damping so reflections stay warm and never sibilant
            lpState = 0.60f * lpState + 0.40f * early
            out[i] = dry + wetMix * lpState
        }
        return out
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
