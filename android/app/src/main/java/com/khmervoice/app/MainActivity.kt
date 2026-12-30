package com.khmervoice.app

import android.content.Intent
import android.media.MediaPlayer
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.view.View
import android.widget.ArrayAdapter
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.khmervoice.app.databinding.ActivityMainBinding
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.util.UUID
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private val executor = Executors.newSingleThreadExecutor()
    private val prefs by lazy { getSharedPreferences("khmer_voice_prefs", MODE_PRIVATE) }

    private var voiceIds = mutableListOf("male_deep", "female_light")
    private var selectedRefUri: Uri? = null
    private var lastAudioFile: File? = null
    private var mediaPlayer: MediaPlayer? = null

    private val pickAudioLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) {
            selectedRefUri = uri
            val label = resolveDisplayName(uri) ?: "reference_audio.wav"
            binding.selectedAudioText.text = "Selected: $label"
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        binding.serverUrlInput.setText(prefs.getString("server_url", ""))
        binding.apiKeyInput.setText(prefs.getString("api_key", ""))
        setupVoiceAdapter(voiceIds)

        binding.pitchSlider.addOnChangeListener { _, value, _ ->
            binding.pitchLabel.text = String.format("Pitch: %+.1f st", value)
        }
        binding.speedSlider.addOnChangeListener { _, value, _ ->
            binding.speedLabel.text = String.format("Speed: %.2fx", value)
        }

        binding.connectButton.setOnClickListener { testConnection() }
        binding.openBrowserButton.setOnClickListener { openServerInBrowser() }
        binding.generateButton.setOnClickListener { generateSpeech() }
        binding.pickAudioButton.setOnClickListener { pickAudioLauncher.launch("audio/*") }
        binding.cloneButton.setOnClickListener { cloneAndSpeak() }
        binding.playPauseButton.setOnClickListener { togglePlayback() }
        binding.shareButton.setOnClickListener { shareAudio() }
    }

    private fun normalizedBaseUrl(): String {
        val raw = binding.serverUrlInput.text?.toString()?.trim().orEmpty().trimEnd('/')
        prefs.edit()
            .putString("server_url", raw)
            .putString("api_key", binding.apiKeyInput.text?.toString()?.trim().orEmpty())
            .apply()
        return raw
    }

    private fun apiKey(): String = binding.apiKeyInput.text?.toString()?.trim().orEmpty()

    private fun setupVoiceAdapter(items: List<String>) {
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, items)
        binding.voiceSpinner.adapter = adapter
    }

    private fun setBusy(busy: Boolean, message: String? = null) {
        binding.loadingBar.visibility = if (busy) View.VISIBLE else View.GONE
        binding.generateButton.isEnabled = !busy
        binding.cloneButton.isEnabled = !busy
        binding.connectButton.isEnabled = !busy
        if (message != null) {
            binding.resultStatus.text = message
        }
    }

    private fun openServerInBrowser() {
        val base = normalizedBaseUrl()
        if (base.isEmpty()) {
            binding.connectionStatus.text = "Enter a server or Gradio URL first."
            return
        }
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(base))
        startActivity(intent)
    }

    private fun testConnection() {
        val base = normalizedBaseUrl()
        if (base.isEmpty()) {
            binding.connectionStatus.text = "Please enter your server URL first."
            binding.connectionStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_error))
            return
        }
        setBusy(true, "Testing connection...")
        executor.execute {
            try {
                val conn = (URL("$base/health").openConnection() as HttpURLConnection).apply {
                    connectTimeout = 15_000
                    readTimeout = 15_000
                    requestMethod = "GET"
                }
                val code = conn.responseCode
                val body = (if (code in 200..299) conn.inputStream else conn.errorStream)
                    ?.bufferedReader()?.use { it.readText() }.orEmpty()
                conn.disconnect()

                if (code !in 200..299) {
                    throw IllegalStateException("HTTP $code: ${body.take(120)}")
                }
                val json = JSONObject(body)
                val voicesArr = json.optJSONArray("voices")
                val fetched = mutableListOf<String>()
                if (voicesArr != null) {
                    for (i in 0 until voicesArr.length()) {
                        fetched.add(voicesArr.getString(i))
                    }
                }
                val backend = json.optString("backend", "voxcpm2")
                val version = json.optString("version", "?")
                runOnUiThread {
                    if (fetched.isNotEmpty()) {
                        voiceIds = fetched
                        setupVoiceAdapter(voiceIds)
                    }
                    binding.connectionStatus.text = "Connected! v$version ($backend) • ${voiceIds.size} voices"
                    binding.connectionStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_success))
                    setBusy(false, "Ready.")
                }
            } catch (e: Exception) {
                runOnUiThread {
                    binding.connectionStatus.text = "Connection failed: ${e.message}"
                    binding.connectionStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_error))
                    setBusy(false, "Connection failed.")
                }
            }
        }
    }

    private fun generateSpeech() {
        val base = normalizedBaseUrl()
        val text = binding.khmerTextInput.text?.toString()?.trim().orEmpty()
        if (base.isEmpty()) {
            binding.resultStatus.text = "Please enter your server URL first."
            return
        }
        if (text.isEmpty()) {
            binding.resultStatus.text = "Please enter Khmer text."
            return
        }

        val voice = binding.voiceSpinner.selectedItem?.toString() ?: "male_deep"
        val steps = if (binding.fastModeSwitch.isChecked) 4 else 10
        val retry = !binding.fastModeSwitch.isChecked
        val pitch = binding.pitchSlider.value.toDouble()
        val speed = binding.speedSlider.value.toDouble()
        val key = apiKey()

        val payload = JSONObject().apply {
            put("text", text)
            put("voice", voice)
            put("pitch_semitones", pitch)
            put("speed", speed)
            put("inference_timesteps", steps)
            put("retry_badcase", retry)
            put("output_format", "wav")
        }.toString()

        setBusy(true, "Generating Khmer speech...")
        executor.execute {
            try {
                val conn = (URL("$base/speak").openConnection() as HttpURLConnection).apply {
                    connectTimeout = 20_000
                    readTimeout = 300_000
                    requestMethod = "POST"
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json; charset=UTF-8")
                    if (key.isNotEmpty()) setRequestProperty("X-API-Key", key)
                }
                BufferedOutputStream(conn.outputStream).use {
                    it.write(payload.toByteArray(Charsets.UTF_8))
                }
                val code = conn.responseCode
                if (code !in 200..299) {
                    val err = conn.errorStream?.bufferedReader()?.use { it.readText() }.orEmpty()
                    conn.disconnect()
                    throw IllegalStateException("HTTP $code: ${err.take(200)}")
                }
                val elapsed = conn.getHeaderField("X-Elapsed-Seconds") ?: "?"
                val bytes = conn.inputStream.use { it.readBytes() }
                conn.disconnect()

                val outFile = saveToCache(bytes, "khmer_${voice}.wav")
                runOnUiThread {
                    handleAudioReady(outFile, "Generated ($voice) in ${elapsed}s")
                }
            } catch (e: Exception) {
                runOnUiThread {
                    setBusy(false, "Error: ${e.message}")
                }
            }
        }
    }

    private fun cloneAndSpeak() {
        val base = normalizedBaseUrl()
        val text = binding.khmerTextInput.text?.toString()?.trim().orEmpty()
        val refUri = selectedRefUri
        if (base.isEmpty()) {
            binding.resultStatus.text = "Please enter your server URL first."
            return
        }
        if (text.isEmpty()) {
            binding.resultStatus.text = "Please enter Khmer text."
            return
        }
        if (refUri == null) {
            binding.resultStatus.text = "Please pick a reference audio clip first."
            return
        }

        val refText = binding.refTranscriptInput.text?.toString()?.trim().orEmpty()
        val steps = if (binding.fastModeSwitch.isChecked) 4 else 10
        val retry = !binding.fastModeSwitch.isChecked
        val pitch = binding.pitchSlider.value.toString()
        val speed = binding.speedSlider.value.toString()
        val key = apiKey()

        setBusy(true, "Uploading reference & cloning...")
        executor.execute {
            try {
                val refBytes = contentResolver.openInputStream(refUri)?.use { it.readBytes() }
                    ?: throw IllegalStateException("Could not read selected audio file.")
                val refName = resolveDisplayName(refUri) ?: "reference.wav"
                val boundary = "----KhmerVoice${UUID.randomUUID()}"

                val conn = (URL("$base/clone").openConnection() as HttpURLConnection).apply {
                    connectTimeout = 20_000
                    readTimeout = 300_000
                    requestMethod = "POST"
                    doOutput = true
                    setRequestProperty("Content-Type", "multipart/form-data; boundary=$boundary")
                    if (key.isNotEmpty()) setRequestProperty("X-API-Key", key)
                }

                DataOutputStream(BufferedOutputStream(conn.outputStream)).use { out ->
                    fun writeField(name: String, value: String) {
                        out.writeBytes("--$boundary\r\n")
                        out.writeBytes("Content-Disposition: form-data; name=\"$name\"\r\n\r\n")
                        out.write(value.toByteArray(Charsets.UTF_8))
                        out.writeBytes("\r\n")
                    }
                    writeField("text", text)
                    writeField("ref_text", refText)
                    writeField("pitch_semitones", pitch)
                    writeField("speed", speed)
                    writeField("inference_timesteps", steps.toString())
                    writeField("retry_badcase", retry.toString())
                    writeField("output_format", "wav")

                    val safeExt = refName.substringAfterLast('.', "wav")
                        .lowercase()
                        .filter { it.isLetterOrDigit() }
                        .ifEmpty { "wav" }
                    out.writeBytes("--$boundary\r\n")
                    out.writeBytes("Content-Disposition: form-data; name=\"ref_audio\"; filename=\"reference.$safeExt\"\r\n")
                    out.writeBytes("Content-Type: application/octet-stream\r\n\r\n")
                    out.write(refBytes)
                    out.writeBytes("\r\n--$boundary--\r\n")
                    out.flush()
                }

                val code = conn.responseCode
                if (code !in 200..299) {
                    val err = conn.errorStream?.bufferedReader()?.use { it.readText() }.orEmpty()
                    conn.disconnect()
                    throw IllegalStateException("HTTP $code: ${err.take(200)}")
                }
                val elapsed = conn.getHeaderField("X-Elapsed-Seconds") ?: "?"
                val audioBytes = ByteArrayOutputStream().use { buf ->
                    conn.inputStream.use { it.copyTo(buf) }
                    buf.toByteArray()
                }
                conn.disconnect()

                val outFile = saveToCache(audioBytes, "khmer_cloned.wav")
                runOnUiThread {
                    handleAudioReady(outFile, "Cloned speech ready in ${elapsed}s")
                }
            } catch (e: Exception) {
                runOnUiThread {
                    setBusy(false, "Clone error: ${e.message}")
                }
            }
        }
    }

    private fun saveToCache(bytes: ByteArray, fileName: String): File {
        val dir = File(cacheDir, "audio").apply { mkdirs() }
        val file = File(dir, fileName)
        file.writeBytes(bytes)
        return file
    }

    private fun handleAudioReady(file: File, statusMessage: String) {
        lastAudioFile = file
        binding.playPauseButton.isEnabled = true
        binding.shareButton.isEnabled = true
        setBusy(false, statusMessage)
        playFile(file)
    }

    private fun playFile(file: File) {
        releasePlayer()
        mediaPlayer = MediaPlayer().apply {
            setDataSource(file.absolutePath)
            setOnCompletionListener {
                binding.playPauseButton.text = getString(R.string.play_btn)
            }
            prepare()
            start()
        }
        binding.playPauseButton.text = getString(R.string.pause_btn)
    }

    private fun togglePlayback() {
        val player = mediaPlayer
        if (player == null) {
            lastAudioFile?.let { playFile(it) }
            return
        }
        if (player.isPlaying) {
            player.pause()
            binding.playPauseButton.text = getString(R.string.play_btn)
        } else {
            player.start()
            binding.playPauseButton.text = getString(R.string.pause_btn)
        }
    }

    private fun shareAudio() {
        val file = lastAudioFile ?: return
        val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "audio/wav"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(shareIntent, "Share Khmer Voice Audio"))
    }

    private fun resolveDisplayName(uri: Uri): String? {
        return contentResolver.query(uri, null, null, null, null)?.use { cursor ->
            val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (idx >= 0 && cursor.moveToFirst()) cursor.getString(idx) else null
        }
    }

    private fun releasePlayer() {
        mediaPlayer?.release()
        mediaPlayer = null
    }

    override fun onDestroy() {
        releasePlayer()
        executor.shutdownNow()
        super.onDestroy()
    }
}
