package com.khmervoice.app

import android.content.Intent
import android.media.MediaPlayer
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.provider.OpenableColumns
import android.view.View
import android.widget.AdapterView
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
    private lateinit var offlineTts: OfflineKhmerTts
    private val executor = Executors.newSingleThreadExecutor()
    private val prefs by lazy { getSharedPreferences("khmer_voice_prefs", MODE_PRIVATE) }

    private var remoteVoiceIds = mutableListOf("male_deep", "female_light")
    private var selectedOfflineVoice: OfflineVoice = OfflineKhmerTts.DEFAULT_VOICE
    private var selectedStoryPreset: StoryPreset = StoryPreset.STORYTELLING
    private var isDialogueMode: Boolean = false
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

        offlineTts = OfflineKhmerTts(filesDir)
        selectedOfflineVoice = OfflineKhmerTts.voiceById(
            prefs.getString("offline_voice_id", OfflineKhmerTts.DEFAULT_VOICE.id)
        )
        selectedStoryPreset = StoryPreset.fromId(
            prefs.getString("story_preset_id", StoryPreset.STORYTELLING.id)
        )

        binding.serverUrlInput.setText(prefs.getString("server_url", ""))
        binding.apiKeyInput.setText(prefs.getString("api_key", ""))
        setupRemoteVoiceAdapter(remoteVoiceIds)
        setupModeToggle()
        setupVoiceToggle()
        setupToneToggle()
        setupStoryPresetSpinner()
        refreshOfflineModelStatus()

        binding.pitchSlider.addOnChangeListener { _, value, _ ->
            binding.pitchLabel.text = String.format("Pitch / Tone: %+.1f st", value)
        }
        binding.speedSlider.addOnChangeListener { _, value, _ ->
            binding.speedLabel.text = String.format("Speed: %.2fx", value)
        }
        binding.claritySlider.addOnChangeListener { _, value, _ ->
            binding.clarityLabel.text = String.format("ភាពរស់រវើក (Smoothness): %.2f", value)
        }

        binding.downloadModelButton.setOnClickListener { downloadOfflineModel() }
        binding.sampleDialogueButton.setOnClickListener {
            binding.khmerTextInput.setText(selectedStoryPreset.sampleScript)
            binding.resultStatus.text = "Loaded ${selectedStoryPreset.shortLabel} sample! Tap Generate Story."
        }
        binding.autoFormatDialogueButton.setOnClickListener {
            val raw = binding.khmerTextInput.text?.toString().orEmpty()
            val formatted = DialogueScript.formatAutoScript(raw, startVoice = selectedOfflineVoice)
            if (formatted.isEmpty()) {
                binding.resultStatus.text = "Please enter Khmer sentences first."
            } else {
                binding.khmerTextInput.setText(formatted)
                val count = formatted.lines().count { it.isNotBlank() }
                binding.resultStatus.text = "Auto-assigned $count story lines (role + mood)!"
            }
        }
        binding.generateButton.setOnClickListener {
            if (isDialogueMode) generateOfflineDialogue() else generateOfflineSpeech()
        }
        binding.playPauseButton.setOnClickListener { togglePlayback() }
        binding.shareButton.setOnClickListener { shareAudio() }

        binding.toggleRemoteButton.setOnClickListener {
            val isHidden = binding.remoteContainer.visibility == View.GONE
            binding.remoteContainer.visibility = if (isHidden) View.VISIBLE else View.GONE
            binding.toggleRemoteButton.text = if (isHidden) {
                "Optional: Remote Server / Voice Cloning (VoxCPM2) ▴"
            } else {
                "Optional: Remote Server / Voice Cloning (VoxCPM2) ▾"
            }
        }
        binding.connectButton.setOnClickListener { testRemoteConnection() }
        binding.generateRemoteButton.setOnClickListener { generateRemoteSpeech() }
        binding.pickAudioButton.setOnClickListener { pickAudioLauncher.launch("audio/*") }
        binding.cloneButton.setOnClickListener { cloneViaRemote() }
    }

    private fun setupStoryPresetSpinner() {
        val presets = StoryPreset.entries
        val labels = presets.map { it.displayName }
        binding.storyPresetSpinner.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item, labels
        )
        val initialIdx = presets.indexOfFirst { it.id == selectedStoryPreset.id }.coerceAtLeast(0)
        binding.storyPresetSpinner.setSelection(initialIdx, false)
        binding.storyPresetSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                val chosen = presets[position]
                selectedStoryPreset = chosen
                prefs.edit().putString("story_preset_id", chosen.id).apply()
                binding.resultStatus.text = "Preset: ${chosen.shortLabel} (tap គំរូសាច់រឿង for matching example)"
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }
    }

    private fun setupModeToggle() {
        binding.modeToggleGroup.check(R.id.btnModeDialogue)
        applyModeUi(dialogue = true)
        binding.modeToggleGroup.addOnButtonCheckedListener { _, buttonId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            applyModeUi(dialogue = (buttonId == R.id.btnModeDialogue))
        }
    }

    private fun applyModeUi(dialogue: Boolean) {
        isDialogueMode = dialogue
        if (dialogue) {
            binding.singleControlsContainer.visibility = View.GONE
            binding.dialogueControlsContainer.visibility = View.VISIBLE
            binding.inputHeaderLabel.text = "Story Script (អត្ថបទរឿងនិទាន / សន្ទនា)"
            binding.khmerTextInput.minLines = 5
            binding.generateButton.text = getString(R.string.generate_dialogue_btn)
            val currentText = binding.khmerTextInput.text?.toString()?.trim().orEmpty()
            if (currentText.isEmpty() || currentText == getString(R.string.default_khmer_text)) {
                binding.khmerTextInput.setText(selectedStoryPreset.sampleScript)
            }
        } else {
            binding.singleControlsContainer.visibility = View.VISIBLE
            binding.dialogueControlsContainer.visibility = View.GONE
            binding.inputHeaderLabel.text = "Khmer Text (អត្ថបទខ្មែរ)"
            binding.khmerTextInput.minLines = 3
            binding.generateButton.text = getString(R.string.generate_offline_btn)
        }
    }

    private fun setupVoiceToggle() {
        val checkedId = if (selectedOfflineVoice.id == OfflineKhmerTts.FEMALE_VOICE.id) {
            R.id.btnVoiceFemale
        } else {
            R.id.btnVoiceMale
        }
        binding.voiceToggleGroup.check(checkedId)
        binding.voiceToggleGroup.addOnButtonCheckedListener { _, buttonId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            val chosen = if (buttonId == R.id.btnVoiceFemale) {
                OfflineKhmerTts.FEMALE_VOICE
            } else {
                OfflineKhmerTts.MALE_VOICE
            }
            selectedOfflineVoice = chosen
            prefs.edit().putString("offline_voice_id", chosen.id).apply()
            refreshOfflineModelStatus()
        }
    }

    private fun setupToneToggle() {
        binding.toneToggleGroup.check(R.id.btnToneNormal)
        binding.toneToggleGroup.addOnButtonCheckedListener { _, buttonId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            when (buttonId) {
                R.id.btnToneHeavy -> {
                    binding.pitchSlider.value = -1.5f
                    binding.speedSlider.value = 0.95f
                    binding.claritySlider.value = 0.45f
                }
                R.id.btnToneLight -> {
                    binding.pitchSlider.value = 1.5f
                    binding.speedSlider.value = 1.05f
                    binding.claritySlider.value = 0.50f
                }
                else -> {
                    binding.pitchSlider.value = 0.0f
                    binding.speedSlider.value = 0.95f
                    binding.claritySlider.value = 0.45f
                }
            }
        }
    }

    private fun refreshOfflineModelStatus() {
        val voice = selectedOfflineVoice
        binding.offlineCreditText.text = voice.creditText

        if (offlineTts.isDownloaded(voice)) {
            val mb = offlineTts.modelSizeMb(voice)
            binding.offlineModelStatus.text = String.format(
                "%s ready (%.1f MB) — 100%% Offline (6 សំឡេងខុសគ្នា • រឿងនិទាន & សន្ទនា!)",
                voice.packLabel, mb
            )
            binding.offlineModelStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_success))
            binding.downloadModelButton.text = "Re-download ${voice.packLabel}"
        } else {
            binding.offlineModelStatus.text =
                "${voice.packLabel} not downloaded yet (${voice.approxSizeLabel}). Tap below once to unlock all 6 offline story voices!"
            binding.offlineModelStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_text_muted))
            binding.downloadModelButton.text = "Download ${voice.packLabel} (${voice.approxSizeLabel})"
        }
    }

    private fun setBusy(busy: Boolean, message: String? = null) {
        binding.loadingBar.visibility = if (busy) View.VISIBLE else View.GONE
        binding.generateButton.isEnabled = !busy
        binding.downloadModelButton.isEnabled = !busy
        binding.btnModeSingle.isEnabled = !busy
        binding.btnModeDialogue.isEnabled = !busy
        binding.btnVoiceMale.isEnabled = !busy
        binding.btnVoiceFemale.isEnabled = !busy
        binding.btnToneHeavy.isEnabled = !busy
        binding.btnToneNormal.isEnabled = !busy
        binding.btnToneLight.isEnabled = !busy
        binding.sampleDialogueButton.isEnabled = !busy
        binding.autoFormatDialogueButton.isEnabled = !busy
        binding.storyPresetSpinner.isEnabled = !busy
        binding.autoToneSwitch.isEnabled = !busy
        binding.masterSwitch.isEnabled = !busy
        binding.generateRemoteButton.isEnabled = !busy
        binding.cloneButton.isEnabled = !busy
        binding.connectButton.isEnabled = !busy
        if (message != null) {
            binding.resultStatus.text = message
        }
    }

    private fun downloadOfflineModel() {
        val voice = selectedOfflineVoice
        binding.downloadProgressBar.visibility = View.VISIBLE
        binding.downloadProgressBar.progress = 0
        setBusy(true, "Starting one-time download for ${voice.shortLabel} voice...")
        executor.execute {
            try {
                offlineTts.downloadModel(voice) { label, pct ->
                    runOnUiThread {
                        binding.offlineModelStatus.text = label
                        binding.downloadProgressBar.progress = pct
                    }
                }
                runOnUiThread {
                    binding.downloadProgressBar.visibility = View.GONE
                    refreshOfflineModelStatus()
                    setBusy(false, "${voice.shortLabel} offline voice ready! Tap Generate Speech Offline.")
                }
            } catch (e: Exception) {
                runOnUiThread {
                    binding.downloadProgressBar.visibility = View.GONE
                    binding.offlineModelStatus.text = "Download failed (${voice.shortLabel}): ${e.message}"
                    binding.offlineModelStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_error))
                    setBusy(false, "Download failed. Check internet & retry.")
                }
            }
        }
    }

    private fun generateOfflineSpeech() {
        val text = binding.khmerTextInput.text?.toString()?.trim().orEmpty()
        if (text.isEmpty()) {
            binding.resultStatus.text = "Please enter Khmer text."
            return
        }
        val voice = selectedOfflineVoice
        if (!offlineTts.isDownloaded(voice)) {
            binding.resultStatus.text = "Tap 'Download ${voice.shortLabel} Voice' once first!"
            binding.offlineModelStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_error))
            return
        }
        val pitch = binding.pitchSlider.value
        val speed = binding.speedSlider.value
        val clarity = binding.claritySlider.value
        val mastering = binding.masterSwitch.isChecked
        setBusy(true, "Generating ${voice.shortLabel} Khmer speech offline...")
        executor.execute {
            try {
                val t0 = SystemClock.elapsedRealtime()
                val dir = File(cacheDir, "audio").apply { mkdirs() }
                val outFile = File(dir, "khmer_offline_${voice.id}.wav")
                offlineTts.synthesizeToWav(
                    text,
                    outFile,
                    voice = voice,
                    pitchSemitones = pitch,
                    speed = speed,
                    noiseScale = clarity,
                    masterAudio = mastering,
                )
                val elapsed = (SystemClock.elapsedRealtime() - t0) / 1000.0
                runOnUiThread {
                    handleAudioReady(
                        outFile,
                        String.format("Generated %s 100%% offline in %.2fs", voice.shortLabel, elapsed)
                    )
                }
            } catch (e: Exception) {
                runOnUiThread {
                    setBusy(false, "Offline TTS error: ${e.message}")
                }
            }
        }
    }

    private fun generateOfflineDialogue() {
        val raw = binding.khmerTextInput.text?.toString().orEmpty()
        val autoTone = binding.autoToneSwitch.isChecked
        val lines = DialogueScript.parse(
            rawScript = raw,
            startVoice = selectedOfflineVoice,
            autoDetectTone = autoTone,
        )
        if (lines.isEmpty()) {
            binding.resultStatus.text = "Please enter dialogue lines or tap 'គំរូឈ្លោះ/សន្ទនា'."
            return
        }
        if (!offlineTts.isDownloaded(OfflineKhmerTts.DEFAULT_VOICE)) {
            binding.resultStatus.text = "Tap 'Download 2-Voice Pack' once first!"
            binding.offlineModelStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_error))
            return
        }
        val mastering = binding.masterSwitch.isChecked
        val preset = selectedStoryPreset
        setBusy(true, "Generating ${preset.shortLabel} (1/${lines.size})...")
        executor.execute {
            try {
                val t0 = SystemClock.elapsedRealtime()
                val dir = File(cacheDir, "audio").apply { mkdirs() }
                val outFile = File(dir, "khmer_${preset.id}.wav")
                offlineTts.synthesizeDialogueToWav(
                    lines = lines,
                    outputFile = outFile,
                    preset = preset,
                    masterAudio = mastering,
                ) { cur, total, line ->
                    runOnUiThread {
                        binding.resultStatus.text =
                            "Generating $cur/$total (${preset.shortLabel}): ${line.displayRole} [${line.tone.khmerLabel}]..."
                    }
                }
                val elapsed = (SystemClock.elapsedRealtime() - t0) / 1000.0
                runOnUiThread {
                    handleAudioReady(
                        outFile,
                        String.format("Generated %s (%d lines) offline in %.2fs", preset.shortLabel, lines.size, elapsed)
                    )
                }
            } catch (e: Exception) {
                runOnUiThread {
                    setBusy(false, "Dialogue TTS error: ${e.message}")
                }
            }
        }
    }

    // --- Optional Remote Server (VoxCPM2 2B Voice Cloning) ---

    private fun normalizedBaseUrl(): String {
        val raw = binding.serverUrlInput.text?.toString()?.trim().orEmpty().trimEnd('/')
        prefs.edit()
            .putString("server_url", raw)
            .putString("api_key", binding.apiKeyInput.text?.toString()?.trim().orEmpty())
            .apply()
        return raw
    }

    private fun apiKey(): String = binding.apiKeyInput.text?.toString()?.trim().orEmpty()

    private fun setupRemoteVoiceAdapter(items: List<String>) {
        binding.voiceSpinner.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item, items
        )
    }

    private fun testRemoteConnection() {
        val base = normalizedBaseUrl()
        if (base.isEmpty()) {
            binding.connectionStatus.text = "Enter a remote server URL first."
            return
        }
        setBusy(true, "Testing remote server...")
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
                if (code !in 200..299) throw IllegalStateException("HTTP $code: ${body.take(120)}")
                val json = JSONObject(body)
                val fetched = mutableListOf<String>()
                json.optJSONArray("voices")?.let { arr ->
                    for (i in 0 until arr.length()) fetched.add(arr.getString(i))
                }
                val backend = json.optString("backend", "voxcpm2")
                val version = json.optString("version", "?")
                runOnUiThread {
                    if (fetched.isNotEmpty()) {
                        remoteVoiceIds = fetched
                        setupRemoteVoiceAdapter(remoteVoiceIds)
                    }
                    binding.connectionStatus.text = "Connected v$version ($backend) • ${remoteVoiceIds.size} voices"
                    binding.connectionStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_success))
                    setBusy(false, "Remote server connected.")
                }
            } catch (e: Exception) {
                runOnUiThread {
                    binding.connectionStatus.text = "Failed: ${e.message}"
                    binding.connectionStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_error))
                    setBusy(false, "Remote server connection failed.")
                }
            }
        }
    }

    private fun generateRemoteSpeech() {
        val base = normalizedBaseUrl()
        val text = binding.khmerTextInput.text?.toString()?.trim().orEmpty()
        if (base.isEmpty() || text.isEmpty()) {
            binding.resultStatus.text = "Enter both server URL and Khmer text."
            return
        }
        val voice = binding.voiceSpinner.selectedItem?.toString() ?: "male_deep"
        val key = apiKey()
        val payload = JSONObject().apply {
            put("text", text)
            put("voice", voice)
            put("pitch_semitones", binding.pitchSlider.value.toDouble())
            put("speed", binding.speedSlider.value.toDouble())
            put("inference_timesteps", 4)
            put("retry_badcase", false)
            put("output_format", "wav")
        }.toString()

        setBusy(true, "Generating via remote server...")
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

                val outFile = File(File(cacheDir, "audio").apply { mkdirs() }, "khmer_${voice}.wav")
                outFile.writeBytes(bytes)
                runOnUiThread {
                    handleAudioReady(outFile, "Generated via server ($voice) in ${elapsed}s")
                }
            } catch (e: Exception) {
                runOnUiThread { setBusy(false, "Server error: ${e.message}") }
            }
        }
    }

    private fun cloneViaRemote() {
        val base = normalizedBaseUrl()
        val text = binding.khmerTextInput.text?.toString()?.trim().orEmpty()
        val refUri = selectedRefUri
        if (base.isEmpty() || text.isEmpty() || refUri == null) {
            binding.resultStatus.text = "Enter server URL, Khmer text, and pick a reference audio clip."
            return
        }
        val refText = binding.refTranscriptInput.text?.toString()?.trim().orEmpty()
        val key = apiKey()

        setBusy(true, "Uploading reference & cloning via server...")
        executor.execute {
            try {
                val refBytes = contentResolver.openInputStream(refUri)?.use { it.readBytes() }
                    ?: throw IllegalStateException("Could not read selected audio file.")
                val refName = resolveDisplayName(refUri) ?: "reference.wav"
                val safeExt = refName.substringAfterLast('.', "wav")
                    .lowercase().filter { it.isLetterOrDigit() }.ifEmpty { "wav" }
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
                    writeField("pitch_semitones", binding.pitchSlider.value.toString())
                    writeField("speed", binding.speedSlider.value.toString())
                    writeField("inference_timesteps", "4")
                    writeField("retry_badcase", "false")
                    writeField("output_format", "wav")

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

                val outFile = File(File(cacheDir, "audio").apply { mkdirs() }, "khmer_cloned.wav")
                outFile.writeBytes(audioBytes)
                runOnUiThread { handleAudioReady(outFile, "Cloned via server in ${elapsed}s") }
            } catch (e: Exception) {
                runOnUiThread { setBusy(false, "Clone error: ${e.message}") }
            }
        }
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
        offlineTts.close()
        executor.shutdownNow()
        super.onDestroy()
    }
}
