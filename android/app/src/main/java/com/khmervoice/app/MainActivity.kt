package com.khmervoice.app

import android.content.Intent
import android.media.MediaPlayer
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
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

/**
 * កម្មវិធីនិទានរឿង — Pure 100% Offline Multi-Voice Khmer Storytelling App.
 *
 * Every long-running task (model download, story generation, and optional remote cloning)
 * reports smooth, real-time determinate progress counting from 1% to 100%.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var offlineTts: OfflineKhmerTts
    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val prefs by lazy { getSharedPreferences("khmer_voice_prefs", MODE_PRIVATE) }

    private var remoteVoiceIds = mutableListOf("male_deep", "female_light")
    private var selectedStoryPreset: StoryPreset = StoryPreset.STORYTELLING
    private var selectedMaleVoice: OfflineVoice = OfflineKhmerTts.MALE_OPTIONS.first()
    private var selectedFemaleVoice: OfflineVoice = OfflineKhmerTts.FEMALE_OPTIONS.first()
    private var selectedRefUri: Uri? = null
    private var lastAudioFile: File? = null
    private var mediaPlayer: MediaPlayer? = null

    // Smooth 1% -> 100% progress ticker state (UI thread only)
    private var currentPercent: Int = 1
    private var targetCapPercent: Int = 1
    private var tickerRunning: Boolean = false
    private val progressTicker = object : Runnable {
        override fun run() {
            if (!tickerRunning) return
            if (currentPercent < targetCapPercent) {
                currentPercent += 1
                renderGenerationProgress(currentPercent, null)
            }
            mainHandler.postDelayed(this, 180L)
        }
    }

    private val pickAudioLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) {
            selectedRefUri = uri
            val label = resolveDisplayName(uri) ?: "reference_audio.wav"
            binding.selectedAudioText.text = "Selected: $label"
        }
    }

    private val pickCustomOnnxLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) importCustomOnnxFile(uri)
    }

    private val pickCustomMetaLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) importCustomMetaFile(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        offlineTts = OfflineKhmerTts(filesDir)
        offlineTts.useCustomModel = prefs.getBoolean("use_custom_model", false) && offlineTts.isCustomInstalled()
        selectedStoryPreset = StoryPreset.fromId(
            prefs.getString("story_preset_id", StoryPreset.STORYTELLING.id)
        )
        selectedMaleVoice = OfflineKhmerTts.maleOptionById(
            prefs.getString("selected_male_voice_id", OfflineKhmerTts.MALE_OPTIONS.first().id)
        )
        selectedFemaleVoice = OfflineKhmerTts.femaleOptionById(
            prefs.getString("selected_female_voice_id", OfflineKhmerTts.FEMALE_OPTIONS.first().id)
        )

        binding.serverUrlInput.setText(prefs.getString("server_url", ""))
        binding.apiKeyInput.setText(prefs.getString("api_key", ""))
        setupRemoteVoiceAdapter(remoteVoiceIds)
        setupVoicePairPickers()
        setupStoryPresetSpinner()
        binding.khmerTextInput.setText(defaultMaleFemaleSample())
        setupCustomModelControls()
        refreshOfflineModelStatus()

        binding.downloadModelButton.setOnClickListener { downloadOfflineModel() }
        binding.sampleDialogueButton.setOnClickListener {
            binding.khmerTextInput.setText(defaultMaleFemaleSample())
            binding.resultStatus.text = "បានដាក់គំរូប្រុស-ស្រីរួច! ចុច បង្កើតសំឡេងរឿង។"
        }
        binding.autoFormatDialogueButton.setOnClickListener {
            val raw = binding.khmerTextInput.text?.toString().orEmpty()
            val formatted = DialogueScript.formatAutoScript(raw, startVoice = selectedMaleVoice)
            if (formatted.isEmpty()) {
                binding.resultStatus.text = "សូមបញ្ចូលអត្ថបទរឿងជាភាសាខ្មែរជាមុនសិន។"
            } else {
                binding.khmerTextInput.setText(formatted)
                val count = formatted.lines().count { it.isNotBlank() }
                binding.resultStatus.text = "បានរៀបតួអង្គ & អារម្មណ៍អូតូ ($count បន្ទាត់)!"
            }
        }
        binding.generateMaleButton.setOnClickListener { generateStory(voiceMode = VoiceMode.MALE_ONLY) }
        binding.generateFemaleButton.setOnClickListener { generateStory(voiceMode = VoiceMode.FEMALE_ONLY) }
        binding.generateButton.setOnClickListener { generateStory(voiceMode = VoiceMode.DIALOGUE) }
        binding.playPauseButton.setOnClickListener { togglePlayback() }
        binding.shareButton.setOnClickListener { shareAudio() }

        binding.toggleRemoteButton.setOnClickListener {
            val isHidden = binding.remoteContainer.visibility == View.GONE
            binding.remoteContainer.visibility = if (isHidden) View.VISIBLE else View.GONE
            binding.toggleRemoteButton.text = if (isHidden) {
                "Optional: Custom Model (.onnx) / Remote Server ▴"
            } else {
                "Optional: Custom Model (.onnx) / Remote Server ▾"
            }
        }
        binding.connectButton.setOnClickListener { testRemoteConnection() }
        binding.generateRemoteButton.setOnClickListener { generateRemoteSpeech() }
        binding.pickAudioButton.setOnClickListener { pickAudioLauncher.launch("audio/*") }
        binding.cloneButton.setOnClickListener { cloneViaRemote() }
    }

    private fun defaultMaleFemaleSample(): String =
        "ប្រុស [កក់ក្តៅ]: កាលពីព្រេងនាយ នៅភូមិដ៏ស្ងប់ស្ងាត់មួយ មានគូស្នេហ៍មួយគូ...\n" +
        "ស្រី [ស្រទន់]: បងហា៎ តើថ្ងៃនេះបងមានរឿងអ្វីចង់និទានឲ្យអូនស្តាប់?\n\n" +
        "ប្រុស [ធម្មជាតិ]: ថ្ងៃនេះបងចង់និទានរឿងអំពីភាពស្មោះត្រង់ និងក្តីស្រឡាញ់។\n" +
        "ស្រី [ស្រាល]: ពីរោះណាស់បង! អូនត្រៀមស្តាប់ហើយ។"

    private fun setupVoicePairPickers() {
        val maleOpts = OfflineKhmerTts.MALE_OPTIONS
        val femaleOpts = OfflineKhmerTts.FEMALE_OPTIONS

        binding.maleVoiceSpinner.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item, maleOpts.map { it.displayName }
        )
        binding.maleVoiceSpinner.setSelection(
            maleOpts.indexOfFirst { it.id == selectedMaleVoice.id }.coerceAtLeast(0), false
        )
        binding.maleVoiceSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                selectedMaleVoice = maleOpts[position]
                prefs.edit().putString("selected_male_voice_id", selectedMaleVoice.id).apply()
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }

        binding.femaleVoiceSpinner.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item, femaleOpts.map { it.displayName }
        )
        binding.femaleVoiceSpinner.setSelection(
            femaleOpts.indexOfFirst { it.id == selectedFemaleVoice.id }.coerceAtLeast(0), false
        )
        binding.femaleVoiceSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                selectedFemaleVoice = femaleOpts[position]
                prefs.edit().putString("selected_female_voice_id", selectedFemaleVoice.id).apply()
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }

        binding.previewMaleButton.setOnClickListener {
            previewVoice(selectedMaleVoice, OfflineKhmerTts.PREVIEW_MALE_TEXT, "ប្រុស")
        }
        binding.previewFemaleButton.setOnClickListener {
            previewVoice(selectedFemaleVoice, OfflineKhmerTts.PREVIEW_FEMALE_TEXT, "ស្រី")
        }
    }

    private fun previewVoice(voice: OfflineVoice, sampleText: String, label: String) {
        if (!offlineTts.isActiveEngineReady()) {
            binding.resultStatus.text = "សូមចុចទាញយកសំឡេងរឿងនិទាន (Story Pack) តែម្ដងជាមុនសិន!"
            binding.offlineModelStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_error))
            return
        }
        val mastering = binding.masterSwitch.isChecked
        startGenerationProgress("កំពុងស្តាប់សាកល្បងសំឡេង «$label»...", initialPct = 1, capPct = 88)
        setBusy(true, "កំពុងបង្កើតសំឡេងសាកល្បង «$label»...")
        executor.execute {
            try {
                val outFile = File(File(cacheDir, "audio").apply { mkdirs() }, "preview_${voice.id}.wav")
                offlineTts.synthesizeToWav(
                    text = sampleText,
                    outputFile = outFile,
                    voice = voice,
                    pitchSemitones = voice.basePitchOffset,
                    speed = voice.baseSpeedScale,
                    noiseScale = voice.baseNoiseScale,
                    masterAudio = mastering,
                )
                runOnUiThread {
                    finishGenerationProgress("សំឡេងសាកល្បង «$label» រួចរាល់ 100%!")
                    handleAudioReady(outFile, "កំពុងចាក់សំឡេងសាកល្បង៖ ${voice.displayName}")
                }
            } catch (e: Exception) {
                runOnUiThread {
                    stopGenerationProgressOnError()
                    setBusy(false, "មានបញ្ហា៖ ${e.message}")
                }
            }
        }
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
                binding.resultStatus.text = "ប្រភេទរឿង៖ ${chosen.shortLabel} (ចុច គំរូប្រុស-ស្រី ដើម្បីមើលគំរូ)"
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }
    }

    private fun setupCustomModelControls() {
        binding.pickCustomOnnxButton.setOnClickListener {
            pickCustomOnnxLauncher.launch(arrayOf("*/*"))
        }
        binding.pickCustomMetaButton.setOnClickListener {
            pickCustomMetaLauncher.launch(arrayOf("application/json", "*/*"))
        }
        binding.removeCustomModelButton.setOnClickListener {
            offlineTts.clearCustomModel()
            prefs.edit().putBoolean("use_custom_model", false).apply()
            binding.useCustomModelSwitch.isChecked = false
            refreshOfflineModelStatus()
            binding.resultStatus.text = "បានលុបម៉ូដែលផ្ទាល់ខ្លួន — ត្រឡប់មកប្រើ 6 សំឡេងដើមវិញ។"
        }
        binding.useCustomModelSwitch.setOnCheckedChangeListener { _, checked ->
            if (checked && !offlineTts.isCustomInstalled()) {
                binding.useCustomModelSwitch.isChecked = false
                binding.customModelStatusText.text = "សូមជ្រើសទាំង .onnx និង .json ជាមុនសិន!"
                return@setOnCheckedChangeListener
            }
            offlineTts.useCustomModel = checked
            prefs.edit().putBoolean("use_custom_model", checked).apply()
            refreshOfflineModelStatus()
        }
    }

    private fun importCustomOnnxFile(uri: Uri) {
        startGenerationProgress("កំពុងនាំចូល custom_voice.onnx...", initialPct = 1, capPct = 90)
        setBusy(true, "កំពុងនាំចូលឯកសារ .onnx...")
        executor.execute {
            try {
                val input = contentResolver.openInputStream(uri)
                    ?: throw IllegalStateException("Could not open selected .onnx file.")
                val mb = offlineTts.importCustomOnnx(input)
                runOnUiThread {
                    finishGenerationProgress("នាំចូល .onnx រួចរាល់ (100%)!")
                    refreshOfflineModelStatus()
                    setBusy(false, String.format("នាំចូល .onnx រួច (%.1f MB)!", mb))
                }
            } catch (e: Exception) {
                runOnUiThread {
                    stopGenerationProgressOnError()
                    binding.customModelStatusText.text = "កំហុស .onnx៖ ${e.message}"
                    setBusy(false, "នាំចូល .onnx បរាជ័យ៖ ${e.message}")
                }
            }
        }
    }

    private fun importCustomMetaFile(uri: Uri) {
        startGenerationProgress("កំពុងនាំចូល custom_voice_meta.json...", initialPct = 1, capPct = 85)
        setBusy(true, "កំពុងនាំចូលឯកសារ .json...")
        executor.execute {
            try {
                val input = contentResolver.openInputStream(uri)
                    ?: throw IllegalStateException("Could not open selected .json file.")
                val id = offlineTts.importCustomMeta(input)
                runOnUiThread {
                    finishGenerationProgress("នាំចូល .json រួចរាល់ (100%)!")
                    refreshOfflineModelStatus()
                    setBusy(false, "នាំចូល meta JSON ($id) រួច!")
                }
            } catch (e: Exception) {
                runOnUiThread {
                    stopGenerationProgressOnError()
                    binding.customModelStatusText.text = "កំហុស .json៖ ${e.message}"
                    setBusy(false, "នាំចូល .json បរាជ័យ៖ ${e.message}")
                }
            }
        }
    }

    private fun refreshOfflineModelStatus() {
        val voice = OfflineKhmerTts.DEFAULT_VOICE
        val hasOnnx = offlineTts.hasCustomOnnx()
        val hasMeta = offlineTts.hasCustomMeta()
        val customReady = hasOnnx && hasMeta

        binding.customModelStatusText.text = when {
            customReady -> String.format(
                "រួចរាល់៖ %s (%.1f MB) • បើកកុងតាក់ខាងក្រោមដើម្បីប្រើ!",
                offlineTts.customModelLabel(),
                offlineTts.customModelSizeMb(),
            )
            hasOnnx -> "បានជ្រើស .onnx រួច • នៅខ្វះឯកសារ .json!"
            hasMeta -> "បានជ្រើស .json រួច • នៅខ្វះឯកសារ .onnx!"
            else -> "មិនទាន់បញ្ចូលម៉ូដែលផ្ទាល់ខ្លួនទេ (ជ្រើស .onnx + .json ពី Colab Step 7)។"
        }
        binding.useCustomModelSwitch.isEnabled = customReady
        binding.removeCustomModelButton.visibility = if (hasOnnx || hasMeta) View.VISIBLE else View.GONE
        if (binding.useCustomModelSwitch.isChecked != (offlineTts.useCustomModel && customReady)) {
            binding.useCustomModelSwitch.isChecked = offlineTts.useCustomModel && customReady
        }

        if (offlineTts.useCustomModel && customReady) {
            binding.offlineCreditText.text = "Custom Model: ${offlineTts.customModelLabel()} (100% Offline ONNX)."
            binding.offlineModelStatus.text = String.format(
                "កំពុងប្រើ៖ ម៉ូដែលសំឡេងផ្ទាល់ខ្លួន «%s» (%.1f MB) — 100%% Offline!",
                offlineTts.customModelLabel(),
                offlineTts.customModelSizeMb(),
            )
            binding.offlineModelStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_success))
            binding.downloadModelButton.text = "ទាញយកឡើងវិញ (Re-download Story Pack)"
            return
        }

        binding.offlineCreditText.text = voice.creditText
        if (offlineTts.isDownloaded(voice)) {
            val mb = offlineTts.modelSizeMb(voice)
            binding.offlineModelStatus.text = String.format(
                "រួចរាល់ (%.1f MB) — 100%% Offline (មាន ប្រុស + ស្រី ច្បាស់!)",
                mb
            )
            binding.offlineModelStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_success))
            binding.downloadModelButton.text = "ទាញយកឡើងវិញ (Re-download Story Pack)"
        } else {
            binding.offlineModelStatus.text =
                "មិនទាន់ទាញយកទេ (${voice.approxSizeLabel})។ សូមចុចទាញយកតែម្ដង ដើម្បីប្រើសំឡេង ប្រុស + ស្រី Offline!"
            binding.offlineModelStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_text_muted))
            binding.downloadModelButton.text = getString(R.string.download_model_btn)
        }
    }

    // --- Smooth 1% -> 100% progress helpers ---

    private fun startGenerationProgress(stage: String, initialPct: Int = 1, capPct: Int = 92) {
        currentPercent = initialPct.coerceIn(1, 100)
        targetCapPercent = capPct.coerceIn(currentPercent, 100)
        binding.generationProgressContainer.visibility = View.VISIBLE
        renderGenerationProgress(currentPercent, stage)
        tickerRunning = true
        mainHandler.removeCallbacks(progressTicker)
        mainHandler.postDelayed(progressTicker, 180L)
    }

    private fun updateGenerationSpan(startPct: Int, endPct: Int, stage: String) {
        val safeStart = startPct.coerceIn(1, 100)
        val safeEnd = endPct.coerceIn(safeStart, 100)
        // Never move the displayed counter backwards while stepping through sentences.
        if (safeStart > currentPercent) {
            currentPercent = safeStart
        }
        targetCapPercent = (safeEnd - 1).coerceAtLeast(currentPercent).coerceAtMost(99)
        renderGenerationProgress(currentPercent, stage)
    }

    private fun finishGenerationProgress(stage: String) {
        tickerRunning = false
        mainHandler.removeCallbacks(progressTicker)
        currentPercent = 100
        targetCapPercent = 100
        binding.generationProgressContainer.visibility = View.VISIBLE
        renderGenerationProgress(100, stage)
    }

    private fun stopGenerationProgressOnError(hideBar: Boolean = false) {
        tickerRunning = false
        mainHandler.removeCallbacks(progressTicker)
        if (hideBar) {
            binding.generationProgressContainer.visibility = View.GONE
        }
    }

    private fun renderGenerationProgress(pct: Int, stage: String?) {
        val clamped = pct.coerceIn(1, 100)
        binding.loadingBar.progress = clamped
        binding.progressPercentText.text = "$clamped%"
        if (stage != null) {
            binding.progressStageText.text = stage
        }
    }

    private fun renderDownloadProgress(pct: Int, label: String) {
        val clamped = pct.coerceIn(1, 100)
        binding.downloadProgressContainer.visibility = View.VISIBLE
        binding.downloadProgressBar.progress = clamped
        binding.downloadPercentText.text = "$clamped%"
        binding.offlineModelStatus.text = label
    }

    private fun setBusy(busy: Boolean, message: String? = null) {
        binding.generateMaleButton.isEnabled = !busy
        binding.generateFemaleButton.isEnabled = !busy
        binding.generateButton.isEnabled = !busy
        binding.downloadModelButton.isEnabled = !busy
        binding.maleVoiceSpinner.isEnabled = !busy
        binding.femaleVoiceSpinner.isEnabled = !busy
        binding.previewMaleButton.isEnabled = !busy
        binding.previewFemaleButton.isEnabled = !busy
        binding.sampleDialogueButton.isEnabled = !busy
        binding.autoFormatDialogueButton.isEnabled = !busy
        binding.storyPresetSpinner.isEnabled = !busy
        binding.autoToneSwitch.isEnabled = !busy
        binding.masterSwitch.isEnabled = !busy
        binding.pickCustomOnnxButton.isEnabled = !busy
        binding.pickCustomMetaButton.isEnabled = !busy
        binding.useCustomModelSwitch.isEnabled = !busy && offlineTts.isCustomInstalled()
        binding.removeCustomModelButton.isEnabled = !busy
        binding.generateRemoteButton.isEnabled = !busy
        binding.cloneButton.isEnabled = !busy
        binding.connectButton.isEnabled = !busy
        if (message != null) {
            binding.resultStatus.text = message
        }
    }

    private fun downloadOfflineModel() {
        val voice = OfflineKhmerTts.DEFAULT_VOICE
        renderDownloadProgress(1, "កំពុងចាប់ផ្ដើមទាញយក ${voice.packLabel}...")
        setBusy(true, "កំពុងទាញយកកញ្ចប់សំឡេង... 1%")
        executor.execute {
            try {
                offlineTts.downloadModel(voice) { label, pct ->
                    runOnUiThread {
                        val safePct = pct.coerceIn(1, 100)
                        renderDownloadProgress(safePct, label)
                        binding.resultStatus.text = "$label ($safePct%)"
                    }
                }
                runOnUiThread {
                    renderDownloadProgress(100, "ទាញយករួចរាល់ 100%!")
                    refreshOfflineModelStatus()
                    setBusy(false, "ទាញយករួចរាល់ 100%! ចុច ▶ ស្តាប់ ឬ បង្កើតសំឡេងរឿង បានហើយ។")
                }
            } catch (e: Exception) {
                runOnUiThread {
                    binding.offlineModelStatus.text = "ទាញយកបរាជ័យ៖ ${e.message}"
                    binding.offlineModelStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_error))
                    setBusy(false, "ទាញយកបរាជ័យ។ សូមពិនិត្យអ៊ីនធឺណិត ហើយសាកម្ដងទៀត។")
                }
            }
        }
    }

    private enum class VoiceMode(val khmerLabel: String, val fileTag: String) {
        MALE_ONLY("សំឡេងប្រុស", "male"),
        FEMALE_ONLY("សំឡេងស្រី", "female"),
        DIALOGUE("សន្ទនា ប្រុស + ស្រី", "story"),
    }

    private fun generateStory(voiceMode: VoiceMode = VoiceMode.DIALOGUE) {
        val raw = binding.khmerTextInput.text?.toString().orEmpty()
        val autoTone = binding.autoToneSwitch.isChecked
        val startVoice = if (voiceMode == VoiceMode.FEMALE_ONLY) selectedFemaleVoice else selectedMaleVoice
        val parsed = DialogueScript.parse(
            rawScript = raw,
            startVoice = startVoice,
            autoDetectTone = autoTone,
        )
        // Guarantee exact gender routing for each mode:
        // MALE_ONLY -> every line uses selectedMaleVoice
        // FEMALE_ONLY -> every line uses selectedFemaleVoice
        // DIALOGUE -> every Male line uses selectedMaleVoice, every Female line uses selectedFemaleVoice
        val lines = parsed.map { line ->
            val mappedVoice = when (voiceMode) {
                VoiceMode.MALE_ONLY -> selectedMaleVoice
                VoiceMode.FEMALE_ONLY -> selectedFemaleVoice
                VoiceMode.DIALOGUE -> if (line.voice.isMale) selectedMaleVoice else selectedFemaleVoice
            }
            val mappedRole = when (voiceMode) {
                VoiceMode.MALE_ONLY -> "ប្រុស"
                VoiceMode.FEMALE_ONLY -> "ស្រី"
                VoiceMode.DIALOGUE -> line.displayRole
            }
            line.copy(voice = mappedVoice, displayRole = mappedRole)
        }
        if (lines.isEmpty()) {
            binding.resultStatus.text = "សូមបញ្ចូលអត្ថបទ ឬចុច «គំរូប្រុស-ស្រី»។"
            return
        }
        if (!offlineTts.isActiveEngineReady()) {
            binding.resultStatus.text = "សូមចុចទាញយកសំឡេង ប្រុស + ស្រី (~115 MB) ជាមុនសិន!"
            binding.offlineModelStatus.setTextColor(ContextCompat.getColor(this, R.color.kv_error))
            return
        }
        val mastering = binding.masterSwitch.isChecked
        val preset = selectedStoryPreset
        val modeLabel = voiceMode.khmerLabel
        startGenerationProgress("កំពុងចាប់ផ្ដើមបង្កើត «$modeLabel»...", initialPct = 1, capPct = 3)
        setBusy(true, "កំពុងបង្កើត «$modeLabel» (1/${lines.size})...")
        executor.execute {
            try {
                val t0 = SystemClock.elapsedRealtime()
                val dir = File(cacheDir, "audio").apply { mkdirs() }
                val outFile = File(dir, "khmer_${voiceMode.fileTag}_${preset.id}.wav")
                offlineTts.synthesizeDialogueToWav(
                    lines = lines,
                    outputFile = outFile,
                    preset = preset,
                    masterAudio = mastering,
                    onProgress = { cur, total, line ->
                        runOnUiThread {
                            binding.resultStatus.text =
                                "កំពុងបង្កើត $cur/$total ($modeLabel): ${line.displayRole} [${line.tone.khmerLabel}]"
                        }
                    },
                    onPercentSpan = { startPct, endPct, label ->
                        runOnUiThread {
                            if (startPct >= 100) {
                                finishGenerationProgress(label)
                            } else {
                                updateGenerationSpan(startPct, endPct, label)
                            }
                        }
                    },
                )
                val elapsed = (SystemClock.elapsedRealtime() - t0) / 1000.0
                runOnUiThread {
                    finishGenerationProgress("បង្កើត «$modeLabel» រួចរាល់ 100%!")
                    handleAudioReady(
                        outFile,
                        String.format("រួចរាល់ 100%%! «%s» (%d បន្ទាត់) • %.2fs", modeLabel, lines.size, elapsed)
                    )
                }
            } catch (e: Exception) {
                runOnUiThread {
                    stopGenerationProgressOnError()
                    setBusy(false, "មានបញ្ហា៖ ${e.message}")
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
        startGenerationProgress("Testing remote server...", initialPct = 1, capPct = 85)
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
                    finishGenerationProgress("Server connected!")
                    setBusy(false, "Remote server connected (100%).")
                }
            } catch (e: Exception) {
                runOnUiThread {
                    stopGenerationProgressOnError()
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
            put("pitch_semitones", 0.0)
            put("speed", 0.95)
            put("inference_timesteps", 4)
            put("retry_badcase", false)
            put("output_format", "wav")
        }.toString()

        startGenerationProgress("Generating via remote server ($voice)...", initialPct = 1, capPct = 92)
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
                    finishGenerationProgress("Server generation done (100%)!")
                    handleAudioReady(outFile, "Generated via server ($voice) in ${elapsed}s")
                }
            } catch (e: Exception) {
                runOnUiThread {
                    stopGenerationProgressOnError()
                    setBusy(false, "Server error: ${e.message}")
                }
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

        startGenerationProgress("Uploading & cloning via server...", initialPct = 1, capPct = 92)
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
                    writeField("pitch_semitones", "0.0")
                    writeField("speed", "0.95")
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
                runOnUiThread {
                    finishGenerationProgress("Voice cloning done (100%)!")
                    handleAudioReady(outFile, "Cloned via server in ${elapsed}s")
                }
            } catch (e: Exception) {
                runOnUiThread {
                    stopGenerationProgressOnError()
                    setBusy(false, "Clone error: ${e.message}")
                }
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
        startActivity(Intent.createChooser(shareIntent, "ចែករំលែកសំឡេងរឿងនិទាន"))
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
        stopGenerationProgressOnError()
        releasePlayer()
        offlineTts.close()
        executor.shutdownNow()
        super.onDestroy()
    }
}
