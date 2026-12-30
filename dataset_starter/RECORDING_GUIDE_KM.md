# 🎙️ សៀវភៅណែនាំរៀបចំសំឡេងផ្ទាល់ខ្លួន (Starter Kit)
### ពីសំឡេងថតផ្ទាល់ខ្លួន → ម៉ូដែល Offline ក្នុង **«កម្មវិធីនិទានរឿង» (`v0.13.0+`)**

ឈុតនេះរៀបចំស្រាប់ៗ **៣ ជំហាន** មិនបាច់ចេះកូដទេ៖

---

## ជំហានទី 1៖ ថតសំឡេងគំរូ (30 ឃ្លាដំបូងសម្រាប់សាកល្បង)
1. បើកឯកសារ [`transcripts_template.csv`](transcripts_template.csv)
2. ថតសំឡេងក្នុងបន្ទប់ស្ងាត់ (បិទកង្ហារ, ម៉ាស៊ីនត្រជាក់, គ្មានភ្លេង)
   - អាន **1 បន្ទាត់ = 1 ឯកសារសំឡេង** (`my_voice_0001.wav` ឬ `.m4a` / `.mp3` ក៏បាន — ដាក់ឈ្មោះឲ្យត្រូវជួរ `file`)
   - ទុកទូរសព្ទឆ្ងាយពីមាត់ប្រហែល **10–15 cm**
   - និយាយធម្មជាតិ ច្បាស់លាស់ បែបនិទានរឿង
> 💡 **សំខាន់:** 30 ឃ្លា (~3 នាទី) គឺល្អសម្រាប់ **សាកល្បងដំណើរការ Train & Export** ឲ្យស្គាល់ដំណើរការទាំងមូល។ ចង់បានសំឡេង **ពីរោះ & ច្បាស់ដូចពិត** សូមបន្ថែមរហូតដល់ **300–1,000+ ឃ្លា (30–60+ នាទី)**!

---

## ជំហានទី 2៖ បើក Google Colab & Train → ONNX
1. ចុចបើក Notebook៖
   **[Train Custom Khmer Voice (Colab T4 GPU)](https://colab.research.google.com/github/mrryoutchengdev/khmer-voice/blob/main/notebooks/train_custom_khmer_vits.ipynb)**
2. ចុច `Runtime → Change runtime type → T4 GPU`
3. រត់ **Step 1** និង **Step 2** — វានឹង **បង្កើត Folder `MyDrive/my_khmer_voice/` និងចម្លង `transcripts.csv` ចូល Google Drive អ្នកដោយស្វ័យប្រវត្តិ!**
4. Upload ឯកសារសំឡេងរបស់អ្នកចូល `MyDrive/my_khmer_voice/raw_audio/`
5. រត់ **Step 3 → Step 7** — វានឹងបង្កើតឯកសារ **២** នៅក្នុង `MyDrive/my_khmer_voice/exports/my_voice_v1/`៖
   - `custom_voice.onnx`
   - `custom_voice_meta.json`

*(ប្រសិនបើ Colab ផ្តាច់កណ្តាលទី គ្រាន់តែរត់ Step 5 ម្តងទៀត — វានឹង **Resume** ពី Checkpoint ចាស់ក្នុង Google Drive អូតូ!)*

---

## ជំហានទី 3៖ បញ្ចូលសំឡេងផ្ទាល់ខ្លួនចូល **«កម្មវិធីនិទានរឿង» APK (`v0.13.0+`)**
1. ទាញយក `custom_voice.onnx` និង `custom_voice_meta.json` ពី Google Drive មកដាក់ក្នុងទូរសព្ទ
2. បើកកម្មវិធី **«កម្មវិធីនិទានរឿង»**
3. ចុចពង្រីកផ្នែកខាងក្រោម **`Optional: Custom Model / Remote Server ▾`**
4. ចុច **`ជ្រើស custom_voice.onnx`** និង **`ជ្រើស custom_voice_meta.json`**
5. បើក **`ប្រើម៉ូដែលសំឡេងផ្ទាល់ខ្លួន (My Custom Voice)`** → រួចរាល់! ប្រើសំឡេងផ្ទាល់ខ្លួនបាន **100% Offline**!
