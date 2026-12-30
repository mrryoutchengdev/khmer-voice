package com.khmervoice.app

/**
 * Genre / format presets focused first on authentic Khmer storytelling (`រឿងនិទានខ្មែរ`),
 * romance/couple narration (`រឿងស្នេហា / សង្សារ`), podcasts, drama, mystery/horror, news, and kids.
 *
 * Each preset automatically tunes pitch offset, speaking speed, VITS smoothness
 * (`noise_scale` & `noise_scale_w`), subtle studio room air, turn-taking pause timing,
 * and supplies a matching sample script.
 */
enum class StoryPreset(
    val id: String,
    val displayName: String,
    val shortLabel: String,
    val pitchOffset: Float,
    val speedScale: Float,
    val noiseDelta: Float,
    val noiseScaleW: Float,
    val roomMix: Float,
    val pauseScale: Float,
    val angryCutInSec: Float,
    val sampleScript: String,
) {
    STORYTELLING(
        id = "storytelling",
        displayName = "រឿងនិទានខ្មែរ (បែបបុរាណ កក់ក្តៅ តួអង្គច្បាស់)",
        shortLabel = "រឿងនិទានខ្មែរ",
        pitchOffset = -0.3f,
        speedScale = 0.94f,
        noiseDelta = -0.05f,
        noiseScaleW = 0.54f,
        roomMix = 0.06f,
        pauseScale = 1.28f,
        angryCutInSec = 0.24f,
        sampleScript =
            "អ្នកនិទាន [កក់ក្តៅ]: កាលពីព្រេងនាយ នៅក្នុងព្រៃហិមពាន្តដ៏ស្ងប់ស្ងាត់ មានប្រាសាទបុរាណមួយ...\n" +
            "លោកតា [ធ្ងន់]: ព្រះអង្គម្ចាស់អើយ សូមទ្រង់ថែរក្សាពាក្យសន្យានេះទុកក្នុងព្រះទ័យជានិច្ច។\n\n" +
            "ព្រះអង្គម្ចាស់ [ធម្មជាតិ]: ទូលបង្គំចងចាំហើយលោកតា ទោះផ្លូវឆ្ងាយយ៉ាងណា ក៏ទូលបង្គំមិនបោះបង់ដែរ។\n" +
            "ព្រះនាង [ស្រទន់]: សូមព្រះអង្គប្រយ័ត្នព្រះកាយផង... អូននឹងរង់ចាំព្រះអង្គត្រឡប់មកវិញ។\n" +
            "អ្នកនិទាន [កក់ក្តៅ]: រាត្រីនោះ ព្រះចន្ទរះភ្លឺថ្លា ដូចជាជូនពរដល់ដំណើររបស់អ្នកទាំងពីរ។",
    ),
    ROMANCE(
        id = "romance",
        displayName = "រឿងស្នេហា / សង្សារ (ស្រទន់ ផ្អែមល្ហែម យឺតល្មម)",
        shortLabel = "រឿងស្នេហា / សង្សារ",
        pitchOffset = -0.1f,
        speedScale = 0.93f,
        noiseDelta = -0.06f,
        noiseScaleW = 0.53f,
        roomMix = 0.07f,
        pauseScale = 1.22f,
        angryCutInSec = 0.26f,
        sampleScript =
            "អ្នកនិទាន [កក់ក្តៅ]: នៅល្ងាចថ្ងៃភ្លៀងរលឹម ក្បែរមាត់ទន្លេដ៏ស្ងាត់ មានគូស្នេហ៍មួយគូកំពុងអង្គុយជជែកគ្នា...\n" +
            "សង្សារប្រុស [ស្រទន់]: អូនហា៎ ទោះថ្ងៃក្រោយមានរឿងអ្វីកើតឡើង កុំភ្លេចថាបងនៅក្បែរអូនជានិច្ច។\n" +
            "សង្សារស្រី [ស្រទន់]: អរគុណបង... គ្រាន់តែឮសំឡេងបងប៉ុណ្ណឹង ក៏អូនកក់ក្តៅក្នុងចិត្តណាស់ទៅហើយ។\n\n" +
            "អ្នកនិទាន [កក់ក្តៅ]: ពួកគេញញឹមដាក់គ្នា ក្រោមដំណក់ភ្លៀងតូចៗដែលធ្លាក់មកយ៉ាងស្រទន់។",
    ),
    PODCAST(
        id = "podcast",
        displayName = "ផតខាស (Podcast — សន្ទនាធម្មជាតិ)",
        shortLabel = "ផតខាស",
        pitchOffset = 0.0f,
        speedScale = 1.02f,
        noiseDelta = 0.03f,
        noiseScaleW = 0.58f,
        roomMix = 0.025f,
        pauseScale = 0.82f,
        angryCutInSec = 0.18f,
        sampleScript =
            "តួឯកប្រុស [ធម្មជាតិ]: សួស្តីអ្នកទាំងអស់គ្នា សូមស្វាគមន៍មកកាន់ផតខាសរបស់យើងថ្ងៃនេះ!\n" +
            "តួឯកស្រី [ស្រាល]: ចា៎សួស្តី! ថ្ងៃនេះយើងនឹងនិយាយអំពីរបៀបគ្រប់គ្រងពេលវេលាឲ្យមានប្រសិទ្ធភាព។\n" +
            "តួឯកប្រុស [ធម្មជាតិ]: ត្រូវហើយ! មនុស្សជាច្រើនមានគោលដៅល្អ តែពិបាកចាប់ផ្តើម។\n" +
            "តួឯកស្រី [ធម្មជាតិ]: ចំណុចងាយបំផុតគឺ ចាប់ផ្តើមពីរឿងតូចៗតែប្រាំនាទីក្នុងមួយថ្ងៃ។",
    ),
    DRAMA(
        id = "drama",
        displayName = "រឿងឈ្លោះ / ភាគ (Drama — ឆ្លើយឆ្លងរហ័ស)",
        shortLabel = "រឿងភាគ",
        pitchOffset = 0.0f,
        speedScale = 1.03f,
        noiseDelta = 0.05f,
        noiseScaleW = 0.60f,
        roomMix = 0.03f,
        pauseScale = 0.74f,
        angryCutInSec = 0.16f,
        sampleScript = DialogueScript.SAMPLE_SCRIPT,
    ),
    HORROR(
        id = "horror",
        displayName = "រឿងខ្មោច / អាថ៌កំបាំង (Horror — ធ្ងន់ យឺត រន្ធត់)",
        shortLabel = "រឿងខ្មោច",
        pitchOffset = -1.2f,
        speedScale = 0.87f,
        noiseDelta = -0.05f,
        noiseScaleW = 0.52f,
        roomMix = 0.08f,
        pauseScale = 1.50f,
        angryCutInSec = 0.30f,
        sampleScript =
            "អ្នកនិទាន [ធ្ងន់]: នៅយប់កណ្តាលអធ្រាត្រ ផ្ទះឈើចាស់នោះស្រាប់តែមានសំឡេងគោះទ្វារ...\n" +
            "តួឯកស្រី [ស្រទន់]: អ្នកណាគេមកគោះទ្វារម៉ោងដប់ពីរយប់អញ្ចឹង?\n" +
            "តួរងប្រុស [តឹង]: កុំទាន់បើកទ្វារឲ្យសោះ! នៅខាងក្រៅងងឹតឈឹង។\n\n" +
            "អ្នកនិទាន [ធ្ងន់]: ភ្លាមនោះ ទ្វារក៏បើកឡើងដោយខ្លួនឯងយ៉ាងយឺតៗ...",
    ),
    NEWS(
        id = "news",
        displayName = "ព័ត៌មាន / ចំណេះដឹង (News — ច្បាស់ ម៉ឺងម៉ាត់)",
        shortLabel = "ព័ត៌មាន",
        pitchOffset = -0.2f,
        speedScale = 1.05f,
        noiseDelta = -0.05f,
        noiseScaleW = 0.54f,
        roomMix = 0.015f,
        pauseScale = 0.90f,
        angryCutInSec = 0.22f,
        sampleScript =
            "តួឯកប្រុស [ធ្ងន់]: សូមជម្រាបសួរទស្សនិកជន! នេះគឺជាព័ត៌មានបច្ចេកវិទ្យាថ្មីៗប្រចាំថ្ងៃ។\n" +
            "តួឯកស្រី [ធម្មជាតិ]: អ្នកអភិវឌ្ឍន៍ខ្មែរបានបង្កើតកម្មវិធីអានអត្ថបទខ្មែរដោយមិនបាច់ប្រើអ៊ីនធឺណិត។\n" +
            "តួឯកប្រុស [ធម្មជាតិ]: កម្មវិធីនេះអាចបង្កើតសំឡេងបានច្រើនតួអង្គ យ៉ាងងាយស្រួលនៅលើទូរសព្ទ។",
    ),
    KIDS(
        id = "kids",
        displayName = "រឿងកុមារ / អប់រំ (Kids — ស្រាល ភ្លឺ រីករាយ)",
        shortLabel = "រឿងកុមារ",
        pitchOffset = 0.8f,
        speedScale = 1.01f,
        noiseDelta = 0.04f,
        noiseScaleW = 0.58f,
        roomMix = 0.04f,
        pauseScale = 1.08f,
        angryCutInSec = 0.25f,
        sampleScript =
            "អ្នកនិទាន [ស្រាល]: នៅក្នុងព្រៃបៃតង មានកូនទន្សាយឆ្លាតមួយក្បាល និងអណ្តើកមួយក្បាល។\n" +
            "ក្មេងប្រុស [ស្រាល]: អណ្តើកអើយ! តោះប្រកួតរត់គ្នាទៅដល់ដើមស្វាយនោះ!\n" +
            "ក្មេងស្រី [ធម្មជាតិ]: បានតើ! ទោះខ្ញុំដើរយឺត តែខ្ញុំមិនបោះបង់ទេ។\n" +
            "អ្នកនិទាន [កក់ក្តៅ]: ចុងក្រោយ អណ្តើកក៏ឈ្នះដោយសារភាពអត់ធ្មត់។",
    );

    companion object {
        fun fromId(id: String?): StoryPreset =
            entries.firstOrNull { it.id == id } ?: STORYTELLING
    }
}
