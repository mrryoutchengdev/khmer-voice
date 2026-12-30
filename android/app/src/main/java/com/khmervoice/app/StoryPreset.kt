package com.khmervoice.app

/**
 * Genre / format presets for multi-character Khmer storytelling, podcasts, drama,
 * horror/mystery, news/explainer, and kids stories.
 *
 * Each preset automatically tunes pitch offset, speaking speed, VITS smoothness
 * (noise_scale), turn-taking pause timing, and supplies a matching sample script.
 */
enum class StoryPreset(
    val id: String,
    val displayName: String,
    val shortLabel: String,
    val pitchOffset: Float,
    val speedScale: Float,
    val noiseDelta: Float,
    val pauseScale: Float,
    val angryCutInSec: Float,
    val sampleScript: String,
) {
    STORYTELLING(
        id = "storytelling",
        displayName = "រឿងនិទាន (Storytelling — កក់ក្តៅ យឺតល្មម)",
        shortLabel = "រឿងនិទាន",
        pitchOffset = -0.2f,
        speedScale = 0.93f,
        noiseDelta = -0.04f,
        pauseScale = 1.25f,
        angryCutInSec = 0.24f,
        sampleScript =
            "អ្នកនិទាន [ធម្មជាតិ]: កាលពីព្រេងនាយ នៅក្បែរជើងភ្នំដ៏ស្ងប់ស្ងាត់ មានភូមិតូចមួយ។\n" +
            "លោកតា [ធ្ងន់]: ចៅអើយ ចាំទុកថា ភាពស្មោះត្រង់គឺជាទ្រព្យដ៏មានតម្លៃបំផុត។\n" +
            "តួឯកប្រុស [ស្រាល]: បាទលោកតា ចៅនឹងចងចាំពាក្យលោកតាជានិច្ច។\n" +
            "អ្នកនិទាន [ធម្មជាតិ]: តាំងពីថ្ងៃនោះមក យុវជននោះក៏ខិតខំធ្វើអំពើល្អរហូតមក។",
    ),
    PODCAST(
        id = "podcast",
        displayName = "ផតខាស (Podcast — សន្ទនាធម្មជាតិ)",
        shortLabel = "ផតខាស",
        pitchOffset = 0.0f,
        speedScale = 1.02f,
        noiseDelta = 0.05f,
        pauseScale = 0.80f,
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
        speedScale = 1.04f,
        noiseDelta = 0.08f,
        pauseScale = 0.72f,
        angryCutInSec = 0.15f,
        sampleScript = DialogueScript.SAMPLE_SCRIPT,
    ),
    HORROR(
        id = "horror",
        displayName = "រឿងខ្មោច / អាថ៌កំបាំង (Horror — ធ្ងន់ យឺត រន្ធត់)",
        shortLabel = "រឿងខ្មោច",
        pitchOffset = -1.5f,
        speedScale = 0.86f,
        noiseDelta = -0.05f,
        pauseScale = 1.55f,
        angryCutInSec = 0.30f,
        sampleScript =
            "អ្នកនិទាន [ធ្ងន់]: នៅយប់កណ្តាលអធ្រាត្រ ផ្ទះឈើចាស់នោះស្រាប់តែមានសំឡេងគោះទ្វារ។\n" +
            "តួឯកស្រី [ស្រាល]: អ្នកណាគេមកគោះទ្វារម៉ោងដប់ពីរយប់អញ្ចឹង?\n" +
            "តួរងប្រុស [តឹង]: កុំទាន់បើកទ្វារឲ្យសោះ! នៅខាងក្រៅងងឹតឈឹង។\n" +
            "អ្នកនិទាន [ធ្ងន់]: ភ្លាមនោះ ទ្វារក៏បើកឡើងដោយខ្លួនឯងយ៉ាងយឺតៗ។",
    ),
    NEWS(
        id = "news",
        displayName = "ព័ត៌មាន / ចំណេះដឹង (News — ច្បាស់ ម៉ឺងម៉ាត់)",
        shortLabel = "ព័ត៌មាន",
        pitchOffset = -0.3f,
        speedScale = 1.06f,
        noiseDelta = -0.06f,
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
        pitchOffset = 1.0f,
        speedScale = 1.02f,
        noiseDelta = 0.06f,
        pauseScale = 1.05f,
        angryCutInSec = 0.25f,
        sampleScript =
            "អ្នកនិទាន [ស្រាល]: នៅក្នុងព្រៃបៃតង មានកូនទន្សាយឆ្លាតមួយក្បាល និងអណ្តើកមួយក្បាល។\n" +
            "ក្មេងប្រុស [ស្រាល]: អណ្តើកអើយ! តោះប្រកួតរត់គ្នាទៅដល់ដើមស្វាយនោះ! \n" +
            "ក្មេងស្រី [ធម្មជាតិ]: បានតើ! ទោះខ្ញុំដើរយឺត តែខ្ញុំមិនបោះបង់ទេ។\n" +
            "អ្នកនិទាន [ធម្មជាតិ]: ចុងក្រោយ អណ្តើកក៏ឈ្នះដោយសារភាពអត់ធ្មត់។",
    );

    companion object {
        fun fromId(id: String?): StoryPreset =
            entries.firstOrNull { it.id == id } ?: STORYTELLING
    }
}
