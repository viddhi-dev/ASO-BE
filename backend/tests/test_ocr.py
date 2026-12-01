"""OCR pipeline pieces with synthetic boxes: clean-up, row merging, headline / subheadline / UI split, brand
logos, box clamping, the fake engine and the engine factory. The real engine is tested in test_ocr_engine.py.

The layout cases with real-looking boxes are PP-OCRv5 detections from the OCR spike's test sets."""

import pytest
from PIL import Image, ImageDraw

from app.ocr import languages
from app.ocr.clean import clean_lines, clean_text
from app.ocr.engine import OcrLine, UnknownOcrEngineError, get_ocr_engine
from app.ocr.fake import FakeOcrEngine
from app.ocr.layout import brand_name, brand_words, reference_side, split_layout
from app.ocr.preprocess import clamp_boxes, prepare_for_ocr
from app.ocr.thresholds import MIN_LINE_CONFIDENCE
from app.workers.ocr_step import read_screenshot

WIDTH, HEIGHT = 1200, 2000


def line(text: str, x: int, y: int, w: int, h: int, confidence: float = 0.95) -> OcrLine:
    return OcrLine(text, confidence, (x, y, w, h))


# --- clean -----------------------------------------------------------------------------------------------


def test_clean_drops_low_confidence_and_symbol_only_lines() -> None:
    lines = [
        line("Sleep better", 0, 0, 100, 40, 0.99),
        line("noise", 0, 50, 100, 40, MIN_LINE_CONFIDENCE - 0.01),
        line("edge", 0, 50, 100, 40, MIN_LINE_CONFIDENCE),
        line("| • |", 0, 100, 50, 20),
        line("   ", 0, 120, 50, 20),
        line("empty box", 0, 140, 0, 20),
    ]

    assert [item.text for item in clean_lines(lines, "en")] == ["Sleep better", "edge"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Sleep   better \n tonight ", "Sleep better tonight"),
        ("Relax , breathe .", "Relax, breathe."),
        ("( 10 min )", "(10 min)"),
        ("100 %", "100%"),
    ],
)
def test_clean_text_fixes_spacing(raw: str, expected: str) -> None:
    assert clean_text(raw, "en") == expected


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        # Latin twins of Cyrillic letters, "3" for "з" (Cyrillic twins as code points: they look identical)
        ("Следите 3a CHOM", "ru", "Следите за " + "".join(map(chr, (0x421, 0x41D, 0x41E, 0x41C)))),
        ("ещё 4" + chr(0x43E) + " языков", "ru", "ещё 40 языков"),  # a Cyrillic o inside a number
        ("3D Apple iPhone 15 340", "ru", "3D Apple iPhone 15 340"),  # real Latin words and numbers stay
        # Look-alike digits and accents inside a Cyrillic word (Yandex Music #3): 3, 4, 6 and an accented e
        ("Музыка 3BY4ИT даже 6é3 интернета", "ru", "Музыка ЗВУЧИТ даже без интернета"),
        ("4ГБ памяти, 6 мес, 24ч", "ru", "4ГБ памяти, 6 мес, 24ч"),  # a leading digit or a number stays
        # Two dictionary words glued by the recognizer are split again (Yandex Music #4, Yandex Go)
        ("Громкиеновинки и любимые хиты", "ru", "Громкие новинки и любимые хиты"),
        # "фоновый" is not in the dictionary (neither form nor lemma), so that one stays glued.
        ("Самаяточная Фоновыйрежим", "ru", "Самая точная Фоновыйрежим"),
        ("длялегкой,", "ru", "для легкой,"),  # ie read for yo (лёгкой); punctuation stays at the end
        ("имомент Всесервисы", "ru", "и момент " + "".join(map(chr, (0x412, 0x441, 0x435))) + " сервисы"),
        ("Яндекс Музыка", "ru", "Яндекс Музыка"),  # known words and names stay whole
        ("Track 3a CHOM", "en", "Track 3a CHOM"),  # other languages keep Latin letters
        ("App of the Year " + chr(0x603B) + "Winner", "en", "App of the Year Winner"),  # stray Han read off a logo
        ("पैसे " + chr(0x902) + " बचाएँ", "hi", "पैसे बचाएँ"),  # a lone combining mark is not a word
    ],
)
def test_clean_text_fixes_language_misreads(text: str, language: str, expected: str) -> None:
    assert clean_text(text, language) == expected


def test_clean_drops_lines_that_were_only_cjk_noise() -> None:
    assert clean_lines([line(chr(0x603B), 0, 0, 40, 40)], "en") == []


def test_clean_clamps_confidence() -> None:
    assert clean_lines([line("x1", 0, 0, 10, 10, 1.7)], "en")[0].confidence == 1.0


# --- row merging -----------------------------------------------------------------------------------------


def test_word_groups_on_one_row_merge_left_to_right() -> None:
    text = split_layout(
        [
            line("every night", 520, 102, 300, 60, 0.9),
            line("Sleep better", 100, 100, 400, 62, 1.0),
            line("Below", 100, 300, 200, 60),
        ],
        WIDTH,
        HEIGHT,
    )

    assert [item.text for item in text.lines] == ["Sleep better every night", "Below"]
    first = text.lines[0]
    assert first.box == (100, 100, 720, 62)
    # Weighted by text length: 12 characters at 1.0, 11 at 0.9.
    assert first.confidence == round((12 * 1.0 + 11 * 0.9) / 23, 3)


def test_far_apart_or_different_size_boxes_do_not_merge() -> None:
    far = split_layout([line("Left", 0, 100, 100, 50), line("Right", 1000, 100, 100, 50)], WIDTH, HEIGHT)
    sizes = split_layout([line("Big", 0, 100, 100, 80), line("small", 110, 120, 100, 20)], WIDTH, HEIGHT)

    assert len(far.lines) == 2
    assert len(sizes.lines) == 2


def test_overlapping_boxes_that_both_read_a_letter_keep_it_once() -> None:
    # en-12 of the synthetic set: "alerts" and "s before" overlap by more than one letter.
    text = split_layout([line("Smart alerts", 194, 445, 326, 57), line("s before", 485, 443, 300, 69)], 1242, 2688)

    assert text.lines[0].text == "Smart alerts before"


def test_rtl_rows_join_right_to_left() -> None:
    text = split_layout([line("بسهولة", 200, 200, 400, 130), line("تعلم", 640, 205, 300, 125)], 1290, 2796, rtl=True)

    assert text.headline == "تعلم بسهولة"


def test_latin_rows_join_left_to_right_in_an_rtl_job() -> None:
    # talabat (ae, ar): Gulf storefronts often show English captions; the detector split this one into word boxes.
    lines = [line("Your daily", 200, 200, 520, 120), line("essentials,", 760, 205, 560, 115)]
    lines += [line("delivered 24/7", 300, 340, 760, 120)]

    text = split_layout(lines, 1290, 2796, rtl=True)

    assert text.headline == "Your daily essentials, delivered 24/7"


def test_mixed_row_with_arabic_words_joins_right_to_left() -> None:
    # An Arabic box next to a Latin brand name: the row is read right to left as a whole.
    text = split_layout([line("talabat", 200, 200, 420, 130), line("تطبيق", 660, 205, 380, 125)], 1290, 2796, rtl=True)

    assert text.headline == "تطبيق talabat"


# --- headline / subheadline / UI split -------------------------------------------------------------------


def test_headline_subheadline_and_ui_split() -> None:
    text = split_layout(
        [
            line("Sleep better", 200, 120, 800, 90, 0.99),
            line("every night", 220, 225, 760, 88, 0.97),
            line("Relaxing sounds and stories", 180, 345, 840, 40, 0.93),
            line("for deep sleep", 300, 392, 500, 40, 0.91),
            line("9:41", 30, 10, 60, 20, 0.99),
            line("Tonight", 100, 900, 200, 24, 0.88),
            line("Rain on leaves", 100, 1000, 300, 24, 0.7),
        ],
        WIDTH,
        HEIGHT,
    )

    assert text.headline == "Sleep better every night"
    assert text.subheadline == "Relaxing sounds and stories for deep sleep"
    assert text.caption == "Sleep better every night Relaxing sounds and stories for deep sleep"
    assert text.ui_text == ["9:41", "Tonight", "Rain on leaves"]
    assert [item.role for item in text.lines] == [
        "ui",
        "headline",
        "headline",
        "subheadline",
        "subheadline",
        "ui",
        "ui",
    ]
    assert text.confidence == round((0.99 + 0.97 + 0.93 + 0.91) / 4, 3)


def test_word_groups_one_letter_words_and_shared_letters() -> None:
    # en-12 (1242 x 2688): the detector splits each caption line into word groups, a one-letter word gets a short
    # box, and overlapping boxes both read the shared "s".
    lines = [
        line("miss", 650, 146, 308, 132),
        line("Never", 291, 163, 374, 113),
        line("bill", 388, 279, 207, 120),
        line("again", 597, 279, 356, 143),
        line("a", 304, 313, 63, 69),
        line("s before every due date", 485, 443, 569, 69),
        line("Smart alerts", 194, 445, 326, 57),
        line("9:41", 261, 670, 73, 38),
        line("Upcoming", 241, 745, 243, 77),
        line("Electricity", 277, 837, 173, 67),
        line("Due in 3 days", 776, 842, 223, 57),
    ]

    text = split_layout(lines, 1242, 2688)

    assert text.headline == "Never miss a bill again"
    assert text.subheadline == "Smart alerts before every due date"
    assert text.ui_text == ["9:41", "Upcoming", "Electricity", "Due in 3 days"]


def test_lead_in_line_above_the_headline_is_the_subheadline() -> None:
    text = split_layout(
        [
            line("Brand new", 400, 100, 400, 40),
            line("Focus music", 200, 160, 800, 100),
            line("Play", 50, 1500, 100, 24),
        ],
        WIDTH,
        HEIGHT,
    )

    assert text.headline == "Focus music"
    assert text.subheadline == "Brand new"
    assert text.ui_text == ["Play"]


def test_last_item_of_a_list_above_the_headline_is_not_the_subheadline() -> None:
    # Boxes as read from a real store screenshot (1242 x 2688): a course menu right above the caption.
    menu = [("Japanese", 1040, 261, 71), ("Chess", 1215, 184, 86), ("Math", 1405, 155, 75)]
    menu += [("Music", 1590, 177, 75), ("Chinese", 1776, 225, 79), ("Korean", 1965, 202, 73)]
    text = split_layout(
        [line(word, 280, y, w, h) for word, y, w, h in menu]
        + [
            line("learn 40+", 323, 2140, 596, 139),
            line("languages", 301, 2284, 642, 153),
            line("for free", 383, 2412, 474, 147),
        ],
        1242,
        2688,
    )

    assert text.headline == "learn 40+ languages for free"
    assert text.subheadline == ""
    assert "Korean" in text.ui_text


def test_badges_and_short_numbers_are_never_caption_text() -> None:
    text = split_layout([line("Track habits", 100, 100, 800, 100), line("72", 400, 1200, 200, 95)], WIDTH, HEIGHT)

    assert text.headline == "Track habits"
    assert text.subheadline == ""
    assert text.ui_text == ["72"]


def test_in_app_text_only_means_no_caption() -> None:
    # en-21: the screen title "Inbox" is not caption-size.
    lines = [line("9:41", 267, 212, 94, 50), line("Inbox", 241, 299, 196, 84), line("Team standup", 286, 412, 292, 76)]

    text = split_layout(lines, 1290, 2796)

    assert (text.headline, text.subheadline, text.caption) == ("", "", "")
    assert text.ui_text == ["9:41", "Inbox", "Team standup"]
    assert text.confidence is None


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((1242, 2688), 1242),  # iPhone: the short side
        ((1080, 1920), 1920 / 1.78),  # 1078.7: 0.1 % under the short side
        ((1290, 2796), 1290),
        ((2048, 2732), 2732 / 1.78),  # iPad: captions are drawn for the same reading size as on a phone
        ((2732, 2048), 2732 / 1.78),
        ((1920, 1080), 1920 / 1.78),
    ],
)
def test_size_floors_use_a_phone_shaped_reference_side(size: tuple[int, int], expected: float) -> None:
    assert reference_side(*size) == pytest.approx(expected)


def test_ipad_caption_below_the_short_side_floor_is_the_headline() -> None:
    # Calm iPad #4 (2048 x 2732), boxes from the real screenshot: the caption's char width (about 52 px) is under
    # 0.027 x 2048 = 55 px, so it was dropped and in-app artwork text won.
    lines = [
        line("Sleep", 273, 122, 330, 142),
        line("Stories to help you fall", 586, 113, 1189, 161),
        line("asleep", 832, 258, 373, 150),
        line("Sleep", 1140, 624, 111, 56),
        line("Home", 465, 640, 77, 30),
        line("Sleep Stories", 772, 764, 167, 43),
        line("IRELAND", 1459, 1153, 250, 81),
        line("TRATN", 1438, 1188, 270, 141, 0.71),
    ]

    text = split_layout(lines, 2048, 2732)

    assert text.headline == "Sleep Stories to help you fall asleep"
    assert text.subheadline == ""
    assert "TRATN IRELAND" in text.ui_text  # artwork text inside the app


def test_spaced_list_of_logos_is_never_the_headline() -> None:
    # Headspace iPad #10 (2048 x 2732): press logos as large as the caption, set about half a row height apart.
    lines = [
        line("Featured in", 714, 478, 660, 137),
        line("The New Jork Times", 710, 762, 634, 100, 0.92),
        line("Forbes", 854, 930, 340, 130),
        line("BBCWORLD SERVICE", 661, 1138, 736, 79),
        line("ellen", 851, 1291, 331, 145),
        line("VOGUE", 823, 1927, 380, 126),
    ]

    text = split_layout(lines, 2048, 2732, brand="headspace")

    assert text.headline == "Featured in"
    assert "Forbes" in text.ui_text


def test_landscape_subheadline_is_found_past_device_rows_beside_it() -> None:
    # tokopedia #5 (1920 x 1080): caption on the left, device on the right; a device row sits between the
    # headline and the subheadline in y.
    lines = [
        line("Plenty of promos", 100, 300, 700, 90),
        line("Diskon s.d. 90%", 1100, 380, 400, 40),
        line("for new users!", 100, 420, 400, 50),
    ]

    text = split_layout(lines, 1920, 1080)

    assert text.headline == "Plenty of promos"
    assert text.subheadline == "for new users!"
    assert text.ui_text == ["Diskon s.d. 90%"]


def test_no_lines() -> None:
    text = split_layout([], WIDTH, HEIGHT)

    assert text.caption == ""
    assert text.lines == []
    assert text.confidence is None


def test_line_confidence_is_rounded_to_three_decimals() -> None:
    text = split_layout([line("Calm", 0, 0, 400, 100, 0.987654)], WIDTH, HEIGHT)

    assert text.lines[0].confidence == 0.988


def test_arabic_rows_are_compared_by_box_height() -> None:
    # ar-02 at det limit 960: joined Arabic glyphs make the advance per character differ 0.59x within one line.
    lines = [
        line("بذكاء", 536, 141, 230, 118),
        line("تسوق", 725, 154, 289, 106),
        line("ووفر أكثر", 641, 238, 380, 130),
        line("توصيل مجاني لأول طلب", 587, 352, 430, 78),
        line("9:41", 226, 522, 62, 38),
    ]

    text = split_layout(lines, 1080, 1920, rtl=True)

    assert text.headline == "تسوق بذكاء ووفر أكثر"
    assert text.subheadline == "توصيل مجاني لأول طلب"


def test_stray_specks_inside_a_headline_row_do_not_split_it() -> None:
    # ar-01 at det limit 960: a "c" read inside the first headline row.
    lines = [
        line("تعلم الإنجليزية", 264, 195, 759, 175),
        line("c", 645, 317, 43, 33, confidence=0.73),
        line("بسهولة", 423, 320, 442, 188),
        line("دروس قصيرة كل يوم", 414, 480, 462, 94),
    ]

    text = split_layout(lines, 1290, 2796, rtl=True)

    assert text.headline == "تعلم الإنجليزية بسهولة"
    assert text.subheadline == "دروس قصيرة كل يوم"
    assert text.ui_text == ["c"]


def test_icons_stay_off_the_caption() -> None:
    # play-albert-heijn-nl-1: an icon read as "8" hangs below the end of the second headline line.
    lines = [
        line("gemak", 1057, 177, 567, 208),
        line("het", 765, 187, 322, 185),
        line("Ervaar", 241, 189, 542, 171),
        line("Mijn Albert Heijn", 479, 437, 1207, 192, confidence=0.99),
        line("van", 129, 449, 311, 168),
        line("8", 1649, 564, 119, 117, confidence=0.93),
        line("Koppel", 318, 730, 333, 119),
        line("snel je", 625, 730, 344, 119),
        line("Bonuskaart in", 934, 730, 611, 111),
        line("de app van Albert Heijn", 423, 872, 1011, 122),
    ]

    text = split_layout(lines, 1863, 3312, brand=brand_words("Albert Heijn", "com.icemobile.albertheijn"))

    assert text.headline == "Ervaar het gemak van Mijn Albert Heijn"
    assert text.subheadline == "Koppel snel je Bonuskaart in de app van Albert Heijn"
    assert text.ui_text == ["8"]


def test_brand_wordmarks_are_dropped_even_when_misread() -> None:
    lines = [
        line("Delivery de mercado", 120, 200, 1000, 130),
        line("e farmácia", 300, 340, 640, 130),
        line("ifeod", 200, 600, 900, 220),  # the iFood wordmark below the caption, one letter misread
    ]

    with_brand = split_layout(
        lines, 1290, 2796, brand=brand_words("iFood: Delivery de Comida", "br.com.brainweb.ifood")
    )
    without_brand = split_layout(lines, 1290, 2796)

    assert with_brand.headline == "Delivery de mercado e farmácia"
    assert "ifeod" in with_brand.ui_text
    assert without_brand.headline == "ifeod"  # uploads have no brand: the big wordmark wins on size


def test_brand_name_and_words() -> None:
    assert brand_name(f"Revolut {chr(0x2014)} Banking & Beyond") == "Revolut"
    assert brand_name("Duolingo: Learn Languages") == "Duolingo"
    assert brand_name("Albert Heijn supermarkt") == "Albert Heijn supermarkt"
    assert brand_words("Calm - Sleep, Meditate, Relax", "com.calm.android") == "Calm com.calm.android"
    assert brand_words("Calm: Sleep & Meditation") == "Calm"


# --- preprocess ------------------------------------------------------------------------------------------


def test_prepare_converts_to_rgb_only() -> None:
    rgb = Image.new("RGB", (300, 600))
    grey = Image.new("L", (300, 600))

    assert prepare_for_ocr(rgb) is rgb
    assert prepare_for_ocr(grey).mode == "RGB"
    assert prepare_for_ocr(grey).size == grey.size


def test_boxes_are_clamped_to_the_image() -> None:
    clamped = clamp_boxes([line("A", -10, 1990, 2000, 50), line("B", 10, 20, 30, 40)], (1000, 2000))

    assert [item.box for item in clamped] == [(0, 1990, 1000, 10), (10, 20, 30, 40)]


# --- engines ---------------------------------------------------------------------------------------------


def _screenshot(seed: int) -> Image.Image:
    image = Image.new("RGB", (1242, 2208), (20 + seed * 40, 40, 90))
    ImageDraw.Draw(image).rectangle((100, 600, 1100, 2000), fill=(240, 240, 240))
    return image


def test_fake_engine_is_deterministic_and_reads_like_a_screenshot() -> None:
    engine = FakeOcrEngine()
    image = _screenshot(1)

    first, second = engine.read(image), engine.read(image)
    text = read_screenshot(engine, image, "en")

    assert first == second
    assert text.headline
    assert text.subheadline
    assert text.ui_text
    assert all(item.confidence >= MIN_LINE_CONFIDENCE for item in text.lines)  # the noise line was dropped
    assert all(item.box[0] >= 0 and item.box[0] + item.box[2] <= image.width for item in text.lines)


def test_fake_engine_reads_nothing_on_a_flat_image() -> None:
    assert FakeOcrEngine().read(Image.new("RGB", (600, 1200), "white")) == []


def test_engine_factory_caches_per_language_and_rejects_unknown_names() -> None:
    assert get_ocr_engine("fake", "en") is get_ocr_engine("fake", "en")
    assert get_ocr_engine("fake", "de") is not get_ocr_engine("fake", "en")
    with pytest.raises(UnknownOcrEngineError):
        get_ocr_engine("tesseract", "en")


def test_ocr_languages_are_keyword_engine_languages_with_a_script() -> None:
    from app.engine.languages import SUPPORTED_LANGUAGES

    assert set(languages.OCR_LANGUAGES) <= set(SUPPORTED_LANGUAGES)
    assert set(languages.OCR_SCRIPTS) == set(languages.OCR_LANGUAGES)
    assert languages.DEFAULT_OCR_LANGUAGE in languages.OCR_LANGUAGES
    assert languages.is_ocr_supported("ru")
    assert not languages.is_ocr_supported("ja")
    assert languages.is_rtl("ar")
    assert not languages.is_rtl("en")
