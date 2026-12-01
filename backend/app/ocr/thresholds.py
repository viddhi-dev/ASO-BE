"""Every OCR clean-up and layout threshold, in one place. Tune them here only.

Values were measured in the Phase 2 OCR spike on PP-OCRv5 mobile detection boxes (det limit 960 and 1280) with
PP-OCRv5 mobile and PP-OCRv6 tiny recognition: 46 synthetic screenshots and 42 real store screenshots.

A detection box is the text plus a padding that does not scale with the font, so box height is a poor font-size
signal (two lines of one headline differ up to 0.48x when one has no ascenders). The advance per character,
(box width - BOX_PADDING_PER_HEIGHT x box height) / visible characters, is 0.55 x the font size with a
coefficient of variation of 0.10, so rows are compared by this "char width" (layout.py calls it size).
"""

# clean.py: lines read with less confidence than this are noise (plan section 5.2) and are dropped.
MIN_LINE_CONFIDENCE = 0.6

# --- font-size proxy ---------------------------------------------------------------------------------------
# Width the detector adds around a word, in box heights (fitted on the synthetic set).
BOX_PADDING_PER_HEIGHT = 0.4
# Rows of 1-3 visible characters ("a", "lo", "%"): their width is too noisy, box height x this is used instead.
SHORT_ROW_MAX_CHARS = 3
SHORT_ROW_SIZE_PER_HEIGHT = 0.4
# A short row joins a row or block when its box is at least this tall against the others ("a" is 0.58).
SHORT_ROW_MIN_HEIGHT_RATIO = 0.55

# --- same-row merge (the detector splits one caption line into word groups) ---------------------------------
ROW_MIN_VERTICAL_OVERLAP = 0.5  # share of the shorter box
ROW_MIN_SIZE_RATIO = 0.6
ROW_MAX_GAP_HEIGHTS = 1.2  # horizontal gap, in box heights of the taller box
# A short row joins a row only when its vertical centre is this close to the row's, in the taller box height:
# "a" in "Never miss a bill again" is off by 0.06, an icon "8" under the end of a caption line by 0.46.
SHORT_ROW_MAX_CENTRE_OFFSET = 0.25
# Overlapping boxes of one row often both read the shared letters ("alerts" + "s before"). Padding alone
# overlaps neighbours by 0.1-0.5 letters; boxes that both read a letter overlap by 1.2 letters or more.
MAX_OVERLAP_DEDUPE_CHARS = 3
OVERLAP_CHARS_PER_DUPLICATE = 0.75

# --- block merge (consecutive rows of one paragraph) --------------------------------------------------------
# Headline lines agree on char width within 0.74x; a subheadline is at most 0.62x its headline; vertical gaps
# between headline lines are at most 0.11 box heights.
BLOCK_MIN_SIZE_RATIO = 0.7
BLOCK_MAX_GAP_HEIGHTS = 0.6
# A short row this much smaller than the row it sits inside (vertical overlap of at least half its height) is a
# stray detection (a "c" inside an Arabic headline at 0.19x) and is skipped instead of splitting the block.
STRAY_MAX_HEIGHT_RATIO = 0.4

# --- headline ----------------------------------------------------------------------------------------------
# Candidates: char width at least this share of the image's reference side (real headlines >= 0.0285, synthetic
# in-app titles <= 0.0252) and at least this many letters or digits (drops "%", "*****", "4,8"-style badges).
HEADLINE_MIN_SIZE_RATIO = 0.027
# The reference side is the short side, but at most the long side / this: phone screenshots (9:16 to 9:19.5)
# keep their short side, while iPad and tablet ones (3:4) use long side / 1.78. Their captions are drawn for the
# same reading size as a phone's, so against the short side real iPad captions (51.9-54.9 px char width on
# 2048 px) missed the floor (55.3 px).
PHONE_ASPECT_RATIO = 1.78
HEADLINE_MIN_ALNUM = 4
# A block of at least this many rows whose median vertical gap is over this many row heights is a spaced list
# (press logos, a menu), never a headline: lines of one headline sit at most 0.11 box heights apart, the press
# logo rows of a "Featured in" screenshot about 0.5 (Headspace iPad).
SPACED_LIST_MIN_ROWS = 3
SPACED_LIST_MIN_GAP_HEIGHTS = 0.3
# Score = char width x sqrt(min(letters, cap)): long captions beat one-word logos.
HEADLINE_LETTERS_CAP = 30
# Captions sit above or below the device: a block centred in this band of the image height (in-app text,
# product shots) has its score multiplied by the penalty.
MIDDLE_BAND = (0.45, 0.7)
MIDDLE_BAND_PENALTY = 0.6

# --- subheadline: the block just below (or else just above) the headline, smaller but still caption size ---
SUBHEADLINE_MAX_SIZE_RATIO = BLOCK_MIN_SIZE_RATIO  # anything larger would have joined the headline block
SUBHEADLINE_MIN_SIZE_RATIO = 0.25
SUBHEADLINE_MIN_SIZE_SHORT_SIDE_RATIO = 0.012
SUBHEADLINE_MAX_GAP_BELOW_HEIGHTS = 1.5  # in headline box heights; measured headline -> subheadline gap <= 0.88
SUBHEADLINE_MAX_GAP_ABOVE_HEIGHTS = 0.8  # lead-in lines above a headline ("Predict your" / "next period") sit closer
# A block above the headline is a list item, not a lead-in line, when a block of about its size sits above it,
# on the same alignment, at a gap no larger than this times its own gap to the headline: a menu of evenly spaced
# rows ("Chinese" / "Korean" over a Duolingo caption). A real lead-in has the status bar or empty space above it.
LIST_ITEM_MAX_GAP_RATIO = 1.5
ALIGN_CENTRE_TOLERANCE = 0.08  # share of the image width
ALIGN_EDGE_TOLERANCE = 0.04

# --- brand logos (app source only: the worker knows the app's title and package name) -----------------------
BRAND_FUZZY_MIN_CHARS = 5  # brand words this long also match with one letter misread ("ifeod" for "ifood")

# report warnings: a caption read with a mean confidence below this is LOW_CONFIDENCE ("check the text by eye").
LOW_CONFIDENCE_THRESHOLD = 0.8

# --- caption score (plan section 22.4) ------------------------------------------------------------------------
# Headline words: up to SHORT is full points, up to MEDIUM partial, more is low (a thumbnail shows ~6 words).
CAPTION_SHORT_WORDS = 6
CAPTION_MEDIUM_WORDS = 8
# Readable size: the headline's character width as a share of the reference side (the measure the layout split
# uses). The headline floor is HEADLINE_MIN_SIZE_RATIO; at READABLE and above it reads well as a store thumbnail.
CAPTION_READABLE_SIZE_RATIO = 0.035
