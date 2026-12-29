//! The regex lists of `llama_vocab_get_bpe_pre` (`llama-vocab.cpp`), one
//! constant per `LLAMA_VOCAB_PRE_TYPE_*` list.
//!
//! Data, transcribed, and reviewed against that switch; which
//! `tokenizer.ggml.pre` selects which list is [`super::pretokenize`].
//! Upstream builds its patterns in C++ and writes the regex each part
//! stands for beside it; these are those regexes, with the parts upstream
//! shares shared here too. `\p{..}`, `\s` and `\d` mean upstream's
//! tables, not the regex crate's (see [`super::regex_split`]).
//! `tools/oracle/regex_split.py` checks every served list against
//! libllama's own cut.
//!
//! Codepoints that are unassigned or that NFC would rewrite are spelled
//! `\u{..}`, so an editor cannot change a range.

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)` under Unicode simple case folding, where
/// `s` is also U+017F.
macro_rules! contractions_i {
    () => {
        r"'[sS\u{17F}]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]"
    };
}
macro_rules! prefix {
    () => {
        r"[^\r\n\p{L}\p{N}]?"
    };
}
macro_rules! punct {
    () => {
        r" ?[^\s\p{L}\p{N}]+"
    };
}
/// The whitespace at the end of most patterns.
macro_rules! spaces {
    () => {
        r"\s*[\r\n]+|\s+(?!\S)|\s+"
    };
}
macro_rules! upper {
    () => {
        r"\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}"
    };
}
macro_rules! lower {
    () => {
        r"\p{Ll}\p{Lm}\p{Lo}\p{M}"
    };
}
/// Words split on case, `$end` closing each of the two alternatives.
///
/// Keep these two inside an alternation that has other branches, never in a
/// group of their own: the regex crate factors a prefix every branch
/// shares out of the alternation, and with this optional one that changes
/// which branch wins (`\u{93F}S` came out whole).
#[rustfmt::skip]
macro_rules! case_words {
    ($upper:expr, $lower:expr, $end:expr) => {
        concat!(
            prefix!(), "[", $upper, "]*[", $lower, "]+", $end, "|",
            prefix!(), "[", $upper, "]+[", $lower, "]*", $end
        )
    };
}
macro_rules! tekken_words {
    () => {
        case_words!(upper!(), lower!(), "")
    };
}
/// [`tekken_words`] with a contraction attached.
macro_rules! o200k_words {
    () => {
        case_words!(upper!(), lower!(), concat!("(?:", contractions_i!(), ")?"))
    };
}
macro_rules! cjk {
    () => {
        r"一-龥\u{3040}-ゟ゠-ヿ"
    };
}

const NUM1: &str = r"\p{N}";
const NUM3: &str = r"\p{N}{1,3}";
const NUM_RUN: &str = r"\p{N}+";
const CJK_RUN: &str = concat!("[", cjk!(), "]+");
const CRLF: &str = r"[\r\n]";
/// Upstream's "CJK and other scripts".
const SCRIPTS: &str = r"[一-龥ࠀ-一가-\u{D7FF}]+";

/// The llama3 family (`LLAMA3`, `DBRX`, `SMAUG`, `CHATGLM4`). Digits
/// group in threes; contractions fold case; a punctuation run may swallow
/// the newlines after it.
#[rustfmt::skip]
pub(super) const LLAMA3: &[&str] = &[concat!(
    contractions_i!(), "|", prefix!(), r"\p{L}+|\p{N}{1,3}|", punct!(), r"[\r\n]*|", spaces!()
)];

/// `BILGE`: [`LLAMA3`] without the English contractions.
#[rustfmt::skip]
pub(super) const BILGE: &[&str] = &[concat!(
    prefix!(), r"\p{L}+|\p{N}{1,3}|", punct!(), r"[\r\n]*|", spaces!()
)];

#[rustfmt::skip]
const QWEN2_STEP: &str = concat!(
    contractions_i!(), "|", prefix!(), r"\p{L}+|\p{N}|", punct!(), r"[\r\n]*|", spaces!()
);

/// Qwen2 and the arms that share its regex (`QWEN2`, `STABLELM2`,
/// `HUNYUAN`, `SOLAR_OPEN`, `GROK_2`). Identical to [`LLAMA3`] except that
/// digits are emitted ONE at a time.
pub(super) const QWEN2: &[&str] = &[QWEN2_STEP];

/// `QWEN35`: Qwen2's pattern with combining marks admitted into a letter
/// run and excluded from a punctuation run. Not an alias: on the parity
/// corpus the two split `(x` apart (qwen2 arm, `(` then `x`) and together
/// (this arm) on Bonsai 2 27B, found by `frink parity`.
#[rustfmt::skip]
pub(super) const QWEN35: &[&str] = &[concat!(
    contractions_i!(), "|", prefix!(), r"[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|",
    spaces!()
)];

const GPT2_STEP: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";

/// Plain GPT-2 (`GPT2`, `MPT`, `OLMO`, `JAIS`, `TRILLION`,
/// `GRANITE_DOCLING`, and a step of several lists).
///
/// Note there is no trailing `|\s+`. That is not an omission: upstream
/// ends this pattern at `\s+(?!\S)`, and the whitespace it therefore
/// leaves unmatched comes out between the matches instead.
pub(super) const GPT2: &[&str] = &[GPT2_STEP];

/// `GEMMA4` and the other SPM-style lists: carve on newlines only, so BPE
/// can merge across ordinary word boundaries after `" "` → `▁` escaping.
pub(super) const NEWLINES: &[&str] = &[r"[^\n]+|[\n]+"];

/// `DEEPSEEK_LLM`.
pub(super) const DEEPSEEK_LLM: &[&str] = &[
    CRLF,
    r"\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-\u{1F7D}ᾀ-ᾴᾶ-ᾼ\u{1FBE}ῂ-ῄῆ-ῌῐ-\u{1FD3}ῖ-\u{1FDB}ῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤ\u{2126}ℨ\u{212A}-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
    r"\s?[!-/:-~！-／：-～‘-‟　-。]+",
    r"\s+$",
    SCRIPTS,
    NUM1,
];

#[rustfmt::skip]
const DEEPSEEK3_STEP: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|"##,
    r"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|", spaces!()
);

/// `DEEPSEEK3_LLM`, `HUNYUAN_DENSE`, `JOYAI_LLM` and `HY_V4`.
pub(super) const DEEPSEEK3_LLM: &[&str] = &[NUM3, CJK_RUN, DEEPSEEK3_STEP];

/// `DEEPSEEK_CODER`.
pub(super) const DEEPSEEK_CODER: &[&str] = &[CRLF, r"\s?\p{L}+", r"\s?\p{P}+", SCRIPTS, NUM1];

/// `STARCODER`, `REFACT`, `COMMAND_R`, `SMOLLM`, `CODESHELL`, `EXAONE`,
/// `MINERVA` and `MELLUM2`: digits one at a time, then the GPT-2 pattern.
pub(super) const STARCODER: &[&str] = &[NUM1, GPT2_STEP];

/// `PORO`, `BLOOM` and `GPT3_FINNISH`. The parentheses and `|` are
/// literal: they are inside the class.
pub(super) const PORO: &[&str] = &[r" ?[^(\s|.,!?…。，、।۔،)]+"];

/// `VIKING`.
pub(super) const VIKING: &[&str] = &[PORO[0], NUM1];

#[rustfmt::skip]
const O200K_STEP: &str = concat!(
    o200k_words!(), r"|\p{N}{1,3}|", punct!(), r"[\r\n/]*|", spaces!()
);

/// `GPT4O`, `MINIMAX_M2` and `GRANITE_EMB_MULTI`.
pub(super) const GPT4O: &[&str] = &[O200K_STEP];

/// `TINY_AYA`. `\b` after a digit is "no word character follows", spelled
/// out because the regex crate's `\b` has its own idea of a word.
pub(super) const TINY_AYA: &[&str] = &[r"\d{1,3}(?=(?:\d{3})*(?![\p{L}\p{M}\p{N}_]))", O200K_STEP];

/// `SUPERBPE`. The second pattern only ever matches empty: it cuts a
/// digit run into threes from the right.
pub(super) const SUPERBPE: &[&str] = &[NUM_RUN, r"(?=(?:\d{3})+(?!\d))"];

/// `FLINT`.
#[rustfmt::skip]
pub(super) const FLINT: &[&str] = &[
    NUM3,
    CJK_RUN,
    concat!(o200k_words!(), r"| ?[\p{P}\p{S}]+[\r\n]*|", spaces!()),
];

/// `JAIS2`: llama3's pattern with a cascade of whitespace-run lengths.
#[rustfmt::skip]
pub(super) const JAIS2: &[&str] = &[concat!(
    contractions_i!(), "|", prefix!(), r"\p{L}+|\p{N}{1,3}|", punct!(), r"[\r\n]*|\s*[\r\n]+|",
    r"\s{512}(?!\S)|\s{256}(?!\S)|\s{128}(?!\S)|\s{64}(?!\S)|\s{32}(?!\S)|\s{16}(?!\S)|",
    r"\s{8}(?!\S)|\s{4}(?!\S)|\s{1,2}(?!\S)|\s{1}"
)];

/// `SPARK2_5`.
pub(super) const SPARK2_5: &[&str] = &[
    NUM3,
    CJK_RUN,
    concat!(
        r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|"##,
        r"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+|[\r\n]|\s+(?!\S)|\s+"
    ),
    NUM1,
];

/// `YOUTU`: Hangul, punctuation, bopomofo and CJK runs, then words.
#[rustfmt::skip]
pub(super) const YOUTU: &[&str] = &[
    concat!(
        r"[ᄀ-ᇿ\u{302E}-\u{302F}ㄱ-ㆎ㈀-㈞㉠-㉾ꥠ-ꥼ가-힣ힰ-ퟆퟋ-ퟻ\u{FFA0}-ﾾￂ-ￇￊ-ￏￒ-ￗￚ-ￜ]+|",
        r"[！…“”‘’—：；，、-〿︰-﹏]+|[ㄅ-ㄯ]+|[", cjk!(), "]+"
    ),
    concat!(o200k_words!(), r"|\p{N}|", punct!(), r"[\r\n/]*|", spaces!()),
];

/// `FALCON`.
pub(super) const FALCON: &[&str] = &[r"[\p{P}\$\+<=>\^~\|`]+", GPT2_STEP, "[0-9][0-9][0-9]"];

/// `TEKKEN`, which `pixtral` also selects.
#[rustfmt::skip]
pub(super) const TEKKEN: &[&str] = &[concat!(
    tekken_words!(), r"|\p{N}|", punct!(), r"[\r\n/]*|", spaces!()
)];

/// `TEKKEN_NUM3`: [`TEKKEN`] with a run of digits cut in threes from the
/// right. The Mistral 5 vocabulary's.
#[rustfmt::skip]
pub(super) const TEKKEN_NUM3: &[&str] = &[concat!(
    tekken_words!(), r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|",
    punct!(), r"[\r\n/]*|", spaces!()
)];

/// `CHAMELEON`.
pub(super) const CHAMELEON: &[&str] = &[
    "<sentinel:[0-9]+>",
    "IMGIMG[A-I]{1,4}Z",
    r"[\t\n]|    |  ",
    NUM1,
    r"[\p{P}!-/:-@\[-`{-~]",
    GPT2_STEP,
];

/// `KIMI_K2`: Han runs, then words split on case that hold no Han.
#[rustfmt::skip]
pub(super) const KIMI_K2: &[&str] = &[concat!(
    r"[\p{Han}]+|",
    case_words!(
        concat!(upper!(), r"&&[^\p{Han}]"),
        concat!(lower!(), r"&&[^\p{Han}]"),
        concat!("(?:", contractions_i!(), ")?")
    ),
    r"|\p{N}{1,3}|", punct!(), r"[\r\n]*|", spaces!()
)];

/// `K2_HORIZON`: [`LLAMA3`] with marks and the two joiners in a word.
#[rustfmt::skip]
pub(super) const K2_HORIZON: &[&str] = &[concat!(
    contractions_i!(), "|", prefix!(), r"[\p{L}\p{M}\u{200C}\u{200D}]+|\p{N}{1,3}|",
    punct!(), r"[\r\n]*|", spaces!()
)];

/// `BAILINGMOE`.
#[rustfmt::skip]
pub(super) const BAILINGMOE: &[&str] = &[concat!(
    r"'(?:[sS\u{17F}dDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|", prefix!(), r"\p{L}+|\p{N}|",
    punct!(), r"[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
)];

/// `SEED_CODER`.
#[rustfmt::skip]
pub(super) const SEED_CODER: &[&str] = &[concat!(
    contractions_i!(), "|", prefix!(), r"\p{L}+|\p{N}| ?[^\s\p{L}\p{N}\r\n]+|", spaces!()
)];

/// `UFAKZEKA`: Qwen2's pattern without the English contractions.
#[rustfmt::skip]
pub(super) const UFAKZEKA: &[&str] = &[concat!(
    prefix!(), r"\p{L}+|\p{N}|", punct!(), r"[\r\n]*|", spaces!()
)];

/// `AFMOE`: digit runs, cut in threes from the right, then one run per
/// script.
pub(super) const AFMOE: &[&str] = &[
    NUM_RUN,
    r"\d{1,3}(?=(?:\d{3})*(?!\d))",
    concat!(
        r"[一-\u{9FFF}㐀-䶿\u{F900}-\u{FAFF}\u{3040}-ゟ゠-ヿ･-ﾟ⼀-\u{2FDF}]+|",
        r"[\u{E00}-\u{E7F}]+|[\u{E80}-\u{EFF}]+|[ក-\u{17FF}]+|[က-႟ꩠ-ꩿꧠ-\u{A9FF}]+|",
        r"[가-\u{D7AF}ᄀ-ᇿ]+"
    ),
    DEEPSEEK3_STEP,
];

/// `LAGUNA`: a line break rides on the line after it and a lone `\r`
/// stays in the text, then the qwen2 pattern.
pub(super) const LAGUNA: &[&str] = &[r"(?:\r?\n)+[^\r\n]*(?:\r(?!\n)[^\r\n]*)*", QWEN2_STEP];

/// `EXAONE_MOE`.
#[rustfmt::skip]
pub(super) const EXAONE_MOE: &[&str] = &[concat!(
    contractions_i!(), "|", prefix!(), r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}|",
    punct!(), r"[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+"
)];

/// `MINICPM5`.
#[rustfmt::skip]
pub(super) const MINICPM5: &[&str] = &[
    NUM3,
    concat!(
        contractions_i!(), "|", prefix!(), r"\p{L}+|\p{N}+|", punct!(), r"[\r\n]*|", spaces!()
    ),
];

/// `DEFAULT`: a file with no `tokenizer.ggml.pre`, or `"default"`. Not the
/// GPT-2 pattern alone: punctuation runs are carved out first, and digit
/// runs are cut again after it.
pub(super) const DEFAULT: &[&str] = &[
    r"[\p{P}\$\+<=>\^~\|]+",
    GPT2_STEP,
    NUM_RUN,
    "[0-9][0-9][0-9]",
];
