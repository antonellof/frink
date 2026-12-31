//! Why a reference dumper failed, out of what it printed.

/// libllama's assert on a query row that is not whole 16-byte steps
/// (`ggml_flash_attn_ext_impl`), which a head width that is no multiple
/// of 4 trips while the graph is built.
const FLASH_HEAD_WIDTH: &str = "GGML_ASSERT(q->nb[1] % 16 == 0";

/// The line of `stderr` that names the failure: ggml's assert or
/// libllama's own error where there is one, since ggml prints a
/// backtrace after an assert and the dumper a summary after an error.
/// Otherwise the last line.
pub(super) fn reason(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr);
    let line = text
        .lines()
        .find(|l| l.contains("GGML_ASSERT("))
        .or_else(|| text.lines().find(|l| l.contains("error loading model")))
        .or_else(|| text.lines().last())
        .unwrap_or("(no stderr)")
        .trim();
    if line.contains(FLASH_HEAD_WIDTH) {
        return format!(
            "{line}: libllama's flash attention takes no head width that is not a multiple \
             of 4. LLAMA_LOGITS_FLASH_ATTN=0 runs the reference without it"
        );
    }
    line.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The assert, not the backtrace's last frame, and the switch that
    /// gets past it.
    #[test]
    fn an_assert_is_named_and_a_flash_head_width_says_what_to_set() {
        let stderr = b"sched_reserve: worst-case\n\
            ggml.c:5570: GGML_ASSERT(q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0) failed\n\
            0   libggml-base.dylib  0x01 ggml_print_backtrace + 276\n\
            17  dyld                0x02 start + 6652\n";
        let why = reason(stderr);
        assert!(why.starts_with("ggml.c:5570: GGML_ASSERT("), "{why}");
        assert!(why.contains("LLAMA_LOGITS_FLASH_ATTN=0"), "{why}");
        assert!(!why.contains("dyld"), "{why}");

        let other = reason(b"ggml.c:1: GGML_ASSERT(a) failed\n0 frame\n");
        assert_eq!(other, "ggml.c:1: GGML_ASSERT(a) failed");
    }

    /// libllama's reason for a file it does not load, and the last line
    /// where nothing names one.
    #[test]
    fn a_load_error_is_named_and_the_last_line_is_the_fallback() {
        let stderr = b"kv 27\nllama_model_load: error loading model: unknown model \
            architecture: 'x'\nfailed to load model\nfailed to load x.gguf\n";
        assert!(reason(stderr).ends_with("unknown model architecture: 'x'"));
        assert_eq!(reason(b"one\ntwo\n"), "two");
        assert_eq!(reason(b""), "(no stderr)");
    }
}
