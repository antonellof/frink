//! `frink run --mmproj --image` held to libmtmd + libllama
//! (docs/plans/multimodal.md, step 5).
//!
//! Each case runs the binary on a step 4 or 8 golden's fixtures
//! (`frink-models/tests/fixtures/mtmd_decode/*.txt`, written by
//! `tools/oracle/mtmd_decode.cpp`) with each image as a PNG (byte for byte
//! the golden's PPM, `frink-models/tests/image_decode.rs`), the golden's
//! prompt taken raw, greedy, 32 tokens, and must print the golden's 32
//! tokens, or those up to an end token, where the command stops and the
//! golden's decode does not. So the flags, the PNG decode, the marker split, the image's
//! positions and the decode after it are the library's
//! (`tests/mtmd_decode_graphs.rs`) through the command line, against
//! libmtmd's tokens.
//!
//! Every token of the fixture vocabulary but the control ones prints as
//! `tokN`, so the printed text names each token; `<unk>` and `</s>`
//! print nothing, and a wrong one there shows in the tokens after it.
//!
//! On the host in every build that decodes an image
//! (`--no-mmproj-offload`, the text model's layers on the CPU), and on a
//! Metal build again with `-dev metal -ngl all`, the encoder on Metal by
//! `--mmproj-offload`'s default (docs/plans/multimodal.md, steps 6a and
//! 6b), against the same tokens. A CUDA, ROCm or Vulkan build refuses an
//! image, and `a_cuda_rocm_or_vulkan_build_refuses_an_image_by_name`
//! holds that.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../frink-models/tests/fixtures")
}

/// Where a run computes.
#[derive(Clone, Copy, Debug)]
enum Engine {
    /// `--no-mmproj-offload`, every layer on the CPU.
    Host,
    /// `-dev metal -ngl all`, on a Metal build: the encoder too.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    Metal,
}

/// The engines this build decodes an image on.
#[cfg_attr(
    any(feature = "cuda", feature = "rocm", feature = "vulkan"),
    allow(dead_code)
)]
fn engines() -> &'static [Engine] {
    if cfg!(feature = "metal") {
        &[Engine::Host, Engine::Metal]
    } else {
        &[Engine::Host]
    }
}

fn frink(args: &[&str]) -> Output {
    frink_on(Engine::Host, args)
}

fn frink_on(engine: Engine, args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_frink"));
    cmd.arg("--allow-multiple-instances")
        .env("FRINK_CUDA", "0")
        .env("FRINK_VULKAN", "0")
        .env("FRINK_QUIET", "1");
    match engine {
        Engine::Host => {
            cmd.env("FRINK_METAL", "0").arg("--no-mmproj-offload");
        }
        Engine::Metal => {
            cmd.args(["-dev", "metal", "-ngl", "all"]);
        }
    }
    cmd.args(args).output().expect("running frink")
}

fn path(name: &str) -> String {
    fixtures().join(name).to_str().unwrap().to_string()
}

#[cfg(not(any(feature = "cuda", feature = "rocm", feature = "vulkan")))]
mod decodes {
    use super::*;
    use frink_models::tokenizer::GgufSpmTokenizer;

    /// The golden's prompt and tokens.
    fn golden(name: &str) -> (String, Vec<u32>) {
        let text =
            std::fs::read_to_string(fixtures().join(format!("mtmd_decode/{name}.txt"))).unwrap();
        let field = |key: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(key))
                .unwrap_or_else(|| panic!("{name}: no {key:?}"))
                .to_string()
        };
        let tokens = field("tokens ")
            .split(' ')
            .map(|t| t.parse().unwrap())
            .collect();
        (field("prompt "), tokens)
    }

    /// `frink run` on one golden's fixtures, against the golden's tokens,
    /// on every engine this build decodes an image on.
    fn check(golden_name: &str, mmproj: &str, text: &str, image: &str) {
        check_images(golden_name, mmproj, text, &[image], None);
    }

    /// [`check`] with several images: each `--image` value is one entry
    /// of `values` (a comma-separated list where it holds a comma), so
    /// the images reach the prompt in the order upstream appends them.
    /// `prompt` replaces the golden's, for the marker rule.
    fn check_images(
        golden_name: &str,
        mmproj: &str,
        text: &str,
        values: &[&str],
        prompt: Option<&str>,
    ) {
        for &engine in engines() {
            check_on(engine, golden_name, mmproj, text, values, prompt);
        }
    }

    fn check_on(
        engine: Engine,
        golden_name: &str,
        mmproj: &str,
        text: &str,
        values: &[&str],
        prompt: Option<&str>,
    ) {
        let (golden_prompt, tokens) = golden(golden_name);
        let prompt = prompt.unwrap_or(&golden_prompt);
        let text_model = path(&format!("{text}_tiny.gguf"));
        let mmproj = path(&format!("{mmproj}_tiny.gguf"));
        let images: Vec<String> = values
            .iter()
            .map(|v| {
                v.split(',')
                    .map(|image| path(&format!("images/{image}.png")))
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .collect();
        let mut args = vec!["-m", &text_model, "--mmproj", &mmproj];
        for image in &images {
            args.extend(["--image", image]);
        }
        let n = tokens.len().to_string();
        args.extend([
            "-p",
            prompt,
            "--no-cnv",
            "--temp",
            "0",
            "--repeat-penalty",
            "1.0",
            // The golden's ids are compared by their text.
            "--special",
            "-n",
            &n,
        ]);
        let out = frink_on(engine, &args);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "{golden_name} on {engine:?}: {stderr}"
        );
        // Where the encoder ran, as `frink run` reports it.
        let encoder = match engine {
            Engine::Host => "CPU",
            Engine::Metal => "Metal",
        };
        assert!(
            stderr.contains(&format!("frink: vision encoder on {encoder}\n")),
            "{golden_name} on {engine:?}: the encoder did not run on {encoder}\n{stderr}"
        );
        let file = frink_gguf::GgufFile::open(&text_model).unwrap();
        let tok = GgufSpmTokenizer::from_gguf(&file).unwrap();
        // The golden's decode goes on through an end token, which neither
        // tool does: the command prints it (`--special`) and stops.
        let stops = frink_models::tokenizer::StopTokens::from_gguf(&file);
        let end = tokens.iter().position(|&t| stops.contains(t as usize));
        let answer = &tokens[..end.map_or(tokens.len(), |at| at + 1)];
        let want: String = answer.iter().map(|&t| tok.decode(&[t])).collect();
        assert_eq!(
            stdout.trim_end_matches('\n'),
            want,
            "{golden_name} on {engine:?}: frink run's tokens are not libmtmd's\n{stderr}"
        );
    }

    #[test]
    fn qwen2vl_merger_through_the_cli() {
        check(
            "qwen2vl_sections",
            "qwen2vl_mmproj",
            "qwen2vl_sections",
            "large",
        );
    }

    #[test]
    fn qwen25vl_merger_through_the_cli() {
        check("qwen25vl_wide", "qwen25vl_mmproj", "qwen2vl_text", "wide");
    }

    #[test]
    fn qwen3vl_merger_through_the_cli() {
        check("qwen3vl_small", "qwen3vl_mmproj", "qwen3vl_text", "small");
        check(
            "qwen3vl_sections",
            "qwen3vl_mmproj",
            "qwen3vl_sections",
            "large",
        );
    }

    /// The routed text tower behind the same projector: one image, and
    /// three with the last two side by side.
    #[test]
    fn qwen3vlmoe_through_the_cli() {
        let mmproj = "qwen3vl_mmproj";
        check("qwen3vlmoe_large", mmproj, "qwen3vlmoe_text", "large");
        check_images(
            "qwen3vlmoe_three_b5",
            mmproj,
            "qwen3vlmoe_sections",
            &["tall", "large", "small"],
            None,
        );
    }

    /// Qwen4, on its own engine: two images side by side, and one in a
    /// file that names no image token. The goldens are of whole images, as
    /// `-b`'s default leaves them.
    ///
    /// On the host alone. A whole image is a batch of more than eight rows,
    /// which Metal multiplies in half precision, and the random model's
    /// tokens do not survive that; `frink-models`' `mtmd_decode_graphs` and
    /// `qwen4exp_metal_f32_tiles` hold the device to these goldens.
    ///
    /// Sabotage: resume the text after an image at the row count
    /// (`Placed::resume_at`); red.
    #[test]
    fn qwen4_through_the_cli() {
        for (golden, text, images) in [
            ("qwen4exp_two", "qwen4exp_vision", &["small", "tall"][..]),
            (
                "qwen4exp_merged_small",
                "qwen4exp_merged_vision",
                &["small"],
            ),
        ] {
            check_on(Engine::Host, golden, "qwen4exp_mmproj", text, images, None);
        }
    }

    /// Gemma 3 (step 7): the image between `<start_of_image>` and
    /// `<end_of_image>`, at text positions, decoded with causal attention
    /// off, on both engines. Greedy tokens alone do not tell the
    /// attention rule apart on these fixtures (a causal image moves the
    /// logits by 0.09 and keeps every argmax); the logit goldens
    /// (`mtmd_decode_graphs`) hold it. This holds the CLI's wiring.
    ///
    /// Sabotage: Gemma 3's two markers swapped (`image_markers`); red.
    #[test]
    fn gemma3_through_the_cli() {
        check("gemma3_small", "gemma3_mmproj", "gemma3_text", "small");
        check("gemma3_tall", "gemma3_mmproj", "gemma3_text", "tall");
    }

    /// Pixtral (step 7): the image's merged rows with an `[IMG_BREAK]`
    /// after each row of them, `[IMG_END]` after the image and nothing
    /// before it, at text positions, causal, through Mistral Small 3.1's
    /// `mistral3` text tower and Pixtral 12B's `llama` one, on both
    /// engines.
    ///
    /// Sabotage: Pixtral's end marker dropped (`image_markers`); red.
    #[test]
    fn pixtral_through_the_cli() {
        check("pixtral_tall", "pixtral_mmproj", "pixtral_text", "tall");
        check(
            "pixtral12b_small",
            "pixtral12b_mmproj",
            "pixtral12b_text",
            "small",
        );
    }

    /// LLaVA (step 7): the image's rows with no marker on either side,
    /// at text positions, causal, through a `llama` text tower, on both
    /// engines: LLaVA 1.5's shape, two images with nothing between them,
    /// and Yi-VL's normed projector.
    ///
    /// Sabotage: Pixtral's end marker given to LLaVA (`image_markers`);
    /// red.
    #[test]
    fn llava_through_the_cli() {
        check("llava_small", "llava_mmproj", "pixtral12b_text", "small");
        // The one whose tokens an extra marker changes.
        check("llava_large_b5", "llava_mmproj", "pixtral12b_text", "large");
        check_images(
            "llava_two_b5",
            "llava_mmproj",
            "pixtral12b_text",
            &["tall", "small"],
            None,
        );
        check(
            "llava_norm_small",
            "llava_norm_mmproj",
            "pixtral12b_text",
            "small",
        );
    }

    /// LLaVA 1.6 (step 7) through a `llama` text tower, on both engines: 3
    /// by 2 tiles with the overview after them, and a tiled image beside
    /// one taken whole, with no token of their own.
    ///
    /// Sabotage: the overview first (`mmproj::markers`); red.
    #[test]
    fn llava16_through_the_cli() {
        let (mmproj, text) = ("llava16_mmproj", "pixtral12b_text");
        check("llava16_large", mmproj, text, "large");
        check_images("llava16_two_b5", mmproj, text, &["tall", "small"], None);
    }

    /// Idefics3 (SmolVLM, step 7): one image cut into tiles, each a chunk
    /// behind its row and column, the overview last, through a `llama`
    /// text tower, on both engines: 3 by 2 tiles, two images of different
    /// grids, one row of tiles, and an image of one tile from a file
    /// without a longest edge.
    ///
    /// Sabotage: the tile's row and column swapped, or the overview first
    /// (`mmproj::markers`); red.
    #[test]
    fn idefics3_through_the_cli() {
        let (mmproj, text) = ("idefics3_mmproj", "idefics3_text");
        check("idefics3_large", mmproj, text, "large");
        check_images("idefics3_two_b5", mmproj, text, &["tall", "small"], None);
        check("idefics3_strip", mmproj, text, "strip");
        check(
            "idefics3_noedge_small",
            "idefics3_noedge_mmproj",
            text,
            "small",
        );
    }

    /// InternVL (step 7) through a `qwen2` text tower, on both engines:
    /// 3 by 2 tiles and the overview between `<img>` and `</img>`, a tiled
    /// image beside one taken whole, and the tower that norms Q and K.
    ///
    /// Sabotage: the overview first (`mmproj::markers`); red.
    #[test]
    fn internvl_through_the_cli() {
        let (mmproj, text) = ("internvl_mmproj", "internvl_text");
        check("internvl_large", mmproj, text, "large");
        check_images("internvl_two_b5", mmproj, text, &["tall", "small"], None);
        check("internvl_small", mmproj, text, "small");
        check(
            "internvl_qknorm_strip",
            "internvl_qknorm_mmproj",
            text,
            "strip",
        );
    }

    /// MiniCPM-V (step 7) through a `llama` text tower, on both engines:
    /// the 2.6 markers over 3 by 2 slices, and over a sliced image beside
    /// one that is its overview alone; 2.5's, and a file of each kind that
    /// leaves the query count to its version.
    ///
    /// Sabotage: `MINICPMV_26` for version 2 (`mmproj::markers`); red.
    #[test]
    fn minicpmv_through_the_cli() {
        let text = "minicpmv_text";
        check("minicpmv26_grid", "minicpmv26_mmproj", text, "grid");
        let two = &["tall", "small"];
        check_images("minicpmv26_two_b5", "minicpmv26_mmproj", text, two, None);
        check("minicpmv25_tall", "minicpmv25_mmproj", text, "tall");
        let qwen2 = "minicpmv_text_qwen2";
        check("minicpmv26_qwen2_grid", "minicpmv26_mmproj", qwen2, "grid");
        let qwen3 = "minicpmv_text_qwen3";
        check("minicpmv26_qwen3_grid", "minicpmv26_mmproj", qwen3, "grid");
        check_images("minicpmv40_two", "minicpmv40_mmproj", text, two, None);
    }

    /// An image's tiles count against the context: 63 image rows and
    /// their markers, 85 in all, are refused at `-c 85`, which leaves no
    /// room to generate, and served at `-c 86`, one token.
    ///
    /// Sabotage: count an image as one row (`prompt_rows`); red.
    #[test]
    fn every_tile_counts_against_the_context() {
        let (prompt, tokens) = golden("idefics3_large");
        let model = path("idefics3_text_tiny.gguf");
        let mmproj = path("idefics3_mmproj_tiny.gguf");
        let image = path("images/large.png");
        let run = |ctx: &str| {
            frink(&[
                "-m",
                &model,
                "--mmproj",
                &mmproj,
                "--image",
                &image,
                "-p",
                &prompt,
                "--no-cnv",
                "--temp",
                "0",
                "--repeat-penalty",
                "1.0",
                "-n",
                "8",
                "-c",
                ctx,
            ])
        };
        let out = run("85");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{stderr}");
        assert!(
            stderr.contains("prompt length 85 >= context size 85"),
            "{stderr}"
        );
        let out = run("86");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stderr}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(stdout.trim(), format!("tok{}", tokens[0]), "{stderr}");
    }

    /// Several images, `--image` repeated and comma-separated at once
    /// (`common/arg.cpp:2650` appends every value of every occurrence):
    /// two with text between them, the tall one first; three, the prompt
    /// opening on one and the last two adjacent. Each prints libmtmd's
    /// tokens.
    ///
    /// Sabotage: the `--image` occurrences taken in reverse order
    /// (`image_paths`); red.
    #[test]
    fn several_images_through_the_cli() {
        check_images(
            "qwen2vl_two",
            "qwen2vl_mmproj",
            "qwen2vl_sections",
            &["tall", "small"],
            None,
        );
        check_images(
            "qwen3vl_three",
            "qwen3vl_mmproj",
            "qwen3vl_text",
            &["tall,large", "small"],
            None,
        );
    }

    /// `llama-mtmd-cli`'s single-turn rule with several images
    /// (`mtmd-cli.cpp:644-649`): a prompt holding no marker gets one in
    /// front per image, so the golden whose prompt opens on two adjacent
    /// markers is the same run with the markers left out.
    ///
    /// Sabotage: `with_markers` prepending one marker whatever the image
    /// count; the run is refused (one marker, two images).
    #[test]
    fn a_prompt_without_markers_gets_one_per_image_in_front() {
        let (prompt, _) = golden("qwen25vl_adjacent");
        let bare = prompt.replace("<__media__>", "");
        assert_eq!(prompt, format!("<__media__><__media__>{bare}"));
        check_images(
            "qwen25vl_adjacent",
            "qwen25vl_mmproj",
            "qwen2vl_text",
            &["wide", "grid"],
            Some(&bare),
        );
    }

    /// What `frink run` does not serve with an image is refused by name,
    /// before anything is generated.
    #[test]
    fn what_the_cli_does_not_serve_is_refused_by_name() {
        let model = path("qwen3vl_text_tiny.gguf");
        let mmproj = path("qwen3vl_mmproj_tiny.gguf");
        let small = path("images/small.png");
        let refusal = |args: &[&str], needle: &str| {
            let out = frink(args);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                !out.status.success() && stderr.contains(needle),
                "{args:?}: wanted {needle:?} in\n{stderr}"
            );
        };
        refusal(
            &["-m", &model, "--image", &small, "-p", "x", "-n", "1"],
            "--image needs --mmproj",
        );
        let ppm = path("mmproj_images/small.ppm");
        refusal(
            &[
                "-m", &model, "--mmproj", &mmproj, "--image", &ppm, "-p", "x", "-n", "1",
            ],
            "Netpbm",
        );
        refusal(
            &[
                "-m", &model, "--mmproj", &model, "--image", &small, "-p", "x", "-n", "1",
            ],
            "--mmproj",
        );
        // The Qwen2-VL projector's rows (24 wide) into the Qwen3-VL text
        // tower, which takes 72 (two deepstack layers).
        let qwen2 = path("qwen2vl_mmproj_tiny.gguf");
        refusal(
            &[
                "-m", &model, "--mmproj", &qwen2, "--image", &small, "-p", "x", "-n", "1",
            ],
            "the mmproj is not this model's",
        );
        // The same of Qwen4's engine, a draft beside an image on it, and
        // an engine that takes none.
        let qwen4 = path("qwen4exp_vision_tiny.gguf");
        let own = path("qwen4exp_mmproj_tiny.gguf");
        let deepseek4 = path("deepseek4_tiny.gguf");
        for (model, mmproj, drafter, why) in [
            (&qwen4, &mmproj, "none", "the mmproj is not this model's"),
            (&qwen4, &own, "ngram-simple", "--image with a draft model"),
            (&deepseek4, &own, "none", "has no multimodal projector"),
        ] {
            let args = [
                "-m",
                model,
                "--mmproj",
                mmproj,
                "--image",
                &small,
                "-p",
                "x",
                "-n",
                "1",
                "--spec-type",
                drafter,
            ];
            refusal(&args, why);
        }
        // A marker count that is not the image count, either way.
        let two = format!("{small},{small}");
        refusal(
            &[
                "-m",
                &model,
                "--mmproj",
                &mmproj,
                "--image",
                &two,
                "-p",
                "<__media__>",
                "--no-cnv",
                "-n",
                "1",
            ],
            "(1) does not match number of bitmaps (2)",
        );
        refusal(
            &[
                "-m",
                &model,
                "--mmproj",
                &mmproj,
                "--image",
                &small,
                "-p",
                "<__media__><__media__>",
                "--no-cnv",
                "-n",
                "1",
            ],
            "does not match number of bitmaps",
        );
    }
}

/// A CUDA, ROCm or Vulkan build refuses `--image` by name (their part of
/// step 6 of the plan is still to come), and never decodes on the host
/// instead.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
#[test]
fn a_cuda_rocm_or_vulkan_build_refuses_an_image_by_name() {
    let out = frink(&[
        "-m",
        &path("qwen3vl_text_tiny.gguf"),
        "--mmproj",
        &path("qwen3vl_mmproj_tiny.gguf"),
        "--image",
        &path("images/small.png"),
        "-p",
        "x",
        "-n",
        "1",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && stderr.contains("CPU and on Metal only"),
        "{stderr}"
    );
}
