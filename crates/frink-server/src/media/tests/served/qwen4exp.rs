//! Images on Qwen4, the one engine outside the generic decoder that takes
//! them.

use super::*;
use crate::server_draft::{configure, Asked, Deployment, DraftTarget};

/// Two images with text between them, encoded on the CPU whatever the build,
/// as the golden's are: this random model's answer does not survive the
/// rounding of the encoder on Metal (#1243).
const QWEN4: Case = Case {
    golden: "qwen4exp_apart",
    text: "qwen4exp_vision",
    mmproj: "qwen4exp_mmproj",
    images: &["tall", "small"],
};

/// Decoded on the host whatever the build, by the f32 cache the golden has:
/// on Metal the image's batches are over eight rows, which the kernels
/// multiply in half precision, and the tokens do not survive that.
/// `qwen4exp_metal_f32_tiles` and `mtmd_decode_graphs` hold the device to it.
///
/// Sabotage: the row count for the position after an image
/// (`Placed::resume_at`); the tokens go wrong.
#[tokio::test]
async fn qwen4_images_reach_libmtmds_tokens_through_every_chat_route() {
    every_route_answers_libmtmds_tokens(QWEN4).await;
}

/// A drafter loaded beside the projector (by n-grams; a draft model is
/// refused at startup) leaves an image's answer alone.
///
/// Sabotage: hand the image prompt to `Drafted` (`run_generation`); it is
/// refused.
#[tokio::test]
async fn a_drafter_sits_out_an_image() {
    let (mut state, want) = state_with(QWEN4, CONTENT, None);
    let active = Arc::get_mut(state.active.get_mut().unwrap().as_mut().unwrap()).unwrap();
    let crate::loaded::Loaded::Generative(model) = &mut active.loaded else {
        panic!("a generative model");
    };
    let Some(Model::Qwen4exp(m)) = Arc::get_mut(model) else {
        panic!("Qwen4's engine");
    };
    let asked = Asked {
        types: Some("ngram-simple".into()),
        sizes: Some("simple-size-n=1,simple-size-m=3".into()),
        ..Asked::default()
    };
    let target = DraftTarget::Qwen4exp(&m.loaded.engine);
    m.draft = configure(asked, None, target, Deployment::default()).unwrap();
    assert!(m.draft.is_some());
    every_route_of((test_app_with_state(Arc::new(state)), want), QWEN4).await;
}

/// Startup takes Qwen4's projector, and refuses by name one of another
/// width, a draft model beside it, and one for an engine that takes no
/// image.
#[test]
fn startup_checks_the_projector_of_a_qwen4() {
    let check = |model: &str, mmproj: &str, draft: bool| {
        let path = fixture(&format!("{model}_tiny.gguf"));
        let loaded = crate::model::load_from_path(&path).expect(model).model;
        let mmproj = fixture(&format!("{mmproj}_tiny.gguf"));
        let conflicts = crate::media::Conflicts { draft };
        crate::media::check(&loaded, Some(&path), &mmproj, conflicts)
            .map(|_| ())
            .map_err(|e| e.to_string())
    };
    check("qwen4exp_vision", "qwen4exp_mmproj", false).unwrap();
    for (model, mmproj, draft, why) in [
        (
            "qwen4exp_vision",
            "qwen3vl_mmproj",
            false,
            "not this model's",
        ),
        (
            "qwen4exp_vision",
            "qwen4exp_mmproj",
            true,
            "beside a draft model",
        ),
        (
            "deepseek4",
            "qwen4exp_mmproj",
            false,
            "has no multimodal projector",
        ),
    ] {
        let refused = check(model, mmproj, draft).expect_err(why);
        assert!(refused.contains(why), "{refused}");
    }
}
