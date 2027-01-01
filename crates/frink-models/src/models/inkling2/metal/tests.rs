//! The device run against the host body on `inkling2_loop_metal_tiny`
//! (`scripts/make_inkling2_fixture.py --metal`: Q8_0, 128-wide heads, a
//! looped core, both layer kinds). Hardware tests: `cargo test -p
//! frink-models --features metal -- --ignored inkling2::metal`.

use super::super::{Inkling2Engine, Inkling2State, KvRowsVec};
use super::to_host;
use crate::engine::Engine;
use crate::engine_factory::{load_inkling2_engine_from_path, ServedEngine};

fn load() -> Inkling2Engine {
    let path = format!(
        "{}/tests/fixtures/inkling2_loop_metal_tiny.gguf",
        env!("CARGO_MANIFEST_DIR")
    );
    let Ok(ServedEngine::Inkling2(engine)) =
        load_inkling2_engine_from_path(std::path::Path::new(&path))
    else {
        panic!("the Metal Inkling fixture loads");
    };
    *engine
}

const PROMPT: [usize; 6] = [1, 5, 9, 13, 17, 21];
// Past the store's first 256 rows, so the growth is covered.
const STEPS: usize = 256;

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

/// The worst absolute logit difference.
fn apart(dev: &[f32], host: &[f32]) -> f32 {
    assert_eq!(dev.len(), host.len(), "vocabulary");
    dev.iter()
        .zip(host)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max)
}

/// [`apart`], against the logits' scale (the
/// softcap bounds them by 5). The device's Q8_0 matvecs take f32
/// activations where the host quantizes them to Q8_0 as ggml's CPU
/// does, so the two differ by that rounding, not by a form.
fn assert_close(dev: &[f32], host: &[f32], what: &str) {
    let worst = apart(dev, host);
    assert!(
        worst < TOL,
        "{what}: device and host logits differ by {worst}"
    );
    // The greedy token agrees unless the host's top two are within the
    // tolerance of each other (a near tie either side may take).
    let (best, d) = (argmax(host), argmax(dev));
    let margin = host[best] - host[d];
    assert!(
        d == best || margin < 2.0 * TOL,
        "{what}: greedy token {d} on the device, {best} on the host, {margin} apart"
    );
}

/// The logit tolerance: twice the worst difference over the positions
/// below, 0.024.
const TOL: f32 = 0.05;

fn host_kv_rows(state: &Inkling2State) -> usize {
    state
        .slots
        .iter()
        .map(|s| match &s.k {
            KvRowsVec::F16(v) => v.len(),
            KvRowsVec::F32(v) => v.len(),
        })
        .sum()
}

/// Every token of the request is one command buffer and one wait, its
/// K/V never on the host, and its logits the host body's.
///
/// The logits are held at nine positions in ten, not at each. The
/// fixture's weights are random and its routing takes 2 experts of 4 ten
/// times a token, so a position now and then sits on a tie: two HOST runs
/// whose matvecs differ by one part in a million part by 1 to 4 on most
/// token sequences. A wrong form moves nearly every position. The tokens
/// are fixed, because the host's own greedy tokens change with its
/// rounding, and once led here to such a tie.
///
/// Sabotage: double `expert_weights_scale` in `spec` (`super`).
#[test]
#[ignore = "needs Metal"]
fn the_device_run_is_the_host_body_with_one_wait_a_token() {
    let engine = load();
    assert_eq!(
        engine.device_refusal(),
        None,
        "the fixture is the device run's shape"
    );
    let mut dev = engine.new_state();
    assert!(
        dev.on_device(),
        "Metal is selected and the run serves the file"
    );
    let mut host = engine.host_state();

    let mut far = Vec::new();
    for pos in 0..PROMPT.len() + STEPS {
        let t = PROMPT[pos % PROMPT.len()];
        let waits = frink_metal::metal_waits_on_this_thread();
        let d = engine.forward_token_on_worker(t, pos, &mut dev);
        assert_eq!(
            frink_metal::metal_waits_on_this_thread() - waits,
            1,
            "position {pos}: one wait a token"
        );
        let h = engine.forward_token_on_worker(t, pos, &mut host);
        let by = apart(&d, &h);
        if by >= TOL {
            far.push((pos, by));
        }
    }
    let n = PROMPT.len() + STEPS;
    assert!(
        far.len() * 10 <= n,
        "{} of {n} positions differ by {TOL} or more: {far:?}",
        far.len()
    );
    assert!(dev.on_device(), "no token fell back to the host");
    assert_eq!(dev.device.as_ref().unwrap().seq_len(), n);
    assert_eq!(host_kv_rows(&dev), 0, "no K/V row on the host");
    assert_eq!(dev.n_past, n);
}

/// A request handed back to the host mid-sequence continues from the
/// device's cache and conv state: the same logits as a request that was
/// on the host all along.
#[test]
#[ignore = "needs Metal"]
fn a_request_handed_to_the_host_continues_from_the_device_state() {
    let engine = load();
    let mut moved = engine.new_state();
    assert!(moved.on_device());
    let mut host = engine.host_state();
    let mut tok = 0;
    for pos in 0..16 {
        let t = PROMPT.get(pos).copied().unwrap_or(tok);
        if pos == 10 {
            to_host(&mut moved);
            assert!(!moved.on_device());
        }
        let m = engine.forward_token_on_worker(t, pos, &mut moved);
        let h = engine.forward_token_on_worker(t, pos, &mut host);
        assert_close(&m, &h, &format!("position {pos}"));
        tok = argmax(&h);
    }
    assert_eq!(host_kv_rows(&moved), host_kv_rows(&host));
}

/// A batch whose last layer does not encode commits nothing: the request
/// goes to the host with the cache and conv histories the batches before it
/// left, and the whole batch runs there.
///
/// Sabotage: in `forward`, drop the device state without `to_host`; red.
#[test]
#[ignore = "needs Metal"]
fn a_batch_that_does_not_encode_runs_whole_on_the_host() {
    let mut engine = load();
    let prompt: Vec<usize> = (0..32).map(|i| PROMPT[i % PROMPT.len()] + i % 3).collect();
    let (before, batch) = prompt.split_at(20);
    let [mut state, mut moved] = [(); 2].map(|()| {
        let mut state = engine.new_state();
        engine.prefill(before, 0, &mut state);
        assert!(state.on_device());
        state
    });
    to_host(&mut moved);

    // Only the device reads the plan.
    let plan = engine.device_plan.get_mut().unwrap().as_mut().unwrap();
    plan.experts.last_mut().unwrap().1.stride += 1;

    let got = engine.prefill(batch, before.len(), &mut state);
    let want = engine.prefill(batch, before.len(), &mut moved);
    assert!(!state.on_device() && engine.failure(&state).is_none());
    assert_eq!((state.n_past, got.len()), (32, engine.vocab_size()));
    assert_eq!(got, want);
    assert_eq!(host_kv_rows(&state), host_kv_rows(&moved));
    let next = argmax(&want);
    assert_eq!(
        engine.forward_token(next, 32, &mut state),
        engine.forward_token(next, 32, &mut moved)
    );
}
