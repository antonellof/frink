use super::*;

fn fixture() -> ShardedGguf {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    ShardedGguf::open(format!("{dir}/deepseek4_q8_tiny.gguf")).unwrap()
}

fn kept(tag: &str) -> Kept {
    let name = format!("frink-expert-keeper-{}-{tag}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    std::fs::remove_dir_all(&dir).ok();
    Kept { dir, reset: false }
}

/// Two layers of four experts, one chosen a token, and one not streamed.
fn counts() -> LayerCounts {
    let layer = || Some(Arc::new(RoutingCounts::new(4, 1)));
    vec![None, layer(), layer()]
}

fn select(counts: &LayerCounts, layer: usize, experts: &[usize]) {
    counts[layer].as_ref().unwrap().record(experts);
}

fn stored(kept: &Kept, counts: &LayerCounts) -> Vec<Layer> {
    let file = fixture();
    let path = file::path_for(&kept.dir, file.shard_paths());
    let model = file::fingerprint(&file).unwrap();
    let profile = file::read(&path, &model, &shape(counts)).unwrap();
    profile.map_or(Vec::new(), |p| p.layers)
}

#[test]
fn the_setting_is_read_and_anything_else_refused() {
    assert_eq!(parse_setting(None), Ok(Some(false)));
    assert_eq!(parse_setting(Some("1")), Ok(Some(false)));
    assert_eq!(parse_setting(Some("reset ")), Ok(Some(true)));
    assert_eq!(parse_setting(Some("0")), Ok(None));
    for bad in ["off", "2", "yes"] {
        assert!(parse_setting(Some(bad)).is_err(), "{bad:?} accepted");
    }
}

/// Two processes run the same model at once, as two keepers do here. Each
/// adds what it counted, whoever writes last, and writing twice does not
/// count twice.
///
/// Sabotage: do not advance `written.counts` after a write, and layer 1
/// counts double; start from an empty profile in `Keeping::write`, and
/// one process's counts are lost.
#[test]
fn processes_that_share_a_profile_add_to_it() {
    let kept = kept("shared");
    let file = fixture();
    let (a, b) = (counts(), counts());
    let (one, none) = open_in(&kept, &file, &a).unwrap();
    let (two, _) = open_in(&kept, &file, &b).unwrap();
    assert!(none.is_empty(), "there was no profile yet");
    one.0.write();
    assert!(stored(&kept, &a).is_empty(), "nothing was counted");

    select(&a, 1, &[0, 0, 3]);
    one.0.write();
    one.0.write();
    select(&b, 1, &[3, 3]);
    drop(two);
    select(&a, 2, &[1]);
    drop(one);
    let layers = stored(&kept, &a);
    assert_eq!((layers[0].layer, layers[0].tokens), (1, 5));
    assert_eq!(layers[0].selections, [2, 0, 0, 3]);
    assert_eq!((layers[1].layer, layers[1].tokens), (2, 1));

    // The next load ranks by it, hottest first, across layers.
    let next = counts();
    let (keeper, hot) = open_in(&kept, &file, &next).unwrap();
    let hot: Vec<_> = hot.iter().map(|k| (k.layer, k.expert)).collect();
    assert_eq!(hot, [(1, 3), (1, 0), (2, 1)]);
    assert!(next[1].as_ref().unwrap().recent(3) > 0);
    // Loading and unloading is no use of any expert.
    drop(keeper);
    assert_eq!(stored(&kept, &a), layers);

    let reset = Kept {
        reset: true,
        ..kept.clone()
    };
    let (_keeper, hot) = open_in(&reset, &file, &counts()).unwrap();
    assert!(hot.is_empty() && stored(&kept, &a).is_empty(), "not reset");
    std::fs::remove_dir_all(&kept.dir).ok();
}

/// A running model's counts reach the file without an unload.
#[test]
fn counts_are_written_while_the_model_runs() {
    let kept = kept("ticking");
    let counts = counts();
    let (keeper, _) = open_in(&kept, &fixture(), &counts).unwrap();
    select(&counts, 1, &[2]);
    let ticking = Arc::clone(&keeper.0);
    let ticker = std::thread::spawn(move || ticking.write_until_stopped(Duration::from_millis(5)));
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while stored(&kept, &counts).is_empty() {
        assert!(std::time::Instant::now() < deadline, "never written");
        std::thread::sleep(Duration::from_millis(2));
    }
    drop(keeper);
    ticker.join().unwrap();
    std::fs::remove_dir_all(&kept.dir).ok();
}
