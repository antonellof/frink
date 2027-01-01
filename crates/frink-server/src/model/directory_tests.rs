use super::*;

/// A directory goes where its `config.json` says, and one no loader
/// takes is refused by the architecture it names.
#[test]
fn a_directory_is_routed_by_the_architecture_it_names() {
    let dir = std::env::temp_dir().join(format!("frink_routed_dir_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let load = |config: Option<&str>| {
        let path = dir.join("config.json");
        let _ = std::fs::remove_file(&path);
        if let Some(arch) = config {
            std::fs::write(&path, format!(r#"{{"architectures": ["{arch}"]}}"#)).unwrap();
        }
        match load_from_path(dir.to_str().unwrap()) {
            Ok(_) => panic!("{config:?} loaded"),
            Err(e) => format!("{e:#}"),
        }
    };
    let other = load(Some("Gemma3ForCausalLM"));
    assert!(other.contains("Gemma3ForCausalLM"), "{other}");
    let none = load(None);
    assert!(none.contains("config.json"), "{none}");
    // Its own loader opens the index first, and there is none here.
    let k3 = load(Some(KIMI_K3_HF));
    assert!(!k3.contains(KIMI_K3_HF) && !k3.contains("convert"), "{k3}");
    std::fs::remove_dir_all(&dir).unwrap();
}
