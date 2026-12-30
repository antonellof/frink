//! `frink download <repo> [file] [--local-dir DIR]`
//!
//! Deliberately the same shape as `hf download`, so a command copied
//! off a model card runs unchanged. The point is that it needs no
//! Python: `frink pull` used to shell out to the `hf` CLI, so a Rust
//! engine could not fetch its own weights without `pip install
//! huggingface_hub`.
//!
//! The transport is [`frink_models::hub`], which `frink-server`
//! already used for `POST /admin/download`: IPv4 resolved first because
//! Hugging Face publishes AAAA records that black-hole on some
//! networks, `HF_TOKEN` for gated repos, `HF_ENDPOINT` for mirrors, and
//! a byte range so an interrupted download resumes.
use std::path::PathBuf;

use frink_models::hub::fetch::{parts_of, Strays};
use frink_models::hub::fetch_matching;
use frink_models::hub::hf_ref::{Bar, HfRef};

#[derive(clap::Args, Debug)]
pub struct DownloadArgs {
    /// Hugging Face repo id, for example
    /// `bartowski/Llama-3.2-3B-Instruct-GGUF`.
    ///
    /// Also accepts llama.cpp's `-hf` shape, `repo:QUANT`, so
    /// `TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF:Q4_K_M` works. Before
    /// that, the whole string was sent to the Hub as a repo id and came
    /// back a bare `401`, which reads like an auth problem and is not
    /// one.
    pub repo: String,

    /// File to fetch, by its path in the repo, or a glob. Any part of a
    /// split model brings all of them. Defaults to the repo's single model,
    /// and names them rather than choosing when several match.
    #[arg(default_value = "*.gguf")]
    pub file: String,

    /// Where to put it. `hf download` spells this the same way. A model of
    /// several files, or from a folder, gets a folder of its own there.
    #[arg(long = "local-dir", default_value = "models")]
    pub local_dir: PathBuf,
}

pub fn run(args: DownloadArgs) -> anyhow::Result<()> {
    // `repo:QUANT` is resolved here rather than passed through, so the
    // quant tag means what it does with `-hf`. An explicit `file` argument
    // still wins: it is what the user typed.
    let hf = HfRef::parse(&args.repo);
    let file = match (&hf.quant, args.file.as_str()) {
        (Some(_), "*.gguf") => {
            let resolved = hf.resolve().map_err(anyhow::Error::msg)?;
            println!("resolved {} to {resolved}", args.repo);
            resolved
        }
        _ => args.file,
    };
    let path = fetch_matching(
        &Bar::new(),
        &hf.repo,
        &file,
        &args.local_dir,
        Strays::Refuse,
    )
    .map_err(anyhow::Error::msg)?;
    eprintln!();
    let parts = parts_of(&path.to_string_lossy()).map_err(anyhow::Error::msg)?;
    let bytes: u64 = parts
        .iter()
        .filter_map(|part| Some(std::fs::metadata(part).ok()?.len()))
        .sum();
    let gb = bytes as f64 / 1024.0 / 1024.0 / 1024.0;
    println!("saved {} ({gb:.2} GiB)", path.display());
    Ok(())
}
