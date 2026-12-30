//! `-hf user/repo[:QUANT]`, llama.cpp's one-command model fetch:
//! [`frink_models::hub::hf_ref`], which the server uses too.

/// Resolves a `-hf` reference to a local path, downloading it once.
pub fn resolve(spec: &str, file: Option<&str>, offline: bool) -> anyhow::Result<String> {
    let path =
        frink_models::hub::hf_ref::for_command(spec, file, offline).map_err(anyhow::Error::msg)?;
    Ok(path.to_string_lossy().into_owned())
}
