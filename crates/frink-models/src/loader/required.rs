//! What `ml.get_key` and `create_tensor` ask of a file with no
//! `TENSOR_NOT_REQUIRED`: the key or the tensor is there, in the shape
//! llama.cpp asks for, or the load stops and names it. The dedicated
//! engines' loaders (`crate::models`) read their files through these.

use frink_gguf::{GgufValue, TensorSource};

use super::LoadError;

/// A refusal by name.
pub(crate) fn refuse(arch: &str, why: impl Into<String>) -> LoadError {
    LoadError::UnsupportedFeature(arch.to_string(), why.into())
}

pub(crate) fn req_u64(file: &impl TensorSource, key: &str) -> Result<u64, LoadError> {
    file.metadata_u64(key)
        .ok_or_else(|| LoadError::MissingHparam(key.to_string()))
}

pub(crate) fn req_f32(file: &impl TensorSource, key: &str) -> Result<f32, LoadError> {
    file.metadata_f32(key)
        .ok_or_else(|| LoadError::MissingHparam(key.to_string()))
}

/// `{arch}.{name}` as an array of integers, each through `read`; `None`
/// when it is absent.
pub(crate) fn opt_integers<T>(
    file: &impl TensorSource,
    arch: &str,
    name: &str,
    read: impl Fn(&GgufValue) -> Option<T>,
) -> Result<Option<Vec<T>>, LoadError> {
    let k = format!("{arch}.{name}");
    match file.metadata(&k) {
        None => Ok(None),
        Some(GgufValue::Array(items)) => items
            .iter()
            .map(|v| read(v).ok_or_else(|| refuse(arch, format!("`{k}` holds {v:?}"))))
            .collect::<Result<_, _>>()
            .map(Some),
        Some(other) => Err(refuse(arch, format!("`{k}` is not an array: {other:?}"))),
    }
}

/// A tensor's shape against the one `create_tensor` asks for, in ggml
/// order (`ne[0]` first). A trailing 1 is the same shape.
pub(crate) fn check_shape(
    file: &impl TensorSource,
    name: &str,
    want: &[usize],
) -> Result<(), LoadError> {
    let info = file.find_tensor(name).ok_or_else(|| {
        LoadError::UnsupportedFeature(
            name.to_string(),
            "absent; llama.cpp creates it REQUIRED (flag 0)".into(),
        )
    })?;
    let mut got: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
    let mut want = want.to_vec();
    while got.len() > 1 && got.last() == Some(&1) {
        got.pop();
    }
    while want.len() > 1 && want.last() == Some(&1) {
        want.pop();
    }
    if got != want {
        return Err(LoadError::UnsupportedFeature(
            name.to_string(),
            format!("shape {got:?}, llama.cpp's create_tensor asks for {want:?}"),
        ));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod testing {
    use frink_gguf::{GgufError, GgufValue, MmapHandle, ShardedGguf, TensorInfo, TensorSource};

    /// A file's header with some keys replaced, or removed.
    pub(crate) struct Edited<'a> {
        pub file: &'a ShardedGguf,
        pub edits: Vec<(String, Option<GgufValue>)>,
    }

    impl TensorSource for Edited<'_> {
        fn metadata(&self, key: &str) -> Option<&GgufValue> {
            match self.edits.iter().find(|(k, _)| k == key) {
                Some((_, value)) => value.as_ref(),
                None => TensorSource::metadata(self.file, key),
            }
        }
        fn find_tensor(&self, name: &str) -> Option<&TensorInfo> {
            TensorSource::find_tensor(self.file, name)
        }
        fn tensor_bytes(&self, name: &str) -> Result<&[u8], GgufError> {
            TensorSource::tensor_bytes(self.file, name)
        }
        fn tensor_mapped_range(
            &self,
            name: &str,
        ) -> Result<(std::sync::Arc<MmapHandle>, std::ops::Range<usize>), GgufError> {
            TensorSource::tensor_mapped_range(self.file, name)
        }
    }
}
