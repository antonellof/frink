//! Model files for the tests of this directory.

use std::path::PathBuf;

// A GGUF header written by hand, in the same shape a real writer
// emits: magic, version 3, tensor and kv counts, the kv table, the
// tensor descriptors, then 32-byte-aligned tensor data. Enough for
// discovery, which never reads past the descriptors.

pub(super) enum Kv {
    U32(u32),
    Str(&'static str),
}

fn push_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

pub(super) fn build_gguf(kvs: &[(&str, Kv)], tensors: &[(&str, usize)]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&frink_gguf::GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (key, val) in kvs {
        push_string(&mut buf, key);
        match val {
            Kv::U32(v) => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            Kv::Str(v) => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                push_string(&mut buf, v);
            }
        }
    }
    let mut offset = 0u64;
    for (name, n) in tensors {
        push_string(&mut buf, name);
        buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims
        buf.extend_from_slice(&(*n as u64).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&offset.to_le_bytes());
        offset += ((*n as u64) * 4).div_ceil(32) * 32;
    }
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    buf.resize(buf.len() + offset as usize, 0);
    buf
}

pub(super) struct TempDir(pub(super) PathBuf);
impl TempDir {
    pub(super) fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "frink_admin_{tag}_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}
