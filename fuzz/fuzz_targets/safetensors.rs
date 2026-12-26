#![no_main]
use std::io::Write;

use frink_safetensors::SafetensorsFile;

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(data).unwrap();
    let Ok(st) = SafetensorsFile::open(file.path()) else {
        return;
    };
    for name in st.tensor_names() {
        let _ = st.tensor_bytes(name);
    }
});
