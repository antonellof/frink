//! An image in a request.
#![no_main]
use frink_models::mmproj::image::decode_image;

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    if let Ok(img) = decode_image(data) {
        std::hint::black_box(&img);
    }
});
