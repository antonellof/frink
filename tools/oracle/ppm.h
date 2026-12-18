// A binary PPM (P6, maxval 255) read into packed 8-bit RGB: the image
// format of the multimodal oracles (mtmd_embd.cpp, mtmd_decode.cpp), so
// they need no image decoder. Decoding PNG/JPEG is step 5 of
// docs/plans/multimodal.md, held to libmtmd's own decoder (wuffs,
// `mtmd_helper_bitmap_init_from_buf`).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static bool read_ppm(const char * path, uint32_t & nx, uint32_t & ny, std::vector<unsigned char> & rgb) {
    FILE * f = std::fopen(path, "rb");
    if (!f) {
        return false;
    }
    char magic[3] = {};
    unsigned w = 0, h = 0, maxval = 0;
    const bool ok = std::fscanf(f, "%2s %u %u %u", magic, &w, &h, &maxval) == 4 &&
                    std::strcmp(magic, "P6") == 0 && maxval == 255 && w > 0 && h > 0 &&
                    std::fgetc(f) != EOF; // the one whitespace byte after maxval
    if (!ok) {
        std::fclose(f);
        return false;
    }
    rgb.resize((size_t) w * h * 3);
    const size_t got = std::fread(rgb.data(), 1, rgb.size(), f);
    std::fclose(f);
    nx = w;
    ny = h;
    return got == rgb.size();
}
