// The RGB bytes libmtmd decodes an image file to, the oracle for
// frink's image decoder (docs/plans/multimodal.md, step 5; ADR 0011).
//
//   image_rgb <image file>
//
// Writes the decoded image to stdout as a binary PPM (P6, maxval 255):
// `wuffs_image_load_rgb_from_memory`, the call
// `mtmd_helper_bitmap_init_from_buf` makes (`tools/mtmd/mtmd-helper.cpp`
// at the pin). That is Wuffs' drop-in for `stbi_load_from_memory` with
// four channels (non-premultiplied RGBA, checksums ignored, the first
// frame only), then the alpha byte dropped (`vendor/wuffs/wuffs-image.c`).
// Built from the pin's own `vendor/wuffs` sources, with its config, so
// the formats compiled in are libmtmd's: BMP, GIF, JPEG, Netpbm, PNG and
// TGA. A file Wuffs refuses exits 1 with its reason on stderr.

#include "wuffs/wuffs-image.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <image file>\n", argv[0]);
        return 2;
    }
    FILE * f = fopen(argv[1], "rb");
    if (!f) {
        perror(argv[1]);
        return 2;
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (len < 0) {
        fclose(f);
        return 2;
    }
    unsigned char * buf = malloc(len > 0 ? (size_t) len : 1);
    size_t got = fread(buf, 1, (size_t) len, f);
    fclose(f);
    if (got != (size_t) len) {
        fprintf(stderr, "%s: short read\n", argv[1]);
        return 2;
    }
    int nx = 0, ny = 0;
    unsigned char * rgb = wuffs_image_load_rgb_from_memory(buf, (size_t) len, &nx, &ny);
    free(buf);
    if (!rgb) {
        fprintf(stderr, "%s: wuffs refused the file\n", argv[1]);
        return 1;
    }
    printf("P6\n%d %d\n255\n", nx, ny);
    fwrite(rgb, 1, (size_t) nx * (size_t) ny * 3, stdout);
    wuffs_image_free(rgb);
    return 0;
}
