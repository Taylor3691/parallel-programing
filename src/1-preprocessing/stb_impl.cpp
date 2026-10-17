// Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
// stb I/O only. Upstream commit/license: ../third_party/stb/README.md.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_SIMD
#include "../third_party/stb/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../third_party/stb/stb_image_write.h"

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
