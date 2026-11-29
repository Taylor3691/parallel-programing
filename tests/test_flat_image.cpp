/**
 * @file test_flat_image.cpp
 * @brief Unit tests for 2D <-> 1D flat array conversion and CUDA-style linear index mapping.
 * @date 2026-11-29
 */

#include "flat_image.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failed;
    }
}

void testColorRgbRoundTripAndCudaIndexing() {
    const int W = 19;
    const int H = 11;
    ColorImage src(W, H);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            src.setPixel(
                x, y,
                static_cast<std::uint8_t>((x * 7 + y * 3) % 256),
                static_cast<std::uint8_t>((x * 5 + y * 11) % 256),
                static_cast<std::uint8_t>((x * 13 + y * 2) % 256)
            );
        }
    }

    FlatImage flat = flattenColorImage(src);
    require(!flat.empty(), "Flat RGB must not be empty");
    require(flat.width == W && flat.height == H && flat.channels == 3, "Flat RGB metadata mismatch");
    require(flat.byteSize() == static_cast<std::size_t>(W * H * 3), "Flat RGB byteSize mismatch");

    // Simulate CUDA 2D Grid/Block indexing: blockDim=(4,4), gridDim=((W+3)/4, (H+3)/4)
    const int blockDimX = 4;
    const int blockDimY = 4;
    const int gridDimX = (W + blockDimX - 1) / blockDimX;
    const int gridDimY = (H + blockDimY - 1) / blockDimY;
    const std::uint8_t* d_ptr = flat.rawData();

    for (int by = 0; by < gridDimY; ++by) {
        for (int bx = 0; bx < gridDimX; ++bx) {
            for (int ty = 0; ty < blockDimY; ++ty) {
                for (int tx = 0; tx < blockDimX; ++tx) {
                    const int x = bx * blockDimX + tx;
                    const int y = by * blockDimY + ty;
                    if (x >= W || y >= H) continue;

                    const std::size_t rgbIdx = (static_cast<std::size_t>(y) * W + x) * 3;
                    std::uint8_t r = 0, g = 0, b = 0;
                    src.getPixel(x, y, r, g, b);
                    require(d_ptr[rgbIdx + 0] == r && d_ptr[rgbIdx + 1] == g && d_ptr[rgbIdx + 2] == b,
                            "CUDA 2D index mapping mismatch for ColorImage");
                    require(flat.linearIndex(x, y, 2) == rgbIdx + 2, "linearIndex mismatch for RGB");
                }
            }
        }
    }

    ColorImage restored = unflattenToColorImage(flat);
    require(restored.width == W && restored.height == H, "Restored ColorImage dimensions mismatch");
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            std::uint8_t r1 = 0, g1 = 0, b1 = 0, r2 = 0, g2 = 0, b2 = 0;
            src.getPixel(x, y, r1, g1, b1);
            restored.getPixel(x, y, r2, g2, b2);
            require(r1 == r2 && g1 == g2 && b1 == b2, "Round-trip ColorImage pixel mismatch");
        }
    }
    std::cout << "[PASS] testColorRgbRoundTripAndCudaIndexing\n";
}

void testColorRgbaAlignment() {
    const int W = 8;
    const int H = 5;
    ColorImage src(W, H, 12, 34, 56);
    src.setPixel(3, 2, 200, 150, 100);

    FlatImage rgba = flattenColorImageToRGBA(src, 255);
    require(rgba.channels == 4 && rgba.byteSize() == static_cast<std::size_t>(W * H * 4),
            "RGBA flat buffer size mismatch");
    const std::size_t idx = rgba.linearIndex(3, 2, 0);
    require(rgba.data[idx + 0] == 200 && rgba.data[idx + 1] == 150 &&
            rgba.data[idx + 2] == 100 && rgba.data[idx + 3] == 255,
            "RGBA pixel values mismatch");

    ColorImage restored = unflattenToColorImage(rgba);
    std::uint8_t r = 0, g = 0, b = 0;
    restored.getPixel(3, 2, r, g, b);
    require(r == 200 && g == 150 && b == 100, "RGBA -> ColorImage unflatten mismatch");
    std::cout << "[PASS] testColorRgbaAlignment\n";
}

void testGrayRoundTripAnd1DGrid() {
    const int W = 17;
    const int H = 9;
    GrayImage src(W, H);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            src.setPixel(x, y, static_cast<std::uint8_t>((y * W + x) % 256));
        }
    }

    FlatImage flat = flattenGrayImage(src);
    require(flat.channels == 1 && flat.byteSize() == static_cast<std::size_t>(W * H),
            "Flat gray byteSize mismatch");

    // Simulate CUDA 1D Grid/Block indexing: idx = blockIdx.x * blockDim.x + threadIdx.x
    const int total = W * H;
    const int blockDimX = 32;
    const int gridDimX = (total + blockDimX - 1) / blockDimX;
    for (int bx = 0; bx < gridDimX; ++bx) {
        for (int tx = 0; tx < blockDimX; ++tx) {
            const int idx = bx * blockDimX + tx;
            if (idx >= total) continue;
            const int y = idx / W;
            const int x = idx % W;
            require(flat.rawData()[idx] == src.at(x, y), "CUDA 1D index mapping mismatch for GrayImage");
        }
    }

    GrayImage restored = unflattenToGrayImage(flat);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            require(restored.at(x, y) == src.at(x, y), "Round-trip GrayImage mismatch");
        }
    }
    std::cout << "[PASS] testGrayRoundTripAnd1DGrid\n";
}

void testFloatAndIntMaps() {
    std::vector<std::vector<float>> scores = {
        {1.5f, 2.5f, 3.5f},
        {4.5f, 5.5f, 6.5f}
    };
    FlatFloatMap fflat = flattenFloat2D(scores);
    require(fflat.width == 3 && fflat.height == 2 && fflat.byteSize() == 6 * sizeof(float),
            "FlatFloatMap size mismatch");
    require(std::abs(fflat.rawData()[fflat.linearIndex(2, 1)] - 6.5f) < 1e-6f,
            "FlatFloatMap linearIndex value mismatch");
    auto frestored = unflattenFloat2D(fflat);
    require(frestored == scores, "FlatFloatMap round-trip mismatch");

    std::vector<std::vector<int>> dist = {
        {1, 2, 2, 1},
        {2, 4, 4, 2}
    };
    FlatIntMap iflat = flattenInt2D(dist);
    require(iflat.width == 4 && iflat.height == 2 && iflat.byteSize() == 8 * sizeof(int),
            "FlatIntMap size mismatch");
    require(iflat.rawData()[iflat.linearIndex(1, 1)] == 4, "FlatIntMap linearIndex value mismatch");
    auto irestored = unflattenInt2D(iflat);
    require(irestored == dist, "FlatIntMap round-trip mismatch");
    std::cout << "[PASS] testFloatAndIntMaps\n";
}

void testRealDatasetImageAndErrorHandling() {
    ColorImage img;
    if (img.load("data/processed/small/standard/site_03_pair_01_left_1280x720.jpg") ||
        img.load("../data/processed/small/standard/site_03_pair_01_left_1280x720.jpg")) {
        FlatImage flat = flattenColorImage(img);
        require(flat.width == 1280 && flat.height == 720 && flat.byteSize() == 1280ULL * 720ULL * 3ULL,
                "Real image flatten size mismatch");
        ColorImage back = unflattenToColorImage(flat);
        require(back.data == img.data, "Real image round-trip mismatch");
    }

    // Empty handling
    require(flattenColorImage(ColorImage()).empty(), "Empty ColorImage must produce empty FlatImage");
    require(flattenGrayImage(GrayImage()).empty(), "Empty GrayImage must produce empty FlatImage");

    // Malformed jagged 2D image must throw
    ColorImage bad(4, 3);
    bad.data[1].pop_back();
    bool threw = false;
    try {
        (void)flattenColorImage(bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "Malformed jagged ColorImage must throw std::invalid_argument");

    // Wrong channel conversion must throw
    bool threwCh = false;
    try {
        FlatImage f(4, 4, 3);
        (void)unflattenToGrayImage(f);
    } catch (const std::invalid_argument&) {
        threwCh = true;
    }
    require(threwCh, "3-channel FlatImage to GrayImage must throw std::invalid_argument");

    std::cout << "[PASS] testRealDatasetImageAndErrorHandling\n";
}

} // namespace

int main() {
    testColorRgbRoundTripAndCudaIndexing();
    testColorRgbaAlignment();
    testGrayRoundTripAnd1DGrid();
    testFloatAndIntMaps();
    testRealDatasetImageAndErrorHandling();

    if (g_failed == 0) {
        std::cout << "ALL FLAT IMAGE TESTS PASSED!\n";
        return 0;
    }
    std::cerr << g_failed << " assertion(s) failed.\n";
    return 1;
}
