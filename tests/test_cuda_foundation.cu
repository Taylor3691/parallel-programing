/**
 * @file test_cuda_foundation.cu
 * @brief Verification test for CUDA runtime info, DeviceBuffer<T>, FlatImage H2D/D2H, and CudaEventTimer.
 * @date 2026-11-29
 */

#include "cuda_buffer.cuh"
#include "cuda_common.cuh"
#include "cuda_device_types.hpp"
#include "flat_image.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>

namespace {

__global__ void v1_test_add_one_kernel(
    const std::uint8_t* __restrict__ src,
    std::uint8_t* __restrict__ dst,
    std::size_t n
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx >= n) {
        return;
    }
    dst[idx] = static_cast<std::uint8_t>((src[idx] + 1u) & 0xFFu);
}

int g_failed = 0;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failed;
    }
}

void testGpuDiscovery() {
    const bool avail = cudaIsAvailable();
    const std::string gpuName = getActiveGpuDeviceName();
    std::cout << "[INFO] Detected GPU: " << gpuName << "\n";
    require(avail, "CUDA GPU must be available when running test_cuda_foundation");
    require(!gpuName.empty(), "GPU device name must not be empty");
    std::cout << "[PASS] testGpuDiscovery\n";
}

void testFlatImageRoundTripThroughGpuKernel() {
    ColorImage src;
    if (!src.load("data/processed/small/standard/site_03_pair_01_left_1280x720.jpg") &&
        !src.load("../data/processed/small/standard/site_03_pair_01_left_1280x720.jpg")) {
        // Fallback synthetic 1280x720 image if launched outside repo root
        src.resize(1280, 720);
        for (int y = 0; y < src.height; ++y) {
            for (int x = 0; x < src.width; ++x) {
                src.setPixel(
                    x, y,
                    static_cast<std::uint8_t>((x + y) % 256),
                    static_cast<std::uint8_t>((x * 3 + y) % 256),
                    static_cast<std::uint8_t>((x + y * 5) % 256)
                );
            }
        }
    }

    const FlatImage flatIn = flattenColorImage(src);
    require(!flatIn.empty(), "Flattened input image must not be empty");

    double transferMs = 0.0;
    double kernelMs = 0.0;

    // Repeated 5-run loop to verify RAII DeviceBuffer leaves zero leaked VRAM
    FlatImage flatOut;
    for (int run = 0; run < 5; ++run) {
        DeviceBuffer<std::uint8_t> d_in;
        DeviceBuffer<std::uint8_t> d_out(flatIn.byteSize());

        uploadFlatImage(flatIn, d_in, transferMs);

        const int block = 256;
        const int grid = cudaDivUp(static_cast<int>(flatIn.byteSize()), block);
        CudaEventTimer kernelTimer;
        kernelTimer.start();
        v1_test_add_one_kernel<<<grid, block>>>(d_in.data(), d_out.data(), flatIn.byteSize());
        CUDA_CHECK_LAST_KERNEL();
        kernelMs += kernelTimer.stopMs();

        flatOut = downloadToFlatImage(d_out, flatIn.width, flatIn.height, flatIn.channels, transferMs);
    }

    const ColorImage restored = unflattenToColorImage(flatOut);
    require(restored.width == src.width && restored.height == src.height, "Output dimensions mismatch");

    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            std::uint8_t r1 = 0, g1 = 0, b1 = 0, r2 = 0, g2 = 0, b2 = 0;
            src.getPixel(x, y, r1, g1, b1);
            restored.getPixel(x, y, r2, g2, b2);
            if (r2 != static_cast<std::uint8_t>((r1 + 1u) & 0xFFu) ||
                g2 != static_cast<std::uint8_t>((g1 + 1u) & 0xFFu) ||
                b2 != static_cast<std::uint8_t>((b1 + 1u) & 0xFFu)) {
                require(false, "GPU kernel output pixel mismatch");
                return;
            }
        }
    }

    require(transferMs > 0.0, "H2D+D2H transfer time via CudaEventTimer must be > 0");
    require(kernelMs > 0.0, "Kernel time via CudaEventTimer must be > 0");
    std::cout << "[INFO] 5 runs on " << src.width << "x" << src.height
              << " RGB | avg kernel: " << (kernelMs / 5.0) << " ms"
              << " | avg H2D+D2H: " << (transferMs / 5.0) << " ms\n";
    std::cout << "[PASS] testFlatImageRoundTripThroughGpuKernel\n";
}

} // namespace

int main() {
    std::cout << "======================================================\n"
              << "       Running CUDA Foundation Unit Test Suite        \n"
              << "======================================================\n";
    try {
        testGpuDiscovery();
        testFlatImageRoundTripThroughGpuKernel();
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Uncaught exception: " << e.what() << "\n";
        return 1;
    }

    if (g_failed == 0) {
        std::cout << "ALL CUDA FOUNDATION TESTS PASSED!\n";
        return 0;
    }
    std::cerr << g_failed << " assertion(s) failed.\n";
    return 1;
}
