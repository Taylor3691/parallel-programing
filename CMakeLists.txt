# Cấu hình phiên bản
cmake_minimum_required(VERSION 3.16)
project(ImageStitching LANGUAGES CXX)

# Cấu hình chuẩn C++
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Tối ưu hóa hiệu năng biên dịch (tách riêng theo ngôn ngữ CXX / CUDA để tương thích MSVC + nvcc)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build" FORCE)
endif()

if(MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/O2>
        $<$<COMPILE_LANGUAGE:CXX>:/W3>
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    )
else()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-O3>
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    )
endif()

# Tự động phát hiện CUDA Toolkit (nvcc):
# - Có nvcc (Windows MSVC + CUDA 12.6 trên RTX 4050 hoặc Google Colab GPU): bật HAVE_CUDA=1
# - Không có nvcc (build local CPU-only): đặt HAVE_CUDA=0, vẫn build đầy đủ V0 bình thường
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    )
    if(MSVC)
        add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    endif()
    add_compile_definitions(HAVE_CUDA=1)
    message(STATUS "CUDA found: ${CMAKE_CUDA_COMPILER} (architectures: ${CMAKE_CUDA_ARCHITECTURES})")
else()
    add_compile_definitions(HAVE_CUDA=0)
    message(STATUS "CUDA compiler (nvcc) not found. Building CPU-only targets (V0).")
endif()

# Tự động tìm OpenCV nếu môi trường có sẵn (như trên Colab)
find_package(OpenCV QUIET)
if(OpenCV_FOUND)
    message(STATUS "OpenCV found: ${OpenCV_VERSION}")
    include_directories(${OpenCV_INCLUDE_DIRS})
else()
    message(STATUS "OpenCV not found. Using local fallback (stb_image).")
endif()

# Thư mục include header
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/base
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/src/pipeline
    ${CMAKE_CURRENT_SOURCE_DIR}/src/benchmark
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/src/1-preprocessing
    ${CMAKE_CURRENT_SOURCE_DIR}/src/2-keypoint-detection
    ${CMAKE_CURRENT_SOURCE_DIR}/src/3-description
    ${CMAKE_CURRENT_SOURCE_DIR}/src/4-matching
    ${CMAKE_CURRENT_SOURCE_DIR}/src/5-homography-estimation
    ${CMAKE_CURRENT_SOURCE_DIR}/src/6-warping-blending
)

# Thư viện hạ tầng CUDA (tự chuyển sang stub khi build CPU-only)
if(CMAKE_CUDA_COMPILER)
    add_library(cuda_foundation STATIC
        src/cuda/cuda_runtime_info.cu
    )
else()
    add_library(cuda_foundation STATIC
        src/cuda/cuda_runtime_info_stub.cpp
    )
endif()

# Thư viện core xử lý ảnh dùng chung
add_library(image_base STATIC
    src/base/image.cpp
    src/base/flat_image.cpp
)
target_link_libraries(image_base PUBLIC cuda_foundation)
if(OpenCV_FOUND)
    target_link_libraries(image_base PUBLIC ${OpenCV_LIBS})
endif()

# File thực thi test làm phẳng mảng 2D <-> 1D cho GPU
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_flat_image.cpp")
    add_executable(test_flat_image
        tests/test_flat_image.cpp
    )
    target_link_libraries(test_flat_image PRIVATE image_base)
endif()

# File thực thi test hạ tầng CUDA (chỉ biên dịch khi có nvcc)
if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_foundation.cu")
    add_executable(test_cuda_foundation
        tests/test_cuda_foundation.cu
    )
    target_link_libraries(test_cuda_foundation PRIVATE image_base cuda_foundation)
endif()

# File thực thi test đọc ảnh cơ bản
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_image.cpp")
    add_executable(test_image
        tests/test_image.cpp
    )
    target_link_libraries(test_image PRIVATE image_base)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_image.cpp")
    add_executable(test_image
        test_image.cpp
    )
    target_link_libraries(test_image PRIVATE image_base)
endif()

# Stage 1: Preprocessing (V0 + optional V1 CUDA)
set(STAGE1_SOURCES
    src/1-preprocessing/V0-data.cpp
    src/1-preprocessing/V0-grayscale.cpp
    src/1-preprocessing/V0-bluring.cpp
    src/1-preprocessing/V0-preprocessing-controller.cpp
)
if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/1-preprocessing/V1-preprocessing.cu")
    list(APPEND STAGE1_SOURCES src/1-preprocessing/V1-preprocessing.cu)
endif()
add_library(stage1_preprocessing STATIC ${STAGE1_SOURCES})
target_link_libraries(stage1_preprocessing PUBLIC image_base)

# Executable demo Stage 1
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/demo_stage1.cpp")
    add_executable(demo_stage1
        tests/demo_stage1.cpp
    )
    target_link_libraries(demo_stage1 PRIVATE stage1_preprocessing)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage1/test_stage1.cpp")
    add_executable(test_stage1
        tests/stage1/test_stage1.cpp
    )
    target_link_libraries(test_stage1 PRIVATE stage1_preprocessing)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stage1.cpp")
    add_executable(test_stage1
        tests/test_stage1.cpp
    )
    target_link_libraries(test_stage1 PRIVATE stage1_preprocessing)
endif()

if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage1/test_v1_stage1.cpp")
    add_executable(test_v1_stage1
        tests/stage1/test_v1_stage1.cpp
    )
    target_link_libraries(test_v1_stage1 PRIVATE stage1_preprocessing cuda_foundation)
endif()

# Stage 2: Keypoint Detection (FAST V0 + optional V1 CUDA)
set(STAGE2_SOURCES
    src/2-keypoint-detection/V0-data.cpp
    src/2-keypoint-detection/V0-FAST-algorithm.cpp
    src/2-keypoint-detection/V0-FAST-controller.cpp
)
if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/2-keypoint-detection/V1-FAST.cu")
    list(APPEND STAGE2_SOURCES src/2-keypoint-detection/V1-FAST.cu)
endif()
add_library(stage2_keypoint_detection STATIC ${STAGE2_SOURCES})
target_link_libraries(stage2_keypoint_detection PUBLIC stage1_preprocessing)

# Executable demo Stage 2 (FAST)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/demo_stage2.cpp")
    add_executable(demo_stage2
        tests/demo_stage2.cpp
    )
    target_link_libraries(demo_stage2 PRIVATE stage2_keypoint_detection)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage2/test_stage2.cpp")
    add_executable(test_stage2
        tests/stage2/test_stage2.cpp
    )
    target_link_libraries(test_stage2 PRIVATE stage2_keypoint_detection)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stage2.cpp")
    add_executable(test_stage2
        tests/test_stage2.cpp
    )
    target_link_libraries(test_stage2 PRIVATE stage2_keypoint_detection)
endif()

if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage2/test_v1_stage2.cpp")
    add_executable(test_v1_stage2
        tests/stage2/test_v1_stage2.cpp
    )
    target_link_libraries(test_v1_stage2 PRIVATE stage2_keypoint_detection cuda_foundation)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage2/bench_v0_v1_stage2.cpp")
    add_executable(bench_stage2_v0_v1
        tests/stage2/bench_v0_v1_stage2.cpp
    )
    target_link_libraries(bench_stage2_v0_v1 PRIVATE stage2_keypoint_detection cuda_foundation)
endif()

# Stage 3: Feature Description (BRIEF V0 + optional V1 CUDA)
set(STAGE3_SOURCES
    src/3-description/V0-BRIEF-algorithm.cpp
    src/3-description/V0-BRIEF-config.cpp
    src/3-description/V0-BRIEF-controller.cpp
)
if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/3-description/V1-BRIEF.cu")
    list(APPEND STAGE3_SOURCES src/3-description/V1-BRIEF.cu)
endif()
add_library(stage3_description STATIC ${STAGE3_SOURCES})
target_link_libraries(stage3_description PUBLIC stage2_keypoint_detection)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage3/test_stage3.cpp")
    add_executable(test_stage3
        tests/stage3/test_stage3.cpp
    )
    target_link_libraries(test_stage3 PRIVATE stage3_description)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stage3.cpp")
    add_executable(test_stage3
        tests/test_stage3.cpp
    )
    target_link_libraries(test_stage3 PRIVATE stage3_description)
endif()

if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage3/test_v1_stage3.cpp")
    add_executable(test_v1_stage3
        tests/stage3/test_v1_stage3.cpp
    )
    target_link_libraries(test_v1_stage3 PRIVATE stage3_description cuda_foundation)
endif()

# Stage 4: Feature Matching (Brute-Force Hamming V0)
set(STAGE4_SOURCES
    src/4-matching/V0-data.cpp
    src/4-matching/V0-hamming-distance.cpp
    src/4-matching/V0-bruteforce.cpp
    src/4-matching/V0-matching-controller.cpp
)
if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/4-matching/V1-matching.cu")
    list(APPEND STAGE4_SOURCES src/4-matching/V1-matching.cu)
endif()
add_library(stage4_matching STATIC ${STAGE4_SOURCES})
target_link_libraries(stage4_matching PUBLIC stage3_description)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage4/test_stage4.cpp")
    add_executable(test_stage4
        tests/stage4/test_stage4.cpp
    )
    target_link_libraries(test_stage4 PRIVATE stage4_matching)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stage4.cpp")
    add_executable(test_stage4
        tests/test_stage4.cpp
    )
    target_link_libraries(test_stage4 PRIVATE stage4_matching)
endif()

if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage4/test_v1_stage4.cpp")
    add_executable(test_v1_stage4
        tests/stage4/test_v1_stage4.cpp
    )
    target_link_libraries(test_v1_stage4 PRIVATE stage4_matching cuda_foundation)
endif()

# Executable demo Stage 4 (Matching)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage4/demo_stage4.cpp")
    add_executable(demo_stage4
        tests/stage4/demo_stage4.cpp
    )
    target_link_libraries(demo_stage4 PRIVATE stage4_matching)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/demo_stage4.cpp")
    add_executable(demo_stage4
        tests/demo_stage4.cpp
    )
    target_link_libraries(demo_stage4 PRIVATE stage4_matching)
endif()

# Stage 5: Homography Estimation (RANSAC V0 + optional V1 CUDA)
set(STAGE5_SOURCES
    src/5-homography-estimation/V0-data.cpp
    src/5-homography-estimation/V0-homography-algorithm.cpp
    src/5-homography-estimation/V0-homography-config.cpp
    src/5-homography-estimation/V0-homography-controller.cpp
)
if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/5-homography-estimation/V1-homography.cu")
    list(APPEND STAGE5_SOURCES src/5-homography-estimation/V1-homography.cu)
endif()
add_library(stage5_homography STATIC ${STAGE5_SOURCES})
target_link_libraries(stage5_homography PUBLIC stage4_matching)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stage5.cpp")
    add_executable(test_stage5
        tests/test_stage5.cpp
    )
    target_link_libraries(test_stage5 PRIVATE stage5_homography)
endif()

if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage5/test_v1_stage5.cpp")
    add_executable(test_v1_stage5
        tests/stage5/test_v1_stage5.cpp
    )
    target_link_libraries(test_v1_stage5 PRIVATE stage5_homography cuda_foundation)
endif()

# Stage 6: Warping và feather blending V0
set(STAGE6_SOURCES
    src/6-warping-blending/V0-data.cpp
    src/6-warping-blending/V0-warping.cpp
    src/6-warping-blending/V0-blending.cpp
    src/6-warping-blending/V0-warping-blending-controller.cpp
)
if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/6-warping-blending/V1-warping-blending.cu")
    list(APPEND STAGE6_SOURCES src/6-warping-blending/V1-warping-blending.cu)
    # Bit-exactness vs V0: nvcc would otherwise fuse a*b+c into FMA, which the CPU code does not do.
    set_source_files_properties(src/6-warping-blending/V1-warping-blending.cu
        PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
endif()
add_library(stage6_warping_blending STATIC ${STAGE6_SOURCES})
target_link_libraries(stage6_warping_blending PUBLIC stage5_homography)

if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage6/test_v1_stage6.cpp")
    add_executable(test_v1_stage6
        tests/stage6/test_v1_stage6.cpp
    )
    target_link_libraries(test_v1_stage6 PRIVATE stage6_warping_blending cuda_foundation)
endif()

# ==============================================================================
# V2 Pipeline Library (Device-Resident VRAM + Pinned Memory + 2 Streams)
# ==============================================================================
if(CMAKE_CUDA_COMPILER)
    add_library(v2_pipeline_cuda STATIC
        src/pipeline/v2_stages_1to5.cu
        src/6-warping-blending/V2-warping-blending.cu
        src/pipeline/v2_pipeline_runner.cu
    )
    # Bit-exactness vs V0/V1 for Stage 6 only (do not disable FMA in Stages 1-5)
    set_source_files_properties(src/6-warping-blending/V2-warping-blending.cu
        PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
    target_link_libraries(v2_pipeline_cuda PUBLIC
        stage6_warping_blending
        stage5_homography
        stage4_matching
        stage3_description
        stage2_keypoint_detection
        stage1_preprocessing
        image_base
    )
else()
    add_library(v2_pipeline_cuda STATIC
        src/pipeline/v2_pipeline_runner_stub.cpp
    )
    target_link_libraries(v2_pipeline_cuda PUBLIC
        stage6_warping_blending
        stage5_homography
        stage4_matching
        stage3_description
        stage2_keypoint_detection
        stage1_preprocessing
        image_base
    )
endif()

# ==============================================================================
# V3 Pipeline Library (Memory Hierarchy & Kernel Fusion Optimizations)
# ==============================================================================
if(CMAKE_CUDA_COMPILER)
    add_library(v3_pipeline_cuda STATIC
        src/1-preprocessing/V3-preprocessing.cu
        src/3-description/V3-BRIEF.cu
        src/4-matching/V3-matching.cu
        src/6-warping-blending/V3-warping-blending.cu
        src/pipeline/v3_pipeline_runner.cu
    )
    # Bit-exactness vs V0/V1/V2: no FMA contraction in Stage 6 only (same flag as V1/V2).
    set_source_files_properties(src/6-warping-blending/V3-warping-blending.cu
        PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
    target_link_libraries(v3_pipeline_cuda PUBLIC v2_pipeline_cuda)
else()
    add_library(v3_pipeline_cuda STATIC
        src/pipeline/v3_pipeline_runner_stub.cpp
    )
    target_link_libraries(v3_pipeline_cuda PUBLIC v2_pipeline_cuda)
endif()

if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage1/test_v3_stage1.cpp")
    add_executable(test_v3_stage1 tests/stage1/test_v3_stage1.cpp)
    target_link_libraries(test_v3_stage1 PRIVATE v3_pipeline_cuda cuda_foundation)
endif()
if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage3/test_v3_stage3.cpp")
    add_executable(test_v3_stage3 tests/stage3/test_v3_stage3.cpp)
    target_link_libraries(test_v3_stage3 PRIVATE v3_pipeline_cuda cuda_foundation)
endif()
if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage4/test_v3_stage4.cpp")
    add_executable(test_v3_stage4 tests/stage4/test_v3_stage4.cpp)
    target_link_libraries(test_v3_stage4 PRIVATE v3_pipeline_cuda stage4_matching cuda_foundation)
endif()
if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage6/test_v3_stage6.cpp")
    add_executable(test_v3_stage6 tests/stage6/test_v3_stage6.cpp)
    target_link_libraries(test_v3_stage6 PRIVATE v3_pipeline_cuda stage6_warping_blending cuda_foundation)
endif()

# ==============================================================================
# V4 Pipeline Library (Algorithmic Optimization: Stage 2 SMEM + Scan Radix Sort)
# ==============================================================================
if(CMAKE_CUDA_COMPILER)
    add_library(v4_pipeline_cuda STATIC
        src/2-keypoint-detection/V4-FAST.cu
        src/pipeline/v4_pipeline_runner.cu
    )
    target_link_libraries(v4_pipeline_cuda PUBLIC v3_pipeline_cuda)
else()
    add_library(v4_pipeline_cuda STATIC
        src/pipeline/v4_pipeline_runner_stub.cpp
    )
    target_link_libraries(v4_pipeline_cuda PUBLIC v3_pipeline_cuda)
endif()

if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_v4_pipeline.cpp")
    add_executable(test_v4_pipeline
        tests/test_v4_pipeline.cpp
        src/pipeline/v0_pipeline_runner.cpp
        src/pipeline/v1_pipeline_runner.cpp
    )
    target_link_libraries(test_v4_pipeline PRIVATE
        v4_pipeline_cuda
        v3_pipeline_cuda
        v2_pipeline_cuda
        stage6_warping_blending
        stage5_homography
        stage4_matching
        stage3_description
        stage2_keypoint_detection
        stage1_preprocessing
        image_base
    )
endif()

# ==============================================================================
# Unified CLI & Benchmark Executable: stitch
# ==============================================================================
add_executable(stitch
    src/main.cpp
    src/pipeline/v0_pipeline_runner.cpp
    src/pipeline/v1_pipeline_runner.cpp
    src/benchmark/benchmark_harness.cpp
)
target_link_libraries(stitch PRIVATE
    v4_pipeline_cuda
    v3_pipeline_cuda
    v2_pipeline_cuda
    stage6_warping_blending
    stage5_homography
    stage4_matching
    stage3_description
    stage2_keypoint_detection
    stage1_preprocessing
    image_base
)
add_custom_command(TARGET stitch POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:stitch>
        ${CMAKE_CURRENT_SOURCE_DIR}/stitch${CMAKE_EXECUTABLE_SUFFIX}
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_benchmark.cpp")
    add_executable(test_benchmark
        tests/test_benchmark.cpp
        src/pipeline/v0_pipeline_runner.cpp
        src/pipeline/v1_pipeline_runner.cpp
        src/benchmark/benchmark_harness.cpp
    )
    target_link_libraries(test_benchmark PRIVATE
        v4_pipeline_cuda
        v3_pipeline_cuda
        v2_pipeline_cuda
        stage6_warping_blending
        stage5_homography
        stage4_matching
        stage3_description
        stage2_keypoint_detection
        stage1_preprocessing
        image_base
    )
endif()

if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_v2_pipeline.cpp")
    add_executable(test_v2_pipeline
        tests/test_v2_pipeline.cpp
        src/pipeline/v0_pipeline_runner.cpp
        src/pipeline/v1_pipeline_runner.cpp
    )
    target_link_libraries(test_v2_pipeline PRIVATE
        v2_pipeline_cuda
        stage6_warping_blending
        stage5_homography
        stage4_matching
        stage3_description
        stage2_keypoint_detection
        stage1_preprocessing
        image_base
    )
endif()

if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_v3_pipeline.cpp")
    add_executable(test_v3_pipeline
        tests/test_v3_pipeline.cpp
        src/pipeline/v0_pipeline_runner.cpp
        src/pipeline/v1_pipeline_runner.cpp
    )
    target_link_libraries(test_v3_pipeline PRIVATE
        v3_pipeline_cuda
        v2_pipeline_cuda
        stage6_warping_blending
        stage5_homography
        stage4_matching
        stage3_description
        stage2_keypoint_detection
        stage1_preprocessing
        image_base
    )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/demo_stage6.cpp")
    add_executable(demo_stage6 tests/demo_stage6.cpp)
    target_link_libraries(demo_stage6 PRIVATE stage6_warping_blending)
endif()

# Bộ kiểm thử cũ được giữ nguyên source và target.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stage6.cpp")
    add_executable(test_stage6 tests/test_stage6.cpp)
    target_link_libraries(test_stage6 PRIVATE stage6_warping_blending)
endif()

# Bộ kiểm thử riêng theo master test plan Stage 5 và Stage 6.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage5/test_stage5_master.cpp")
    add_executable(test_stage5_master tests/stage5/test_stage5_master.cpp)
    target_link_libraries(test_stage5_master PRIVATE stage5_homography)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stage6/test_stage6_master.cpp")
    add_executable(test_stage6_master tests/stage6/test_stage6_master.cpp)
    target_link_libraries(test_stage6_master PRIVATE stage6_warping_blending)
endif()

if(TARGET test_stage5_master OR TARGET test_stage6_master)
    enable_testing()
    if(TARGET test_stage5_master)
        foreach(case_id RANGE 1 16)
            add_test(NAME stage5_master_${case_id}
                COMMAND test_stage5_master ${case_id} ${CMAKE_BINARY_DIR}/test-output/stage5/${case_id})
            set_tests_properties(stage5_master_${case_id} PROPERTIES TIMEOUT 30)
        endforeach()
    endif()

    if(TARGET test_stage6_master)
        foreach(case_id RANGE 1 13)
            add_test(NAME stage6_master_${case_id}
                COMMAND test_stage6_master ${case_id} ${CMAKE_BINARY_DIR}/test-output/stage6/${case_id})
            set_tests_properties(stage6_master_${case_id} PROPERTIES TIMEOUT 30)
        endforeach()
    endif()
endif()
