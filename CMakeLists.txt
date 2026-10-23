cmake_minimum_required(VERSION 3.16)
project(ImageStitching LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Compiler warnings and optimization
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -O3)
endif()

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/src/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/src/2-keypoint-detection
    ${CMAKE_CURRENT_SOURCE_DIR}/src/5-homography-estimation
)

# Core Stage 5 Homography library
add_library(stage5_homography STATIC
    src/5-homography-estimation/V0-homography-algorithm.cpp
    src/5-homography-estimation/V0-homography-controller.cpp
    src/5-homography-estimation/V0-homography-config.cpp
)

# Test executable for Stage 5
add_executable(test_stage5
    tests/test_stage5.cpp
)
target_link_libraries(test_stage5 PRIVATE stage5_homography)

# Main pipeline executable
add_executable(image_stitching_app
    src/main.cpp
)
target_link_libraries(image_stitching_app PRIVATE stage5_homography)

