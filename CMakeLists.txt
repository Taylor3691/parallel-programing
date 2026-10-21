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
    ${CMAKE_CURRENT_SOURCE_DIR}/src/3-description
)

# Core Stage 3 BRIEF library
add_library(stage3_brief STATIC
    src/3-description/V0-BRIEF-algorithm.cpp
    src/3-description/V0-BRIEF-controller.cpp
    src/3-description/V0-BRIEF-config.cpp
)

# Test executable for Stage 3
add_executable(test_stage3
    tests/test_stage3.cpp
)
target_link_libraries(test_stage3 PRIVATE stage3_brief)

# Main pipeline executable
add_executable(image_stitching_app
    src/main.cpp
)
target_link_libraries(image_stitching_app PRIVATE stage3_brief)
