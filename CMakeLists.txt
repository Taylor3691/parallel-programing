cmake_minimum_required(VERSION 3.16)
project(ImageStitching LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Compiler warnings
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -O3)
endif()

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/src/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/src/2-keypoint-detection
)

# Core Stage 2 library
add_library(stage2_harris STATIC
    src/2-keypoint-detection/V0-harris.cpp
)

# Test executable for Stage 2 (pending dataset & test suite finalization)
# add_executable(test_stage2
#     tests/test_stage2.cpp
# )
# target_link_libraries(test_stage2 PRIVATE stage2_harris)

# Main pipeline executable
add_executable(image_stitching_app
    src/main.cpp
)
target_link_libraries(image_stitching_app PRIVATE stage2_harris)
