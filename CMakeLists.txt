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
    ${CMAKE_CURRENT_SOURCE_DIR}/src/base
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/src/2-keypoint-detection
)

# Core Stage 2 library
add_library(stage2_harris STATIC
    src/2-keypoint-detection/V0-harris.cpp
    src/base/image.cpp
)

# Test executable for Stage 2
add_executable(test_stage2
    tests/test_stage2.cpp
    src/utils/image_io.cpp
)
target_link_libraries(test_stage2 PRIVATE stage2_harris)

# Main pipeline executable
add_executable(image_stitching_app
    src/main.cpp
)
target_link_libraries(image_stitching_app PRIVATE stage2_harris)
cmake_minimum_required(VERSION 3.18)
project(panorama LANGUAGES CXX)
option(DOG_WITH_CUDA "Build Stage 2 V1 CUDA (T4)" OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_library(dog
    src/2-keypoint-detection/dog_common.cpp
    src/2-keypoint-detection/V0-dog.cpp)
target_include_directories(dog PUBLIC src)
target_compile_options(dog PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-ffp-contract=off>)
if(DOG_WITH_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_sources(dog PRIVATE src/2-keypoint-detection/V1-dog.cu)
    target_compile_definitions(dog PUBLIC DOG_WITH_CUDA)
    target_link_libraries(dog PUBLIC CUDA::cudart)
    set_target_properties(dog PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES 75)
    target_compile_options(dog PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
endif()
add_executable(stage2_dog tools/run_stage2.cpp)
target_link_libraries(stage2_dog PRIVATE dog)
include(CTest)
if(BUILD_TESTING)
    add_executable(test_dog tests/test_dog.cpp)
    target_link_libraries(test_dog PRIVATE dog)
    add_test(NAME dog_v0 COMMAND test_dog)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME dog_cli COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stage2_cli.py $<TARGET_FILE:stage2_dog>)
    endif()
    if(DOG_WITH_CUDA)
        add_test(NAME dog_v1 COMMAND test_dog --cuda)
    endif()
endif()
