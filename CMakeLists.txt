cmake_minimum_required(VERSION 3.16)
project(ImageStitching LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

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
    ${CMAKE_CURRENT_SOURCE_DIR}/src/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/base
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/src/1-preprocessing
    ${CMAKE_CURRENT_SOURCE_DIR}/src/2-keypoint-detection
)

# Thư viện core xử lý ảnh dùng chung
add_library(image_base STATIC
    src/base/image.cpp
    src/1-preprocessing/stb_impl.cpp
)
if(OpenCV_FOUND)
    target_link_libraries(image_base PUBLIC ${OpenCV_LIBS})
endif()

# File thực thi test đọc ảnh cơ bản
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_image.cpp")
    add_executable(test_image
        test_image.cpp
    )
    target_link_libraries(test_image PRIVATE image_base)
endif()

# Stage 2 Harris library
add_library(stage2_harris STATIC
    src/2-keypoint-detection/V0-harris.cpp
)
target_link_libraries(stage2_harris PUBLIC image_base)

# Test executable cho Stage 2
add_executable(test_stage2
    tests/test_stage2.cpp
    src/utils/image_io.cpp
)
target_link_libraries(test_stage2 PRIVATE stage2_harris image_base)

# Main pipeline executable
add_executable(image_stitching_app
    src/main.cpp
)
target_link_libraries(image_stitching_app PRIVATE stage2_harris image_base)

