# Cấu hình phiên bản
cmake_minimum_required(VERSION 3.16)
project(ImageStitching LANGUAGES CXX)

# Cấu hình chuẩn C++
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Tối ưu hóa hiệu năng biên dịch
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build" FORCE)
endif()

if(MSVC)
    add_compile_options(/O2 /W3)
else()
    add_compile_options(-O3 -Wall)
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
    ${CMAKE_CURRENT_SOURCE_DIR}/src/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/base
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/src/1-preprocessing
    ${CMAKE_CURRENT_SOURCE_DIR}/src/2-keypoint-detection
)

# Thư viện core xử lý ảnh dùng chung
add_library(image_base STATIC
    src/base/image.cpp
)
if(OpenCV_FOUND)
    target_link_libraries(image_base PUBLIC ${OpenCV_LIBS})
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

# Stage 1: Preprocessing
add_library(stage1_preprocessing STATIC
    src/1-preprocessing/V0-data.cpp
    src/1-preprocessing/V0-grayscale.cpp
    src/1-preprocessing/V0-bluring.cpp
    src/1-preprocessing/V0-preprocessing-controller.cpp
)
target_link_libraries(stage1_preprocessing PUBLIC image_base)

# Executable demo Stage 1 (demo 1 ảnh và demo toàn bộ ảnh kèm đo thời gian)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/demo_stage1.cpp")
    add_executable(demo_stage1
        tests/demo_stage1.cpp
    )
    target_link_libraries(demo_stage1 PRIVATE stage1_preprocessing)
endif()
