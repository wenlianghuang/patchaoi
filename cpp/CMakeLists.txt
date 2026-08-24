cmake_minimum_required(VERSION 3.20)
project(patchaoi LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MACOSX_RPATH ON)

# OpenCV via Homebrew keg, not a pinned Cellar revision.
if(NOT OpenCV_DIR)
    foreach(_hint
        /opt/homebrew/opt/opencv/lib/cmake/opencv5
        /opt/homebrew/opt/opencv/lib/cmake/opencv4
        /usr/local/opt/opencv/lib/cmake/opencv5
        /usr/local/opt/opencv/lib/cmake/opencv4)
        if(EXISTS "${_hint}")
            set(OpenCV_DIR "${_hint}")
            break()
        endif()
    endforeach()
endif()
find_package(OpenCV REQUIRED)

# ORT C++ headers: Homebrew. Shared library: project venv pip wheel
# (ABI matches the Python export/runtime path).
set(ONNXRUNTIME_INCLUDE "" CACHE PATH "ORT headers")
if(NOT ONNXRUNTIME_INCLUDE)
    foreach(_inc
        /opt/homebrew/include/onnxruntime
        /opt/homebrew/opt/onnxruntime/include/onnxruntime
        /usr/local/include/onnxruntime
        /usr/local/opt/onnxruntime/include/onnxruntime)
        if(EXISTS "${_inc}/onnxruntime_cxx_api.h")
            set(ONNXRUNTIME_INCLUDE "${_inc}")
            break()
        endif()
    endforeach()
endif()
if(NOT ONNXRUNTIME_INCLUDE OR NOT EXISTS "${ONNXRUNTIME_INCLUDE}/onnxruntime_cxx_api.h")
    message(FATAL_ERROR
        "ORT headers not found. Install with: brew install onnxruntime")
endif()

file(GLOB _ORT_DYLIBS
    "${CMAKE_CURRENT_SOURCE_DIR}/../.venv/lib/python3.*/site-packages/onnxruntime/capi/libonnxruntime.[0-9]*.dylib")
if(NOT _ORT_DYLIBS)
    message(FATAL_ERROR
        "pip onnxruntime dylib not found under .venv. Run:\n"
        "  python3 -m venv .venv && .venv/bin/python3 -m pip install -r requirements.txt")
endif()
list(SORT _ORT_DYLIBS)
list(GET _ORT_DYLIBS 0 ONNXRUNTIME_SRC)
message(STATUS "ONNX Runtime dylib: ${ONNXRUNTIME_SRC}")
message(STATUS "ONNX Runtime headers: ${ONNXRUNTIME_INCLUDE}")

set(ONNXRUNTIME_STAGE_DIR "${CMAKE_BINARY_DIR}/ort_lib")
file(MAKE_DIRECTORY "${ONNXRUNTIME_STAGE_DIR}")
file(COPY "${ONNXRUNTIME_SRC}" DESTINATION "${ONNXRUNTIME_STAGE_DIR}")
get_filename_component(ONNXRUNTIME_SRC_NAME "${ONNXRUNTIME_SRC}" NAME)
set(ONNXRUNTIME_LIB "${ONNXRUNTIME_STAGE_DIR}/${ONNXRUNTIME_SRC_NAME}")
# pip wheel install name is @rpath/libonnxruntime.1.dylib
file(CREATE_LINK "${ONNXRUNTIME_SRC_NAME}"
    "${ONNXRUNTIME_STAGE_DIR}/libonnxruntime.1.dylib" SYMBOLIC)

set(CMAKE_BUILD_RPATH "@executable_path/ort_lib")
set(CMAKE_INSTALL_RPATH "@executable_path/ort_lib")
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)

add_library(patchaoi_core
    src/preprocess.cpp
    src/memory_bank.cpp
    src/ort_runner.cpp
    src/scorer.cpp
    src/segmenter.cpp
    src/shape.cpp
    src/pipeline.cpp
)
target_include_directories(patchaoi_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ONNXRUNTIME_INCLUDE}
)
target_link_libraries(patchaoi_core PUBLIC ${OpenCV_LIBS} ${ONNXRUNTIME_LIB})
if(APPLE)
    target_link_libraries(patchaoi_core PUBLIC "-framework Accelerate")
endif()

add_executable(patchaoi_infer src/main_infer.cpp)
target_link_libraries(patchaoi_infer PRIVATE patchaoi_core)

add_executable(patchaoi_benchmark src/main_benchmark.cpp)
target_link_libraries(patchaoi_benchmark PRIVATE patchaoi_core)
