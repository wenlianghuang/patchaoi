cmake_minimum_required(VERSION 3.20)
project(patchaoi LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(OpenCV_DIR "/opt/homebrew/Cellar/opencv/5.0.0_5/lib/cmake/opencv5" CACHE PATH "OpenCV cmake dir")
find_package(OpenCV REQUIRED)

set(ONNXRUNTIME_PIP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.venv/lib/python3.14/site-packages/onnxruntime/capi")
set(ONNXRUNTIME_INCLUDE "/opt/homebrew/include/onnxruntime" CACHE PATH "ORT headers")
set(ONNXRUNTIME_SRC "${ONNXRUNTIME_PIP_DIR}/libonnxruntime.1.29.0.dylib")
set(ONNXRUNTIME_STAGE_DIR "${CMAKE_BINARY_DIR}/ort_lib")
set(ONNXRUNTIME_LIB "${ONNXRUNTIME_STAGE_DIR}/libonnxruntime.1.29.0.dylib")

if(NOT EXISTS "${ONNXRUNTIME_SRC}")
    message(FATAL_ERROR "pip onnxruntime not found at ${ONNXRUNTIME_SRC}. Run: pip install onnxruntime")
endif()
if(NOT EXISTS "${ONNXRUNTIME_INCLUDE}/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "ORT headers not found at ${ONNXRUNTIME_INCLUDE}")
endif()

file(MAKE_DIRECTORY "${ONNXRUNTIME_STAGE_DIR}")
file(COPY "${ONNXRUNTIME_SRC}" DESTINATION "${ONNXRUNTIME_STAGE_DIR}")
if(NOT EXISTS "${ONNXRUNTIME_STAGE_DIR}/libonnxruntime.1.dylib")
    file(CREATE_LINK "libonnxruntime.1.29.0.dylib" "${ONNXRUNTIME_STAGE_DIR}/libonnxruntime.1.dylib" SYMBOLIC)
endif()

set(CMAKE_BUILD_RPATH "${ONNXRUNTIME_STAGE_DIR}")
set(CMAKE_INSTALL_RPATH "${ONNXRUNTIME_STAGE_DIR}")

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
