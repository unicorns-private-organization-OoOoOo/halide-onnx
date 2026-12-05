cmake_minimum_required(VERSION 4.2)
project(halide_onnx_lib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set_property(GLOBAL PROPERTY JOB_POOLS halide_onnx_heavy=1)
set(CMAKE_JOB_POOL_COMPILE halide_onnx_heavy)
set(CMAKE_JOB_POOL_LINK halide_onnx_heavy)

set(HALIDE_ONNX_CUDA_CAPABILITY "75" CACHE STRING "Minimum CUDA compute capability of generated PTX")
set_property(CACHE HALIDE_ONNX_CUDA_CAPABILITY PROPERTY STRINGS 30 32 35 50 61 70 75 80 86)
if(NOT HALIDE_ONNX_CUDA_CAPABILITY MATCHES "^(30|32|35|50|61|70|75|80|86)$")
    message(FATAL_ERROR "Halide 21 supports CUDA capabilities 30,32,35,50,61,70,75,80,86; got '${HALIDE_ONNX_CUDA_CAPABILITY}'.")
endif()

set(BENCHMARK_DEPTH "0" CACHE STRING "Benchmark detail: 0 FPS, 1 stages, 2 transfers, 3 resources, 4 Halide profiler, 5 per-node")
set_property(CACHE BENCHMARK_DEPTH PROPERTY STRINGS 0 1 2 3 4 5)
if(NOT BENCHMARK_DEPTH MATCHES "^[0-5]$")
    message(FATAL_ERROR "BENCHMARK_DEPTH must be 0..5; got '${BENCHMARK_DEPTH}'.")
endif()
set(BENCHMARK_MEDIA "C:/converter-project/maths/samples/Doomsday_Trailer5.mov" CACHE FILEPATH "Default benchmark video")

add_compile_definitions(_ITERATOR_DEBUG_LEVEL=0 NOMINMAX WIN32_LEAN_AND_MEAN)

set(CPM_DOWNLOAD_VERSION 0.43.2)
set(CPM_DOWNLOAD_LOCATION "${CMAKE_BINARY_DIR}/cmake/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
file(DOWNLOAD
    "https://github.com/cpm-cmake/CPM.cmake/releases/download/v${CPM_DOWNLOAD_VERSION}/CPM.cmake"
    "${CPM_DOWNLOAD_LOCATION}"
    EXPECTED_HASH SHA256=49a3bef91ceb65bb66d57255e12d1ffd22abc2f6408fa9fe4534c544a2f232aa
    TLS_VERIFY ON
    TIMEOUT 120
)
include("${CPM_DOWNLOAD_LOCATION}")

if(NOT WIN32)
    option(HALIDE_ONNX_CUDA "Run the CUDA device tests" OFF)
    find_package(Halide 21.0.0 EXACT CONFIG REQUIRED COMPONENTS shared)
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    CPMAddPackage(
        NAME FFmpegSDK
        VERSION 8.1.3
        URL "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-09-30-13-08/ffmpeg-n8.1.3-9-g29e619e767-linux64-lgpl-shared-8.1.tar.xz"
        URL_HASH SHA256=d4d7b6936f492c0b866b1cb4a29a1bbae09d6a064b4ec4eb90c95bed7969535a
        DOWNLOAD_ONLY YES
    )
    foreach(_ffmpeg_component IN ITEMS avutil swresample avcodec avformat swscale)
        add_library(FFmpeg::${_ffmpeg_component} SHARED IMPORTED GLOBAL)
        set_target_properties(FFmpeg::${_ffmpeg_component} PROPERTIES
            IMPORTED_LOCATION "${FFmpegSDK_SOURCE_DIR}/lib/lib${_ffmpeg_component}.so"
            INTERFACE_INCLUDE_DIRECTORIES "${FFmpegSDK_SOURCE_DIR}/include")
    endforeach()
    list(APPEND CMAKE_BUILD_RPATH "${FFmpegSDK_SOURCE_DIR}/lib")
    add_link_options(LINKER:--disable-new-dtags)
    function(halide_onnx_stage_ffmpeg target)
    endfunction()
elseif(NOT MSVC OR NOT CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "x64")
    message(FATAL_ERROR "The pinned Halide SDK requires a Windows x64 MSVC toolchain.")
else()
set(HALIDE_ONNX_CUDA ON)
CPMAddPackage(
    NAME HalideSDK
    VERSION 21.0.0
    URL "https://github.com/halide/Halide/releases/download/v21.0.0/Halide-21.0.0-x86-64-windows-b629c80de18f1534ec71fddd8b567aa7027a0876.zip"
    URL_HASH SHA256=4efec94b7c8958b1ae0125a73245a148e4c98dbb54f2678bc34c6abe36ee899a
    DOWNLOAD_ONLY YES
)
list(PREPEND CMAKE_PREFIX_PATH "${HalideSDK_SOURCE_DIR}")
find_package(Halide 21.0.0 EXACT CONFIG REQUIRED COMPONENTS shared
    PATHS "${HalideSDK_SOURCE_DIR}" NO_DEFAULT_PATH)

include(cmake/FFmpeg.cmake)
endif()
include(cmake/CompileOnnx.cmake)
include(cmake/MasterKey.cmake)
include(CTest)

add_library(halide_onnx_options INTERFACE)
target_compile_definitions(halide_onnx_options INTERFACE _ITERATOR_DEBUG_LEVEL=0 NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(halide_onnx_options INTERFACE "${PROJECT_SOURCE_DIR}/include")

function(halide_onnx_stage_halide target)
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:Halide::Halide>" "$<TARGET_FILE_DIR:${target}>"
        VERBATIM)
endfunction()

if(WIN32)
add_library(halide_onnx_sha256 STATIC src/platform/sha256.cpp)
target_link_libraries(halide_onnx_sha256 PUBLIC halide_onnx_options PRIVATE bcrypt)

halide_onnx_master_key_header("${CMAKE_BINARY_DIR}/generated/keys/hxm_master_key.h")
add_library(halide_onnx_hxm STATIC src/platform/hxm.cpp)
target_include_directories(halide_onnx_hxm PRIVATE "${CMAKE_BINARY_DIR}/generated/keys")
target_link_libraries(halide_onnx_hxm PUBLIC halide_onnx_options PRIVATE bcrypt)

add_library(halide_onnx_windows_job STATIC src/platform/windows_job.cpp)
else()
add_library(halide_onnx_sha256 STATIC src/platform/sha256_openssl.cpp)
target_link_libraries(halide_onnx_sha256 PUBLIC halide_onnx_options PRIVATE OpenSSL::Crypto)
add_library(halide_onnx_windows_job STATIC src/platform/posix_job.cpp)
endif()
target_link_libraries(halide_onnx_windows_job PUBLIC halide_onnx_options)
add_executable(halide_onnx_bounded_run src/bounded_run_main.cpp)
target_link_libraries(halide_onnx_bounded_run PRIVATE halide_onnx_windows_job)

add_library(halide_onnx_compiler STATIC
    src/onnx_reader.cpp
    src/ir.cpp
    src/assemble.cpp
    src/emit_ir.cpp
    src/aot.cpp
    src/emitters/builder.cpp
    src/emitters/inference.cpp
    src/emitters/activation.cpp
    src/emitters/add.cpp
    src/emitters/concat.cpp
    src/emitters/constant.cpp
    src/emitters/conv.cpp
    src/emitters/expand.cpp
    src/emitters/gemm.cpp
    src/emitters/gather.cpp
    src/emitters/gru.cpp
    src/emitters/matmul.cpp
    src/emitters/maxpool.cpp
    src/emitters/mul.cpp
    src/emitters/slice.cpp
    src/emitters/reshape.cpp
    src/emitters/resize.cpp
    src/emitters/shape.cpp
    src/emitters/transpose.cpp
    src/emitters/unsqueeze.cpp)
target_link_libraries(halide_onnx_compiler
    PUBLIC halide_onnx_options Halide::Halide
    PRIVATE halide_onnx_windows_job halide_onnx_sha256 halide_onnx_hxm)

add_executable(halide_onnx_aot src/aot_main.cpp)
target_link_libraries(halide_onnx_aot PRIVATE halide_onnx_compiler)
halide_onnx_stage_halide(halide_onnx_aot)

halide_onnx_add_runtime()
add_library(halide_onnx_runtime STATIC src/session.cpp)
target_link_libraries(halide_onnx_runtime
    PUBLIC halide_onnx_options Halide::Runtime halide_onnx_aot_runtime halide_onnx_hxm
    PRIVATE halide_onnx_sha256)

halide_onnx_add_model(NAME yunet MODEL ext/pycode/models/face_detection_yunet_2023mar.onnx ENCRYPT)

add_library(halide_onnx_media STATIC src/media/ffmpeg_image.cpp)
target_link_libraries(halide_onnx_media
    PUBLIC halide_onnx_options
    PRIVATE FFmpeg::avformat FFmpeg::avcodec FFmpeg::swscale FFmpeg::avutil)

add_library(halide_onnx_yunet STATIC src/image.cpp src/yunet.cpp)
target_link_libraries(halide_onnx_yunet PUBLIC halide_onnx_runtime halide_onnx_media)

if(WIN32)
add_executable(halide_onnx_demo main.cpp)
target_link_libraries(halide_onnx_demo PRIVATE
    halide_onnx_runtime halide_onnx_media halide_onnx_yunet yunet_cpu_model yunet_cuda_model)

target_compile_definitions(halide_onnx_demo PRIVATE
    "HALIDE_ONNX_DEFAULT_IMAGE=L\"${PROJECT_SOURCE_DIR}/ext/samples/mpv-shot0006.jpg\"")

halide_onnx_stage_ffmpeg(halide_onnx_demo)

halide_onnx_add_model(NAME abcurve_hazard MODEL models/abcurve/hazard.onnx)
halide_onnx_add_model(NAME abcurve_brake MODEL models/abcurve/brake.onnx)
halide_onnx_add_model(NAME abcurve_choice_split MODEL models/abcurve/choice_split.onnx)
halide_onnx_add_model(NAME abcurve_motor MODEL models/abcurve/motor.onnx)

add_subdirectory(benchmark)
endif()


if(BUILD_TESTING)
    add_subdirectory(tests)
endif()

if(WIN32)
    include(cmake/WindowsPackage.cmake)
else()
    find_package(Threads REQUIRED)
    include(cmake/LinuxPackage.cmake)
endif()
