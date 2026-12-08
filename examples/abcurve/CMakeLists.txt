cmake_minimum_required(VERSION 3.24)
project(abcurve_example LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find the package any of these ways:
#   inside the extracted SDK (examples/abcurve): found automatically
#   -DCMAKE_PREFIX_PATH=<extracted halide_onnx-0.1.0-win64>   (or -Dhalide_onnx_ROOT=...)
#   -DHALIDE_ONNX_PACKAGE=<path or URL of halide_onnx-0.1.0-win64.zip>   (extracted into this build tree)
set(HALIDE_ONNX_PACKAGE "" CACHE STRING "halide_onnx package zip (path or URL); empty searches CMAKE_PREFIX_PATH")
if(HALIDE_ONNX_PACKAGE)
    include(FetchContent)
    FetchContent_Declare(halide_onnx_package URL "${HALIDE_ONNX_PACKAGE}" DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(halide_onnx_package)
    find_package(halide_onnx 0.1 CONFIG REQUIRED PATHS "${halide_onnx_package_SOURCE_DIR}" NO_DEFAULT_PATH)
else()
    # In the extracted SDK this directory is examples/abcurve, two levels below the package root.
    find_package(halide_onnx 0.1 CONFIG REQUIRED HINTS "${CMAKE_CURRENT_LIST_DIR}/../..")
endif()

add_executable(abcurve_example main.cpp)
target_link_libraries(abcurve_example PRIVATE halide_onnx::abcurve)

# abcurve.dll carries the weights and is the only runtime file: copy it next to the executable.
add_custom_command(TARGET abcurve_example POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        $<TARGET_RUNTIME_DLLS:abcurve_example> $<TARGET_FILE_DIR:abcurve_example>
    COMMAND_EXPAND_LISTS)
