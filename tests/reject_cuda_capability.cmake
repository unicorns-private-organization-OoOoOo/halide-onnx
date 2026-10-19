foreach(required IN ITEMS SOURCE_ROOT BUILD_ROOT NINJA CXX)
    if(NOT DEFINED ${required} OR "${${required}}" STREQUAL "")
        message(FATAL_ERROR "Missing ${required}")
    endif()
endforeach()

execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${SOURCE_ROOT}" -B "${BUILD_ROOT}" -G Ninja
        "-DCMAKE_MAKE_PROGRAM=${NINJA}" "-DCMAKE_CXX_COMPILER=${CXX}"
        -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=OFF -DHALIDE_ONNX_CUDA_CAPABILITY=89
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error)
if("${result}" STREQUAL "0")
    message(FATAL_ERROR "Unsupported CUDA capability 89 was accepted")
endif()
set(diagnostic "${output}\n${error}")
if(NOT diagnostic MATCHES "[Cc][Uu][Dd][Aa]" OR NOT diagnostic MATCHES "(^|[^0-9])89([^0-9]|$)")
    message(FATAL_ERROR "Configuration failed before capability rejection:\n${diagnostic}")
endif()
message(STATUS "Unsupported CUDA capability 89 rejected")
