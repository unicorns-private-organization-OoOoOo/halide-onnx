include_guard(GLOBAL)

set(_ffmpeg_package "ffmpeg-n8.1.3-9-g29e619e767-win64-lgpl-shared-8.1")
set(_ffmpeg_url "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-09-30-13-08/${_ffmpeg_package}.zip")
set(_ffmpeg_sha256 "3e47bda1607740550141e37c0e49d1e5182b34699f15adfd137ee266d346811a")

block(SCOPE_FOR VARIABLES PROPAGATE FFmpegSDK_SOURCE_DIR)
    set(FETCHCONTENT_BASE_DIR "${CMAKE_BINARY_DIR}/_deps")
    CPMAddPackage(
        NAME FFmpegSDK
        VERSION 8.1.3
        URL "${_ffmpeg_url}"
        URL_HASH "SHA256=${_ffmpeg_sha256}"
        DOWNLOAD_ONLY YES
        NO_CACHE YES
        FORCE YES
    )
endblock()

file(REAL_PATH "${FFmpegSDK_SOURCE_DIR}" _ffmpeg_sdk)
set(HALIDE_ONNX_FFMPEG_SDK_DIR "${_ffmpeg_sdk}" CACHE PATH "Resolved pinned BtbN FFmpeg SDK directory" FORCE)
mark_as_advanced(HALIDE_ONNX_FFMPEG_SDK_DIR)

if(NOT IS_DIRECTORY "${HALIDE_ONNX_FFMPEG_SDK_DIR}/include")
    message(FATAL_ERROR "The pinned FFmpeg SDK has no include directory: ${HALIDE_ONNX_FFMPEG_SDK_DIR}")
endif()
if(NOT EXISTS "${HALIDE_ONNX_FFMPEG_SDK_DIR}/LICENSE.txt")
    message(FATAL_ERROR "The pinned FFmpeg SDK has no LICENSE.txt: ${HALIDE_ONNX_FFMPEG_SDK_DIR}")
endif()

set(_ffmpeg_import_dir "${CMAKE_BINARY_DIR}/ffmpeg-imports")
file(MAKE_DIRECTORY "${_ffmpeg_import_dir}")

foreach(_ffmpeg_dll IN ITEMS avutil-60 swresample-6 avcodec-62 avformat-62 swscale-9)
    string(REGEX REPLACE "-[0-9]+$" "" _ffmpeg_component "${_ffmpeg_dll}")
    set(_ffmpeg_source_def "${HALIDE_ONNX_FFMPEG_SDK_DIR}/lib/${_ffmpeg_dll}.def")
    set(_ffmpeg_runtime "${HALIDE_ONNX_FFMPEG_SDK_DIR}/bin/${_ffmpeg_dll}.dll")
    foreach(_ffmpeg_required IN ITEMS "${_ffmpeg_source_def}" "${_ffmpeg_runtime}")
        if(NOT EXISTS "${_ffmpeg_required}")
            message(FATAL_ERROR "The pinned FFmpeg SDK is missing ${_ffmpeg_required}")
        endif()
    endforeach()

    set(_ffmpeg_def "${_ffmpeg_import_dir}/${_ffmpeg_component}.def")
    set(_ffmpeg_implib "${_ffmpeg_import_dir}/${_ffmpeg_component}.lib")
    file(READ "${_ffmpeg_source_def}" _ffmpeg_exports)
    file(CONFIGURE OUTPUT "${_ffmpeg_def}"
        CONTENT "LIBRARY ${_ffmpeg_dll}.dll\n${_ffmpeg_exports}"
        @ONLY NEWLINE_STYLE CRLF)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ffmpeg_source_def}")

    add_custom_command(
        OUTPUT "${_ffmpeg_implib}"
        BYPRODUCTS "${_ffmpeg_import_dir}/${_ffmpeg_component}.exp"
        COMMAND "${CMAKE_AR}" /nologo /machine:x64
            "/def:${_ffmpeg_def}" "/out:${_ffmpeg_implib}"
        DEPENDS "${_ffmpeg_def}" "${_ffmpeg_source_def}"
        JOB_POOL halide_onnx_heavy
        VERBATIM
    )
    add_custom_target("halide_onnx_ffmpeg_${_ffmpeg_component}_import" DEPENDS "${_ffmpeg_implib}")
    add_library("FFmpeg::${_ffmpeg_component}" SHARED IMPORTED GLOBAL)
    set_target_properties("FFmpeg::${_ffmpeg_component}" PROPERTIES
        IMPORTED_LOCATION "${_ffmpeg_runtime}"
        IMPORTED_IMPLIB "${_ffmpeg_implib}"
        INTERFACE_INCLUDE_DIRECTORIES "${HALIDE_ONNX_FFMPEG_SDK_DIR}/include")
    add_dependencies("FFmpeg::${_ffmpeg_component}" "halide_onnx_ffmpeg_${_ffmpeg_component}_import")
endforeach()

set_property(TARGET FFmpeg::swresample PROPERTY INTERFACE_LINK_LIBRARIES FFmpeg::avutil)
set_property(TARGET FFmpeg::avcodec PROPERTY INTERFACE_LINK_LIBRARIES FFmpeg::swresample FFmpeg::avutil)
set_property(TARGET FFmpeg::avformat PROPERTY INTERFACE_LINK_LIBRARIES FFmpeg::avcodec FFmpeg::swresample FFmpeg::avutil)
set_property(TARGET FFmpeg::swscale PROPERTY INTERFACE_LINK_LIBRARIES FFmpeg::avutil)

file(CONFIGURE OUTPUT "${_ffmpeg_import_dir}/provenance.txt"
    CONTENT [=[Package: @_ffmpeg_package@.zip
Publisher: BtbN FFmpeg-Builds
Release: autobuild-2026-09-30-13-08
URL: @_ffmpeg_url@
SHA-256: @_ffmpeg_sha256@
License: LGPLv3, as provided in LICENSE.txt
Runtime DLLs: avutil-60.dll, swresample-6.dll, avcodec-62.dll, avformat-62.dll, swscale-9.dll
]=]
    @ONLY NEWLINE_STYLE LF)

function(halide_onnx_stage_ffmpeg target)
    if(NOT ARGC EQUAL 1 OR NOT TARGET "${target}")
        message(FATAL_ERROR "halide_onnx_stage_ffmpeg requires one existing executable target")
    endif()
    get_target_property(_type "${target}" TYPE)
    get_target_property(_imported "${target}" IMPORTED)
    if(NOT _type STREQUAL "EXECUTABLE" OR _imported)
        message(FATAL_ERROR "halide_onnx_stage_ffmpeg requires a project executable target: ${target}")
    endif()
    add_custom_command(TARGET "${target}" POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:FFmpeg::avutil>"
            "$<TARGET_FILE:FFmpeg::swresample>"
            "$<TARGET_FILE:FFmpeg::avcodec>"
            "$<TARGET_FILE:FFmpeg::avformat>"
            "$<TARGET_FILE:FFmpeg::swscale>"
            "$<TARGET_FILE_DIR:${target}>"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:${target}>/licenses/ffmpeg"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${HALIDE_ONNX_FFMPEG_SDK_DIR}/LICENSE.txt"
            "${CMAKE_BINARY_DIR}/ffmpeg-imports/provenance.txt"
            "$<TARGET_FILE_DIR:${target}>/licenses/ffmpeg"
        VERBATIM
    )
endfunction()
