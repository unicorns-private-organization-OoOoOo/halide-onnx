include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(_hx_generated "${CMAKE_BINARY_DIR}/generated")
set(_hx_libdir "$<INSTALL_PREFIX>/${CMAKE_INSTALL_LIBDIR}")
foreach(_hx_kind IN ITEMS shared static)
    string(TOUPPER "${_hx_kind}" _hx_type)
    add_library(halide_onnx_${_hx_kind} ${_hx_type}
        src/session.cpp src/image.cpp src/yunet.cpp src/media/ffmpeg_image.cpp
        src/platform/sha256_openssl.cpp "${_hx_generated}/yunet/cpu/yunet_cpu.model.cpp")
    add_dependencies(halide_onnx_${_hx_kind} yunet_cpu_generate)
    set_target_properties(halide_onnx_${_hx_kind} PROPERTIES
        OUTPUT_NAME halide_onnx EXPORT_NAME ${_hx_kind} POSITION_INDEPENDENT_CODE ON
        INSTALL_RPATH "$ORIGIN")
    target_compile_features(halide_onnx_${_hx_kind} PUBLIC cxx_std_20)
    target_include_directories(halide_onnx_${_hx_kind} PUBLIC
        "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include;${_hx_generated}/yunet/cpu>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
    target_link_libraries(halide_onnx_${_hx_kind} PRIVATE
        "$<BUILD_INTERFACE:Halide::Runtime;yunet_cpu_aot;halide_onnx_aot_runtime;FFmpeg::avformat;FFmpeg::avcodec;FFmpeg::swscale;FFmpeg::swresample;FFmpeg::avutil;OpenSSL::Crypto>")
endforeach()
target_link_libraries(halide_onnx_static INTERFACE "$<INSTALL_INTERFACE:\
${_hx_libdir}/libhalide_onnx_yunet_cpu.a;${_hx_libdir}/libhalide_onnx_aot_runtime.a;\
${_hx_libdir}/libavformat.so;${_hx_libdir}/libavcodec.so;${_hx_libdir}/libswscale.so;\
${_hx_libdir}/libswresample.so;${_hx_libdir}/libavutil.so;OpenSSL::Crypto;Threads::Threads;${CMAKE_DL_LIBS}>")
target_link_options(halide_onnx_static INTERFACE "$<INSTALL_INTERFACE:LINKER:--disable-new-dtags>")

install(TARGETS halide_onnx_shared halide_onnx_static EXPORT halide_onnx_targets)
install(DIRECTORY include/halide_onnx DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    PATTERN detail EXCLUDE PATTERN compiler EXCLUDE)
install(FILES "${_hx_generated}/yunet/cpu/yunet_cpu.model.h" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES "${_hx_generated}/yunet/cpu/yunet_cpu.lib" DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RENAME libhalide_onnx_yunet_cpu.a)
install(FILES "${_hx_generated}/runtime/halide_onnx_aot_runtime.lib" DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RENAME libhalide_onnx_aot_runtime.a)
install(FILES "${_hx_generated}/yunet/cpu/yunet_cpu.weights.bin" DESTINATION ${CMAKE_INSTALL_DATADIR}/halide_onnx)
install(DIRECTORY "${FFmpegSDK_SOURCE_DIR}/lib/" DESTINATION ${CMAKE_INSTALL_LIBDIR}
    FILES_MATCHING PATTERN "libavformat.so*" PATTERN "libavcodec.so*" PATTERN "libswscale.so*"
    PATTERN "libswresample.so*" PATTERN "libavutil.so*")
install(EXPORT halide_onnx_targets NAMESPACE halide_onnx:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/halide_onnx)
configure_package_config_file(cmake/halide_onnxConfig.cmake.in
    "${CMAKE_BINARY_DIR}/halide_onnxConfig.cmake" INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/halide_onnx)
write_basic_package_version_file("${CMAKE_BINARY_DIR}/halide_onnxConfigVersion.cmake"
    VERSION 0.1.0 COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_BINARY_DIR}/halide_onnxConfig.cmake" "${CMAKE_BINARY_DIR}/halide_onnxConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/halide_onnx)

set(CPACK_PACKAGE_NAME halide_onnx)
set(CPACK_PACKAGE_VERSION 0.1.0)
set(CPACK_GENERATOR TGZ)
include(CPack)
