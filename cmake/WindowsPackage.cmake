include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# abcurve.dll: every abcurve model for the CPU and CUDA behind a C ABI (include/halide_onnx/abcurve.h). Each weight
# blob is embedded as an RCDATA resource named after its stem, so the DLL is the only runtime file.
set(_hx_abcurve_rc "${CMAKE_BINARY_DIR}/generated/abcurve/abcurve_weights.rc")
set(_hx_abcurve_rc_content "")
set(_hx_abcurve_models "")
set(_hx_abcurve_blobs "")
foreach(_hx_model IN ITEMS hazard brake choice_split motor)
    foreach(_hx_backend IN ITEMS cpu cuda)
        set(_hx_stem "abcurve_${_hx_model}_${_hx_backend}")
        get_target_property(_hx_blob ${_hx_stem}_model HALIDE_ONNX_WEIGHTS)
        string(APPEND _hx_abcurve_rc_content "${_hx_stem} RCDATA \"${_hx_blob}\"\n")
        list(APPEND _hx_abcurve_models ${_hx_stem}_model)
        list(APPEND _hx_abcurve_blobs "${_hx_blob}")
    endforeach()
endforeach()
file(CONFIGURE OUTPUT "${_hx_abcurve_rc}" CONTENT "${_hx_abcurve_rc_content}" @ONLY)
set_source_files_properties("${_hx_abcurve_rc}" PROPERTIES OBJECT_DEPENDS "${_hx_abcurve_blobs}")

add_library(halide_onnx_abcurve SHARED src/abcurve.cpp "${_hx_abcurve_rc}")
set_target_properties(halide_onnx_abcurve PROPERTIES OUTPUT_NAME abcurve EXPORT_NAME abcurve)
target_compile_definitions(halide_onnx_abcurve PRIVATE ABCURVE_BUILDING_DLL)
target_include_directories(halide_onnx_abcurve PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(halide_onnx_abcurve PRIVATE halide_onnx_runtime ${_hx_abcurve_models})

install(TARGETS halide_onnx_abcurve EXPORT halide_onnx_targets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES include/halide_onnx/abcurve.h include/halide_onnx/abcurve.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/halide_onnx)
# The zip is an SDK: README.md and docs/ at its root, and every example under examples/.
install(FILES cmake/abcurve_sdk_README.md DESTINATION . RENAME README.md)
install(FILES docs/abcurve-models.md DESTINATION docs)
install(DIRECTORY examples/ DESTINATION examples)
install(FILES "${HalideSDK_SOURCE_DIR}/share/doc/Halide/LICENSE.txt"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/halide_onnx/licenses RENAME Halide-LICENSE.txt)
install(EXPORT halide_onnx_targets NAMESPACE halide_onnx:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/halide_onnx)
configure_package_config_file(cmake/halide_onnxConfig.cmake.in
    "${CMAKE_BINARY_DIR}/halide_onnxConfig.cmake" INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/halide_onnx)
write_basic_package_version_file("${CMAKE_BINARY_DIR}/halide_onnxConfigVersion.cmake"
    VERSION 0.1.0 COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_BINARY_DIR}/halide_onnxConfig.cmake" "${CMAKE_BINARY_DIR}/halide_onnxConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/halide_onnx)

# The package only holds abcurve.dll, so install/cpack must not build every model first: build
# halide_onnx_abcurve, then run cpack.
set(CMAKE_SKIP_INSTALL_ALL_DEPENDENCY ON)
set(CPACK_PACKAGE_NAME halide_onnx)
set(CPACK_PACKAGE_VERSION 0.1.0)
set(CPACK_GENERATOR ZIP)
include(CPack)
