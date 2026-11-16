set(sa_target "x86-64-windows-avx-avx2-fma-sse41-cuda-cuda_capability_${HALIDE_ONNX_CUDA_CAPABILITY}")

add_halide_generator(state_aware_generators
    SOURCES
        generators/sa_apply_control.cpp
        generators/sa_budget.cpp
        generators/sa_deband.cpp
        generators/sa_detail.cpp
        generators/sa_detail_jd4.cpp
        generators/sa_features.cpp
        generators/sa_formation.cpp
        generators/sa_formation_v4.cpp
        generators/sa_io.cpp
        generators/sa_cutdetect.cpp
        generators/sa_observe.cpp
        generators/sa_calib_observe.cpp
        generators/sa_project.cpp
        generators/sa_ptw.cpp)

add_halide_runtime(sa_runtime TARGETS ${sa_target})

add_halide_library(sa_budget FROM state_aware_generators
    GENERATOR sa_budget
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)
add_halide_library(sa_deband FROM state_aware_generators
    GENERATOR sa_deband
    TARGETS ${sa_target}
    PARAMS grain=false
    USE_RUNTIME sa_runtime)
add_halide_library(sa_deband_grain FROM state_aware_generators
    GENERATOR sa_deband
    TARGETS ${sa_target}
    PARAMS grain=true
    USE_RUNTIME sa_runtime)
add_halide_library(sa_detail_pre FROM state_aware_generators
    GENERATOR sa_detail
    TARGETS ${sa_target}
    PARAMS pq=false
    USE_RUNTIME sa_runtime)
add_halide_library(sa_detail_post FROM state_aware_generators
    GENERATOR sa_detail
    TARGETS ${sa_target}
    PARAMS pq=true
    USE_RUNTIME sa_runtime)
add_halide_library(sa_detail_pre_mapped FROM state_aware_generators
    GENERATOR sa_detail
    TARGETS ${sa_target}
    PARAMS pq=false mapped=true
    USE_RUNTIME sa_runtime)
add_halide_library(sa_detail_jd4 FROM state_aware_generators
    GENERATOR sa_detail_jd4
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)
add_halide_library(sa_features FROM state_aware_generators
    GENERATOR sa_features
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)
add_halide_library(sa_apply_control FROM state_aware_generators
    GENERATOR sa_apply_control
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)
halide_onnx_add_model(NAME sa_controller MODEL G:/state-aware/models/controller_fixed.onnx)
add_halide_library(sa_formation FROM state_aware_generators
    GENERATOR sa_formation
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)
add_halide_library(sa_formation_v4 FROM state_aware_generators
    GENERATOR sa_formation_v4
    TARGETS ${sa_target}
    PARAMS ptw=true
    USE_RUNTIME sa_runtime)
add_halide_library(sa_formation_v4_noptw FROM state_aware_generators
    GENERATOR sa_formation_v4
    TARGETS ${sa_target}
    PARAMS ptw=false
    USE_RUNTIME sa_runtime)
add_halide_library(sa_scene_white FROM state_aware_generators
    GENERATOR sa_scene_white
    TARGETS ${sa_target}
    PARAMS device_ema=true
    USE_RUNTIME sa_runtime)
add_halide_library(sa_scene_white_frame FROM state_aware_generators
    GENERATOR sa_scene_white
    TARGETS ${sa_target}
    PARAMS device_ema=false
    USE_RUNTIME sa_runtime)
add_halide_library(sa_ptw_premap FROM state_aware_generators
    GENERATOR sa_ptw_premap
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)
add_halide_library(sa_project FROM state_aware_generators
    GENERATOR sa_project
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)
add_halide_library(sa_linearize FROM state_aware_generators
    GENERATOR sa_linearize
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)
add_halide_library(sa_encode_pq FROM state_aware_generators
    GENERATOR sa_encode_pq
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)
add_halide_library(sa_observe FROM state_aware_generators
    GENERATOR sa_observe
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)
add_halide_library(sa_cutdetect FROM state_aware_generators
    GENERATOR sa_cutdetect
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)
add_halide_library(sa_gamma_reference FROM state_aware_generators
    GENERATOR sa_gamma_reference
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)
add_halide_library(sa_chroma_observe FROM state_aware_generators
    GENERATOR sa_chroma_observe
    TARGETS ${sa_target}
    USE_RUNTIME sa_runtime)

add_executable(state_aware_chain chain_main.cpp)
target_link_libraries(state_aware_chain PRIVATE
    halide_onnx_options
    sa_apply_control sa_budget sa_deband sa_deband_grain sa_detail_pre sa_detail_post sa_detail_pre_mapped sa_detail_jd4
    sa_features sa_formation sa_formation_v4 sa_formation_v4_noptw sa_scene_white sa_scene_white_frame sa_ptw_premap sa_project
    sa_controller_cuda_model
    sa_runtime Halide::Runtime)
set_target_properties(state_aware_chain PROPERTIES JOB_POOL_LINK halide_onnx_heavy)
halide_onnx_stage_halide(state_aware_chain)

add_executable(state_aware_stream stream_main.cpp shot_white.cpp)
target_link_libraries(state_aware_stream PRIVATE
    halide_onnx_options
    sa_budget sa_deband sa_detail_pre sa_detail_jd4 sa_formation sa_formation_v4 sa_formation_v4_noptw
    sa_scene_white sa_scene_white_frame sa_ptw_premap sa_cutdetect sa_project sa_linearize sa_encode_pq
    sa_runtime Halide::Runtime)
set_target_properties(state_aware_stream PROPERTIES JOB_POOL_LINK halide_onnx_heavy)
halide_onnx_stage_halide(state_aware_stream)

add_executable(v4_probe v4_probe.cpp)
target_link_libraries(v4_probe PRIVATE halide_onnx_options
    sa_budget sa_formation sa_formation_v4 sa_formation_v4_noptw sa_scene_white sa_scene_white_frame sa_ptw_premap
    sa_runtime Halide::Runtime)
halide_onnx_stage_halide(v4_probe)

add_executable(v4_temporal_probe v4_temporal_probe.cpp shot_white.cpp)
target_link_libraries(v4_temporal_probe PRIVATE halide_onnx_options
    sa_scene_white sa_scene_white_frame sa_cutdetect sa_project sa_runtime Halide::Runtime)
halide_onnx_stage_halide(v4_temporal_probe)

add_executable(observe_probe observe_probe.cpp)
target_link_libraries(observe_probe PRIVATE halide_onnx_options sa_linearize sa_gamma_reference sa_observe sa_chroma_observe sa_runtime Halide::Runtime)
halide_onnx_stage_halide(observe_probe)

add_executable(features_probe features_probe.cpp)
target_link_libraries(features_probe PRIVATE halide_onnx_options sa_features sa_runtime Halide::Runtime)
halide_onnx_stage_halide(features_probe)

add_executable(cut_probe cut_probe.cpp)
target_link_libraries(cut_probe PRIVATE halide_onnx_options sa_cutdetect sa_runtime Halide::Runtime)
halide_onnx_stage_halide(cut_probe)

add_executable(calib_observe calib_observe_main.cpp shot_white.cpp)
target_link_libraries(calib_observe PRIVATE halide_onnx_options
    sa_linearize sa_gamma_reference sa_budget sa_deband sa_detail_jd4
    sa_formation sa_formation_v4 sa_scene_white sa_scene_white_frame sa_ptw_premap sa_cutdetect sa_project sa_observe sa_chroma_observe
    sa_runtime Halide::Runtime)
halide_onnx_stage_halide(calib_observe)

option(HALIDE_ONNX_BUILD_GPU_STREAM "Build the GPU-resident FFmpeg stream (CUDA driver headers required)" OFF)
if(HALIDE_ONNX_BUILD_GPU_STREAM)
    target_sources(state_aware_generators PRIVATE generators/sa_gpu_io.cpp)
    find_path(HALIDE_ONNX_CUDA_INCLUDE_DIR cuda.h
        HINTS "$ENV{CUDA_PATH}/include"
        DOC "CUDA driver API headers; no CUDA runtime library is linked"
        REQUIRED)
    foreach(_sa_gpu_io IN ITEMS sa_nv12_linearize sa_p010_linearize sa_pq_p010)
        add_halide_library(${_sa_gpu_io} FROM state_aware_generators
            GENERATOR ${_sa_gpu_io}
            TARGETS ${sa_target}
            USE_RUNTIME sa_runtime)
    endforeach()
    add_executable(state_aware_gpu gpu_main.cpp gpu_color.cpp shot_white.cpp)
    target_include_directories(state_aware_gpu PRIVATE "${HALIDE_ONNX_CUDA_INCLUDE_DIR}")
    target_link_libraries(state_aware_gpu PRIVATE
        halide_onnx_options
        sa_nv12_linearize sa_p010_linearize sa_pq_p010
        sa_budget sa_deband sa_detail_pre sa_detail_jd4 sa_formation sa_formation_v4 sa_formation_v4_noptw
        sa_scene_white sa_scene_white_frame sa_ptw_premap sa_cutdetect sa_project sa_encode_pq
        sa_runtime Halide::Runtime FFmpeg::avformat FFmpeg::avcodec FFmpeg::avutil FFmpeg::swscale
        halide_onnx_yunet yunet_cpu_model)
    set_target_properties(state_aware_gpu PROPERTIES JOB_POOL_LINK halide_onnx_heavy)
    halide_onnx_stage_halide(state_aware_gpu)
    halide_onnx_stage_ffmpeg(state_aware_gpu)
    add_custom_command(TARGET state_aware_gpu POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${CMAKE_BINARY_DIR}/bin/yunet_cpu.hxm" "$<TARGET_FILE_DIR:state_aware_gpu>/yunet_cpu.hxm"
        VERBATIM)
endif()
