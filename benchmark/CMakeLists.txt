set(model "${PROJECT_SOURCE_DIR}/ext/pycode/models/face_detection_yunet_2023mar.onnx")

add_executable(halide_onnx_benchmark benchmark.cpp video_reader.cpp)
target_link_libraries(halide_onnx_benchmark PRIVATE
    halide_onnx_runtime halide_onnx_media halide_onnx_yunet yunet_cpu_model yunet_cuda_model
    FFmpeg::avformat FFmpeg::avcodec FFmpeg::avutil psapi)
target_compile_definitions(halide_onnx_benchmark PRIVATE
    HALIDE_ONNX_BENCHMARK_DEPTH=${BENCHMARK_DEPTH}
    "HALIDE_ONNX_BENCHMARK_MEDIA=L\"${BENCHMARK_MEDIA}\"")

if(BENCHMARK_DEPTH GREATER_EQUAL 3)
    target_link_libraries(halide_onnx_benchmark PRIVATE dxgi)
endif()

if(BENCHMARK_DEPTH GREATER_EQUAL 4)
    halide_onnx_add_model(NAME yunet_profile MODEL "${model}" PROFILE ENCRYPT)
    target_link_libraries(halide_onnx_benchmark PRIVATE yunet_profile_cpu_model yunet_profile_cuda_model)
    target_compile_definitions(halide_onnx_benchmark PRIVATE
        "HALIDE_ONNX_PROFILE_LABELS_CPU=L\"${CMAKE_BINARY_DIR}/generated/yunet_profile/cpu/yunet_profile_cpu.funcs.tsv\""
        "HALIDE_ONNX_PROFILE_LABELS_CUDA=L\"${CMAKE_BINARY_DIR}/generated/yunet_profile/cuda/yunet_profile_cuda.funcs.tsv\"")
endif()

if(BENCHMARK_DEPTH GREATER_EQUAL 5)
    target_link_libraries(halide_onnx_benchmark PRIVATE halide_onnx_compiler)
    target_compile_definitions(halide_onnx_benchmark PRIVATE
        "HALIDE_ONNX_BENCHMARK_MODEL=L\"${model}\""
        "HALIDE_ONNX_AUTOSCHEDULER_PLUGIN=L\"$<TARGET_FILE:Halide::Anderson2021>\""
        HALIDE_ONNX_CUDA_CAPABILITY=${HALIDE_ONNX_CUDA_CAPABILITY})
    halide_onnx_stage_halide(halide_onnx_benchmark)
endif()

halide_onnx_stage_ffmpeg(halide_onnx_benchmark)

halide_onnx_add_model(NAME abcurve_hazard MODEL "${PROJECT_SOURCE_DIR}/models/abcurve/hazard.onnx")
halide_onnx_add_model(NAME abcurve_brake MODEL "${PROJECT_SOURCE_DIR}/models/abcurve/brake.onnx")
halide_onnx_add_model(NAME abcurve_choice_split MODEL "${PROJECT_SOURCE_DIR}/models/abcurve/choice_split.onnx")
halide_onnx_add_model(NAME abcurve_motor MODEL "${PROJECT_SOURCE_DIR}/models/abcurve/motor.onnx")

add_executable(halide_onnx_abcurve_benchmark abcurve_benchmark.cpp)
target_link_libraries(halide_onnx_abcurve_benchmark PRIVATE
    halide_onnx_runtime
    abcurve_hazard_cpu_model abcurve_hazard_cuda_model
    abcurve_brake_cpu_model abcurve_brake_cuda_model
    abcurve_choice_split_cpu_model abcurve_choice_split_cuda_model
    abcurve_motor_cpu_model abcurve_motor_cuda_model)
halide_onnx_stage_halide(halide_onnx_abcurve_benchmark)
