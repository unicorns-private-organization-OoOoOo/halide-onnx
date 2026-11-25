halide_onnx_add_model(NAME branching MODEL "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/branching.onnx")
halide_onnx_add_model(NAME zero_weights MODEL "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/zero_weights.onnx")
halide_onnx_add_model(NAME scalar_add MODEL "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/scalar_add.onnx")

add_library(halide_onnx_test_support STATIC test_support.cpp)
target_link_libraries(halide_onnx_test_support PUBLIC halide_onnx_options)

add_executable(halide_onnx_test_ir test_ir.cpp)
target_link_libraries(halide_onnx_test_ir PRIVATE halide_onnx_test_support halide_onnx_compiler)
halide_onnx_stage_halide(halide_onnx_test_ir)

add_executable(halide_onnx_test_emitters test_emitters.cpp)
target_link_libraries(halide_onnx_test_emitters PRIVATE halide_onnx_test_support halide_onnx_compiler)
halide_onnx_stage_halide(halide_onnx_test_emitters)

add_executable(halide_onnx_test_session test_session.cpp)
target_link_libraries(halide_onnx_test_session PRIVATE
    halide_onnx_test_support halide_onnx_runtime halide_onnx_yunet FFmpeg::avutil
    yunet_cpu_model yunet_cuda_model branching_cpu_model branching_cuda_model
    zero_weights_cpu_model zero_weights_cuda_model scalar_add_cpu_model scalar_add_cuda_model)
target_compile_definitions(halide_onnx_test_session PRIVATE
    "HALIDE_ONNX_SAMPLE_0006=L\"${PROJECT_SOURCE_DIR}/ext/samples/mpv-shot0006.jpg\"")
halide_onnx_stage_ffmpeg(halide_onnx_test_session)

add_executable(halide_onnx_test_media test_media.cpp)
target_link_libraries(halide_onnx_test_media PRIVATE
    halide_onnx_test_support halide_onnx_media halide_onnx_yunet halide_onnx_sha256 FFmpeg::avutil)
halide_onnx_stage_ffmpeg(halide_onnx_test_media)

add_executable(halide_onnx_test_demux_queue test_demux_queue.cpp)
target_link_libraries(halide_onnx_test_demux_queue PRIVATE
    halide_onnx_test_support FFmpeg::avcodec FFmpeg::avutil)
halide_onnx_stage_ffmpeg(halide_onnx_test_demux_queue)

add_executable(halide_onnx_test_encode_queue test_encode_queue.cpp)
target_link_libraries(halide_onnx_test_encode_queue PRIVATE halide_onnx_test_support FFmpeg::avutil)
halide_onnx_stage_ffmpeg(halide_onnx_test_encode_queue)

add_executable(halide_onnx_test_yunet test_yunet.cpp)
target_link_libraries(halide_onnx_test_yunet PRIVATE halide_onnx_test_support halide_onnx_yunet)
halide_onnx_stage_ffmpeg(halide_onnx_test_yunet)

add_executable(halide_onnx_test_chroma_critic test_chroma_critic.cpp)
target_link_libraries(halide_onnx_test_chroma_critic PRIVATE halide_onnx_test_support halide_onnx_chroma_critic)

add_executable(halide_onnx_test_rc_contract test_rc_contract.cpp)
target_link_libraries(halide_onnx_test_rc_contract PRIVATE halide_onnx_options)

if(WIN32)
add_executable(halide_onnx_test_bounded_run test_bounded_run.cpp)
target_link_libraries(halide_onnx_test_bounded_run PRIVATE
    halide_onnx_test_support halide_onnx_windows_job)
add_dependencies(halide_onnx_test_bounded_run halide_onnx_aot halide_onnx_bounded_run)
endif()

if(HALIDE_ONNX_CUDA)
add_executable(halide_onnx_test_cuda_target test_cuda_target.cpp)
target_link_libraries(halide_onnx_test_cuda_target PRIVATE
    halide_onnx_test_support halide_onnx_runtime branching_cuda_model)
endif()

function(halide_onnx_guarded_test name target)
    if(NOT TARGET ${target} OR (NOT HALIDE_ONNX_CUDA AND name MATCHES "cuda"))
        add_test(NAME ${name} COMMAND "${CMAKE_COMMAND}" -E false)
        set_tests_properties(${name} PROPERTIES DISABLED TRUE)
        return()
    endif()
    add_test(NAME ${name} COMMAND "$<TARGET_FILE:halide_onnx_bounded_run>" --
        "$<TARGET_FILE:${target}>" ${ARGN})
    set_tests_properties(${name} PROPERTIES TIMEOUT 920)
endfunction()

set(fixtures "${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
set(weights "${CMAKE_BINARY_DIR}/bin")
halide_onnx_guarded_test(onnx_ir halide_onnx_test_ir
    "${PROJECT_SOURCE_DIR}/ext/pycode/models/face_detection_yunet_2023mar.onnx"
    "${fixtures}/branching.onnx")
halide_onnx_guarded_test(emitters_cpu halide_onnx_test_emitters --backend cpu)
halide_onnx_guarded_test(emitters_cuda halide_onnx_test_emitters --backend cuda
    --autoscheduler-plugin "$<TARGET_FILE:Halide::Anderson2021>"
    --cuda-capability "${HALIDE_ONNX_CUDA_CAPABILITY}")
foreach(model IN ITEMS yunet branching)
    foreach(backend IN ITEMS cpu cuda)
        halide_onnx_guarded_test(session_${model}_${backend} halide_onnx_test_session
            --model "${model}" --backend "${backend}" --fixtures "${fixtures}" --weights-dir "${weights}")
    endforeach()
endforeach()
halide_onnx_guarded_test(media halide_onnx_test_media --fixtures "${fixtures}"
    --sample "${PROJECT_SOURCE_DIR}/ext/samples/mpv-shot0006.jpg"
    --output-dir "${CMAKE_CURRENT_BINARY_DIR}/media-output")
halide_onnx_guarded_test(yunet_post halide_onnx_test_yunet)
halide_onnx_guarded_test(demux_queue halide_onnx_test_demux_queue)
set_tests_properties(demux_queue PROPERTIES LABELS "cpu;media" TIMEOUT 10)
halide_onnx_guarded_test(encode_queue halide_onnx_test_encode_queue)
set_tests_properties(encode_queue PROPERTIES LABELS "cpu;media" TIMEOUT 10)
halide_onnx_guarded_test(chroma_critic halide_onnx_test_chroma_critic)
halide_onnx_guarded_test(rc_contract halide_onnx_test_rc_contract)
set_tests_properties(rc_contract PROPERTIES LABELS cpu TIMEOUT 30)
halide_onnx_guarded_test(bounded_run halide_onnx_test_bounded_run
    --supervisor "$<TARGET_FILE:halide_onnx_bounded_run>" --compiler "$<TARGET_FILE:halide_onnx_aot>")
halide_onnx_guarded_test(cuda_target halide_onnx_test_cuda_target --fixtures "${fixtures}"
    --weights "${weights}/branching_cuda.weights.bin" --expected-capability "${HALIDE_ONNX_CUDA_CAPABILITY}")

add_test(NAME cuda_configuration_rejection
    COMMAND "$<TARGET_FILE:halide_onnx_bounded_run>" -- "${CMAKE_COMMAND}"
        "-DSOURCE_ROOT=${PROJECT_SOURCE_DIR}"
        "-DBUILD_ROOT=${CMAKE_CURRENT_BINARY_DIR}/invalid-capability"
        "-DNINJA=${CMAKE_MAKE_PROGRAM}" "-DCXX=${CMAKE_CXX_COMPILER}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/reject_cuda_capability.cmake")
set_tests_properties(cuda_configuration_rejection PROPERTIES
    LABELS "cpu;compiler" RUN_SERIAL TRUE TIMEOUT 920)

set_tests_properties(onnx_ir emitters_cpu PROPERTIES LABELS "cpu;compiler")
set_tests_properties(emitters_cuda PROPERTIES LABELS "cuda;compiler")
set_tests_properties(emitters_cpu emitters_cuda PROPERTIES RUN_SERIAL TRUE)
set_tests_properties(session_yunet_cpu session_branching_cpu yunet_post bounded_run chroma_critic PROPERTIES LABELS cpu)
set_tests_properties(media PROPERTIES LABELS "cpu;media")
set_tests_properties(session_yunet_cuda session_branching_cuda cuda_target PROPERTIES LABELS cuda)
set_tests_properties(emitters_cuda session_yunet_cuda session_branching_cuda cuda_target
    PROPERTIES RESOURCE_LOCK halide_onnx_cuda)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME rc_guard_quality
        COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/test_rc_guard_quality.py")
    set_tests_properties(rc_guard_quality PROPERTIES LABELS "cpu;formation" TIMEOUT 30)
    if(TARGET rc_guard_probe)
        add_test(NAME rc_encode_guard
            COMMAND "$<TARGET_FILE:halide_onnx_bounded_run>" --memory-bytes 2147483648 --timeout-seconds 360 --
                "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tools/state_aware/rc_encode_guard_check.py"
                --bin "$<TARGET_FILE_DIR:rc_guard_probe>")
        set_tests_properties(rc_encode_guard PROPERTIES LABELS "cuda;formation" TIMEOUT 370
            RESOURCE_LOCK halide_onnx_cuda SKIP_RETURN_CODE 77)
    endif()
endif()
if(Python3_Interpreter_FOUND AND TARGET v4_temporal_probe)
    add_test(NAME v4_shotwhite_parity
        COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tools/state_aware/v4_temporal_parity.py"
            "$<TARGET_FILE:v4_temporal_probe>")
    set_tests_properties(v4_shotwhite_parity PROPERTIES LABELS "cuda;formation" TIMEOUT 120
        RESOURCE_LOCK halide_onnx_cuda)
    add_test(NAME v4_ptw_controls
        COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tools/state_aware/v4_control_parity.py"
            "$<TARGET_FILE:v4_probe>" --work "${CMAKE_BINARY_DIR}/rc-v1/phase1")
    set_tests_properties(v4_ptw_controls PROPERTIES LABELS "cuda;formation" TIMEOUT 120
        RESOURCE_LOCK halide_onnx_cuda)
    add_test(NAME rc_source_features
        COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tools/state_aware/rc_feature_parity.py"
            "$<TARGET_FILE:rc_features_probe>" --work "${CMAKE_BINARY_DIR}/rc-v1/phase1")
    set_tests_properties(rc_source_features PROPERTIES LABELS "cuda;formation" TIMEOUT 180
        RESOURCE_LOCK halide_onnx_cuda)
endif()
