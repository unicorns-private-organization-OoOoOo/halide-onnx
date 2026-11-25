include_guard(GLOBAL)

function(halide_onnx_add_runtime)
    set(directory "${CMAKE_BINARY_DIR}/generated/runtime")
    set(library "${directory}/halide_onnx_aot_runtime.lib")
    set(stamp "${directory}/.complete")
    add_custom_command(
        OUTPUT "${stamp}"
        BYPRODUCTS "${library}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${directory}"
        COMMAND "$<TARGET_FILE:halide_onnx_bounded_run>" --
            "$<TARGET_FILE:halide_onnx_aot>" --emit-runtime
            --cuda-capability "${HALIDE_ONNX_CUDA_CAPABILITY}" --output-dir "${directory}"
        DEPENDS halide_onnx_aot halide_onnx_bounded_run "${CMAKE_CURRENT_FUNCTION_LIST_FILE}"
        JOB_POOL halide_onnx_heavy
        VERBATIM)
    add_custom_target(halide_onnx_generate_runtime DEPENDS "${stamp}")
    add_library(halide_onnx_aot_runtime STATIC IMPORTED GLOBAL)
    set_target_properties(halide_onnx_aot_runtime PROPERTIES IMPORTED_LOCATION "${library}")
    add_dependencies(halide_onnx_aot_runtime halide_onnx_generate_runtime)
endfunction()

function(halide_onnx_add_model)
    cmake_parse_arguments(PARSE_ARGV 0 model "PROFILE;ENCRYPT" "NAME;MODEL" "BACKENDS")
    if(NOT DEFINED model_BACKENDS)
        set(model_BACKENDS cpu cuda)
    endif()
    if(DEFINED model_UNPARSED_ARGUMENTS OR DEFINED model_KEYWORDS_MISSING_VALUES
       OR NOT DEFINED model_NAME OR "${model_NAME}" STREQUAL ""
       OR NOT DEFINED model_MODEL OR "${model_MODEL}" STREQUAL ""
       OR NOT model_BACKENDS MATCHES "^(cpu|cuda|cpu;cuda)$")
        message(FATAL_ERROR "halide_onnx_add_model requires NAME <identifier> MODEL <path> [BACKENDS cpu|cuda] [PROFILE] [ENCRYPT].")
    endif()
    if(NOT model_NAME MATCHES "^[A-Za-z][A-Za-z0-9_]*$" OR model_NAME MATCHES "__")
        message(FATAL_ERROR "Invalid model identifier '${model_NAME}'.")
    endif()
    string(TOLOWER "${model_NAME}" name_key)
    get_property(names GLOBAL PROPERTY HALIDE_ONNX_MODEL_NAMES)
    if(name_key IN_LIST names)
        message(FATAL_ERROR "Duplicate model name '${model_NAME}'.")
    endif()
    get_filename_component(model_path "${model_MODEL}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
    if(NOT EXISTS "${model_path}" OR IS_DIRECTORY "${model_path}")
        message(FATAL_ERROR "Model file does not exist: ${model_path}")
    endif()
    if(NOT TARGET Halide::Anderson2021 OR NOT TARGET halide_onnx_aot_runtime)
        message(FATAL_ERROR "Model generation requires Anderson2021 and the shared AOT runtime target.")
    endif()
    set_property(GLOBAL APPEND PROPERTY HALIDE_ONNX_MODEL_NAMES "${name_key}")

    foreach(backend IN LISTS model_BACKENDS)
        set(stem "${model_NAME}_${backend}")
        set(directory "${CMAKE_BINARY_DIR}/generated/${model_NAME}/${backend}")
        set(stamp "${directory}/.complete")
        set(weights "${stem}.weights.bin")
        set(stale "${stem}.hxm")
        set(arguments --model "${model_path}" --name "${model_NAME}"
            --backend "${backend}" --output-dir "${directory}")
        if(model_ENCRYPT)
            set(weights "${stem}.hxm")
            set(stale "${stem}.weights.bin")
            list(APPEND arguments --encrypt)
        endif()
        set(artifacts "${directory}/${stem}.lib" "${directory}/${stem}.h"
            "${directory}/${weights}" "${directory}/${stem}.model.h"
            "${directory}/${stem}.model.cpp")
        set(dependencies "${model_path}" halide_onnx_aot halide_onnx_bounded_run
            halide_onnx_generate_runtime "${CMAKE_CURRENT_FUNCTION_LIST_FILE}")
        if(backend STREQUAL "cuda")
            list(APPEND arguments --autoscheduler-plugin "$<TARGET_FILE:Halide::Anderson2021>"
                --cuda-capability "${HALIDE_ONNX_CUDA_CAPABILITY}")
            list(APPEND dependencies Halide::Anderson2021)
            list(APPEND artifacts "${directory}/${stem}.schedule" "${directory}/${stem}.ptx")
        endif()
        if(model_PROFILE)
            list(APPEND arguments --profile)
            list(APPEND artifacts "${directory}/${stem}.funcs.tsv")
        endif()
        add_custom_command(
            OUTPUT "${stamp}"
            BYPRODUCTS ${artifacts} "${CMAKE_BINARY_DIR}/bin/${weights}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${directory}" "${CMAKE_BINARY_DIR}/bin"
            COMMAND "$<TARGET_FILE:halide_onnx_bounded_run>" --
                "$<TARGET_FILE:halide_onnx_aot>" ${arguments}
            COMMAND "${CMAKE_COMMAND}" -E rm -f "${CMAKE_BINARY_DIR}/bin/${stale}"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${directory}/${weights}" "${CMAKE_BINARY_DIR}/bin/${weights}"
            DEPENDS ${dependencies}
            JOB_POOL halide_onnx_heavy
            VERBATIM)
        add_custom_target(${stem}_generate DEPENDS "${stamp}")
        add_library(${stem}_aot STATIC IMPORTED GLOBAL)
        set_target_properties(${stem}_aot PROPERTIES IMPORTED_LOCATION "${directory}/${stem}.lib")
        add_dependencies(${stem}_aot ${stem}_generate)
        set_source_files_properties("${directory}/${stem}.model.cpp" PROPERTIES GENERATED TRUE)
        add_library(${stem}_model STATIC "${directory}/${stem}.model.cpp")
        add_dependencies(${stem}_model ${stem}_generate)
        target_include_directories(${stem}_model PUBLIC "${directory}")
        target_link_libraries(${stem}_model PUBLIC
            halide_onnx_options Halide::Runtime ${stem}_aot halide_onnx_aot_runtime)
    endforeach()
endfunction()
