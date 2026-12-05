/* abcurve inference: hazard, brake, choice_split and motor, AOT-compiled for the CPU and CUDA.
 *
 * Plain C ABI over abcurve.dll, so any compiler, CRT or build configuration (Debug /MDd included) can link it.
 * Weights are embedded in the DLL; nothing else ships with it. For C++, include "halide_onnx/abcurve.hpp".
 *
 * Tensors are contiguous row-major FP32 with static shapes; query them with abcurve_input_info / abcurve_output_info.
 * A session serialises its runs internally, so one handle may be shared between threads; do not close it while a
 * run is in flight. */
#ifndef HALIDE_ONNX_ABCURVE_H
#define HALIDE_ONNX_ABCURVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef ABCURVE_BUILDING_DLL
#define ABCURVE_API __declspec(dllexport)
#else
#define ABCURVE_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Changes whenever this header changes incompatibly; compare with abcurve_abi_version() at startup. */
#define ABCURVE_ABI_VERSION 1u

typedef enum abcurve_model {
    ABCURVE_MODEL_HAZARD = 0,
    ABCURVE_MODEL_BRAKE = 1,
    ABCURVE_MODEL_CHOICE_SPLIT = 2,
    ABCURVE_MODEL_MOTOR = 3
} abcurve_model;

#define ABCURVE_MODEL_COUNT 4

typedef enum abcurve_backend {
    ABCURVE_BACKEND_CPU = 0,
    ABCURVE_BACKEND_CUDA = 1 /* never falls back to the CPU; opening fails without a capable GPU */
} abcurve_backend;

typedef enum abcurve_status {
    ABCURVE_OK = 0,
    /* Bad handle, enum, index, tensor count or null buffer. The session stays usable. */
    ABCURVE_INVALID_ARGUMENT = 1,
    /* Load or inference failure. A failed run closes the session: later runs fail; abcurve_close() it. */
    ABCURVE_ERROR = 2
} abcurve_status;

typedef struct abcurve_session abcurve_session;

typedef struct abcurve_tensor_info {
    const char* name;       /* ONNX tensor name; valid until abcurve_close() */
    const int32_t* shape;   /* row-major extents; valid until abcurve_close() */
    size_t rank;
    size_t element_count;   /* floats the tensor's buffer must hold */
} abcurve_tensor_info;

typedef struct abcurve_timings {
    double upload_ms;   /* CUDA only */
    double compute_ms;  /* CUDA: device-synchronised */
    double download_ms; /* CUDA only */
} abcurve_timings;

ABCURVE_API uint32_t abcurve_abi_version(void);

/* "hazard", "brake", "choice_split", "motor"; NULL for an unknown value. */
ABCURVE_API const char* abcurve_model_name(abcurve_model model);

/* Loads the model's weights and, on CUDA, checks the device. *out_session is NULL on failure. */
ABCURVE_API abcurve_status abcurve_open(abcurve_model model, abcurve_backend backend, abcurve_session** out_session);

/* NULL is a no-op. The last CUDA session to close releases the device. */
ABCURVE_API void abcurve_close(abcurve_session* session);

/* 0 for a NULL session. */
ABCURVE_API size_t abcurve_input_count(const abcurve_session* session);
ABCURVE_API size_t abcurve_output_count(const abcurve_session* session);

ABCURVE_API abcurve_status abcurve_input_info(const abcurve_session* session, size_t index,
                                              abcurve_tensor_info* out_info);
ABCURVE_API abcurve_status abcurve_output_info(const abcurve_session* session, size_t index,
                                               abcurve_tensor_info* out_info);

/* inputs[i] holds input i and outputs[i] receives output i, in model order, each exactly that tensor's
 * element_count floats; outputs must not overlap inputs. No allocation per run. timings may be NULL. */
ABCURVE_API abcurve_status abcurve_run(abcurve_session* session, const float* const* inputs, size_t input_count,
                                       float* const* outputs, size_t output_count, abcurve_timings* timings);

/* Message of the calling thread's most recent failure ("" if none yet); valid until that thread's next failure. */
ABCURVE_API const char* abcurve_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
