// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct physika_pose {
  size_t body; /* zero-based declaration index */
  float transform[7]; /* XYZ, XYZW */
} physika_pose;

/* Called synchronously on the caller thread. Poses live only during the call.
 * Return zero to continue or nonzero to cancel. Never unwind across the ABI. */
typedef int (*physika_sink)(void *context, int frame, const physika_pose *poses, size_t count);

/* Versioned scene text, no terminator required. Threads 1..256.
 * Returns 0 on success, 1 on failure or 2 on cancellation. Discard partial
 * results on failure. Optional error buffer receives a terminated message
 * when capacity is positive. Host-sampled fields require an external sampler
 * and are unsupported by this entry point. */
int physika_bake_v1(const char *scene, size_t length, int threads, physika_sink sink,
                    void *context, char *error, size_t capacity);
#ifdef __cplusplus
}
#endif
