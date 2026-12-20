// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
#define VS_ABI 2
enum vs_type { VS_U8 = 1, VS_U32, VS_I32, VS_I64, VS_U64, VS_F32 };
enum vs_status { VS_OK = 0, VS_ERROR = 1, VS_CANCELLED = 2 };
enum vs_code { VS_INVALID = 1, VS_BUDGET, VS_IO, VS_UNSUPPORTED, VS_LEASE, VS_INTERNAL };
enum vs_usage_flag { VS_STORAGE = 1, VS_VERTEX = 2, VS_INDEX = 4, VS_TRANSFER_SRC = 8 };
/* engine/capi/physika.h, ABI 2. Synchronous; one core shared with the CLI; no exception crosses it.
   Every int return: 0 ok, 1 error (err filled), 2 cancelled. */
typedef struct vs_world vs_world;
typedef struct vs_error { int32_t code; const char *json; } vs_error;   /* {"code","module","target","path",
                            "message","fix","estimate"}; valid until the next call on the world */
/* pack is "scene", a padded tick, or "checkpoint-" plus a padded tick, borrowed for the call.
 * Content-addressed stores can ignore pack and offset. */
typedef struct vs_ref {
  uint8_t hash[16];
  uint64_t bytes;
  const char *pack;
  uint64_t offset;
} vs_ref;
typedef int (*vs_read_chunk)(void *ctx, const vs_ref *, void *dst);          /* fill dst with the block's bytes */
typedef int (*vs_write_chunk)(void *ctx, const vs_ref *, const void *src);

typedef struct vs_device {               /* omit (NULL) and the engine creates its own device */
  int32_t api;                           /* 1 Vulkan, 2 Metal */
  void *instance, *physical_device, *device;      /* VkInstance, VkPhysicalDevice, VkDevice; or id<MTLDevice> */
  void *get_proc_addr;                   /* vkGetInstanceProcAddr; NULL on Metal */
  void *queue; uint32_t family;          /* Vulkan: a queue the host created for the engine and never submits to */
  void *host_timeline;                   /* optional host VkSemaphore or MTLSharedEvent that vs_release waits on */
} vs_device;
typedef struct vs_open_info { uint32_t abi; /* 2 */ uint32_t threads; uint64_t host_budget, device_budget;
                              uint64_t disk_budget; uint32_t held;  /* generations the host may lease at once (a renderer's shutter: 1) */
                              const vs_device *device; } vs_open_info;
typedef struct vs_world_info { void *timeline; /* engine-created timeline VkSemaphore or MTLSharedEvent */ } vs_world_info;
typedef struct vs_usage { const char *table, *name; uint32_t flags; } vs_usage;  /* buffer usages a host binds with */

typedef struct vs_page { uint64_t buffer, offset, bytes; } vs_page;  /* VkBuffer or MTLBuffer handle */
typedef struct vs_column { const char *table, *name; uint32_t type, lanes; uint64_t count;
                           const void *host;                   /* or NULL when device-resident */
                           const vs_page *pages; size_t n_pages; uint64_t ready; } vs_column; /* ready: timeline value */
/* Rigid events (0.3.0+): kind 0 fracture, 1 pair onset, 4 contact emission.
   For onset, N points a to b and linear_impulse is world N*s on b.
   frac interpolates between the preceding tick and tick. */
typedef struct vs_sample { int64_t tick; const char *time; /* "1001/24000" */ uint64_t generation;
                           const vs_column *columns; size_t count; const char *index_json;
                           /* New pack bytes and warnings for this tick, also described by the index. */
                           uint64_t pack_bytes; const char *const *warnings; size_t warning_count; } vs_sample;
typedef struct vs_callbacks { void *ctx;
  int (*sample)(void *ctx, const vs_sample *);    /* each requested tick; views valid only during the call */
  int (*progress)(void *ctx, const char *json);   /* between bounded chunks; nonzero cancels */
  int (*host_field)(void *ctx, const char *request, const float *xyz, size_t n, float *out); /* texture, fluid flow */
  vs_read_chunk read; /* tracks are streamed during advance, never held whole */
  vs_write_chunk write; /* Optional sink for new take blocks before sample. */
} vs_callbacks;

vs_world *vs_open(const vs_open_info *, vs_world_info *, vs_error *);
int  vs_load(vs_world *, const char *manifest, size_t, const char *scene, size_t,
             const vs_usage *, size_t, vs_read_chunk, void *ctx, vs_error *);    /* admission here */
/* Inclusive, forward only. Rigid CPU polls progress before every tick, including
   zero. Return nonzero there to stop before that tick, or from sample to stop
   after committing it. VS_CANCELLED preserves completed ticks and leases.
   Signal the callback through host state. Never race calls on one world.
   For a backward seek restore a fresh world. Lease IDs and generations are
   local to a world. After vs_close only vs_release is valid: leased data
   and the world live until the last release, which then frees the world
   (waiting, as vs_close does, for any host_wait on the host timeline). */
int  vs_advance(vs_world *, int64_t to_tick, const vs_callbacks *, vs_error *);
int  vs_lease(vs_world *, uint64_t generation, uint64_t *lease, vs_error *);   /* refused beyond `held` */
void vs_release(vs_world *, uint64_t lease, uint64_t host_wait);  /* reuse after host_timeline reaches host_wait */
/* Save between advances. Copy the returned JSON before the next save or close.
   Restore a trusted same-build checkpoint immediately after load. The reader
   serves both checkpoint packs and scene blocks. Advance emits tick+1 onward. */
int  vs_save(vs_world *, vs_write_chunk, void *ctx, const char **index_json, vs_error *);
int  vs_restore(vs_world *, const char *index_json, size_t, vs_read_chunk, void *ctx, vs_error *);
void vs_close(vs_world *);

#ifdef __cplusplus
}
#endif
