// SPDX-License-Identifier: MIT OR Apache-2.0
/* A C host using only the installed ABI. Run in tests/break.vsim. */
#include "physika.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%d: %s\n", __LINE__, #x); exit(1); } } while (0)
#define PIECE (UINT64_C(3) << 48)
#define LINK (UINT64_C(1) << 48)

typedef struct {
  vs_world *world;
  FILE *pack;
  int samples, breaks, writes, refuse_write;
  uint64_t bytes;
  float poses[3][7];
  const float *held;
  uint64_t lease, serial;
} Host;

static int read_block(void *ctx, const vs_ref *r, void *dst) {
  FILE *file = ((Host *)ctx)->pack;
  return strcmp(r->pack, "scene") || r->offset > 65536 || fseek(file, (long)r->offset, SEEK_SET) ||
         fread(dst, 1, r->bytes, file) != r->bytes;
}

static int write_block(void *ctx, const vs_ref *r, const void *src) {
  Host *h = ctx;
  CHECK(src && r->bytes && r->bytes <= 1048576 && strlen(r->pack) == 6);
  CHECK(r->pack[5] == '0' + h->samples);
  if (h->refuse_write && h->samples) return 1;
  ++h->writes;
  h->bytes += r->bytes;
  return 0;
}

static const vs_column *column(const vs_sample *s, const char *table, const char *name,
                               uint32_t type, uint32_t lanes) {
  for (size_t i = 0; i < s->count; ++i) {
    const vs_column *c = s->columns + i;
    if (!strcmp(c->table, table) && !strcmp(c->name, name)) {
      CHECK(c->type == type && c->lanes == lanes && (!c->count || c->host));
      CHECK(!c->pages && !c->n_pages && !c->ready);
      return c;
    }
  }
  CHECK(0);
  return NULL;
}

static int sample(void *ctx, const vs_sample *s) {
  Host *h = ctx;
  const char *times[] = {"0", "1/10", "1/5"};
  CHECK(s->tick == h->samples && s->tick < 3 && !strcmp(s->time, times[s->tick]));
  CHECK(s->generation > h->serial && strstr(s->index_json, "\"pieces\""));
  CHECK(!s->warning_count && (s->tick || (s->pack_bytes && (!h->writes || s->pack_bytes == h->bytes))));
  h->serial = s->generation;
  const vs_column *ids = column(s, "pieces", "id", VS_U64, 1);
  const uint64_t *id = ids->host;
  CHECK(ids->count == 2 && id[0] == PIECE && id[1] == PIECE+1);
  const vs_column *p = column(s, "pieces", "P", VS_F32, 3);
  const vs_column *q = column(s, "pieces", "orient", VS_F32, 4);
  CHECK(p->count == 2 && q->count == 2);
  memcpy(h->poses[s->tick], p->host, 3*sizeof(float));
  memcpy(h->poses[s->tick]+3, q->host, 4*sizeof(float));
  const vs_column *kinds = column(s, "events", "kind", VS_U32, 1);
  const vs_column *links = column(s, "events", "link", VS_U64, 1);
  CHECK(links->count == kinds->count);
  for (uint64_t i = 0; i < kinds->count; ++i) {
    if (((const uint32_t *)kinds->host)[i] == 0) {
      CHECK(((const uint64_t *)links->host)[i] == LINK && s->tick == 1);
      ++h->breaks;
    }
  }

  vs_error err;
  CHECK(vs_advance(h->world, 2, NULL, &err) == VS_ERROR);
  if (!s->tick) {
    CHECK(vs_lease(h->world, s->generation, &h->lease, &err) == VS_OK);
    h->held = p->host;
  } else {
    uint64_t extra;
    CHECK(vs_lease(h->world, s->generation, &extra, &err) == VS_ERROR);
    CHECK(err.code == VS_LEASE && strstr(err.json, "world.lease_limit"));
    CHECK(!memcmp(h->held, h->poses[0], 3*sizeof(float)));
    if (s->tick == 2) {
      vs_release(h->world, h->lease, 0);
      CHECK(vs_lease(h->world, s->generation, &h->lease, &err) == VS_OK);
    }
  }
  return ++h->samples == 1; /* cancel once, then continue without repeating zero */
}

static int stop(void *ctx, const char *json) {
  CHECK(ctx && json && *json);
  return 1;
}

static void load_scene(Host *h, unsigned threads, uint64_t budget, int extend) {
  vs_open_info info = {VS_ABI, threads, 0, 0, budget, 1, NULL};
  vs_world_info out;
  vs_error err;
  h->world = vs_open(&info, &out, &err);
  CHECK(h->world && !out.timeline && !err.json);
  h->pack = fopen("packs/scene.pack", "rb");
  FILE *m = fopen("manifest.json", "rb"), *s = fopen("scene.json", "rb");
  CHECK(h->pack && m && s);
  char manifest[16384], scene[16384];
  size_t a = fread(manifest, 1, sizeof manifest, m), b = fread(scene, 1, sizeof scene, s);
  CHECK(feof(m) && feof(s));
  fclose(m);
  fclose(s);
  // Neither mutations nor unbound state reads can reach the evaluator.
  const char *invalid[] = {"p.velocity = float3(0)", "inputs.missing", "bodies.other.velocity",
                           "float3(1,2)", "float3(0); discard", "p.dt"};
  CHECK(a < sizeof manifest);
  manifest[a] = 0;
  if (extend) {
    char *ticks = strstr(manifest, "\"ticks\":2");
    CHECK(ticks && a + 3 < sizeof manifest);
    ticks += strlen("\"ticks\":");
    memmove(ticks + 4, ticks + 1, strlen(ticks + 1) + 1);
    memcpy(ticks, "1000", 4);
    a += 3;
  }
  for (size_t i=0; !strstr(manifest,"\"forces\"") && i<sizeof(invalid)/sizeof(*invalid); ++i) {
    char rejected[18000];
    int n = snprintf(rejected,sizeof rejected,
      "{\"forces\":[{\"targets\":[\"844424930131968\"],\"force\":\"%s\","
      "\"torque\":\"float3(0)\",\"bodies\":{},\"inputs\":{}}],%.*s",
      invalid[i],(int)a-1,manifest+1);
    CHECK(n>0 && (size_t)n<sizeof rejected);
    CHECK(vs_load(h->world,rejected,(size_t)n,scene,b,NULL,0,read_block,h,&err)==VS_ERROR);
    CHECK(err.code==VS_INVALID && strstr(err.json,"rigid.program"));
  }
  vs_usage usage = {"pieces", "P", VS_VERTEX};
  CHECK(vs_load(h->world, manifest, a, scene, b, &usage, 1, NULL, h, &err) == VS_ERROR);
  CHECK(err.code == VS_UNSUPPORTED);
  CHECK(vs_load(h->world, manifest, a, scene, b, NULL, 0, NULL, h, &err) == VS_ERROR);
  CHECK(err.code == VS_IO);
  if (vs_load(h->world, manifest, a, scene, b, NULL, 0, read_block, h, &err)) {
    fprintf(stderr, "%s\n", err.json);
    exit(1);
  }
  fclose(h->pack);
  memset(manifest, 0, sizeof manifest);
  memset(scene, 0, sizeof scene);
  CHECK(vs_save(h->world, NULL, h, NULL, &err) == VS_ERROR && err.code == VS_INVALID);
  CHECK(vs_restore(h->world, "{}", 2, NULL, h, &err) == VS_ERROR && err.code == VS_INVALID);
}

static void load(Host *h, unsigned threads, uint64_t budget) {
  load_scene(h, threads, budget, 0);
}

typedef struct {
  unsigned char bytes[16384];
  Host *scene;
  size_t size;
} Store;

static int save_chunk(void *ctx, const vs_ref *r, const void *src) {
  Store *store = ctx;
  CHECK(!strcmp(r->pack, "checkpoint-000001"));
  CHECK(r->offset == store->size && r->bytes <= sizeof(store->bytes) - store->size);
  memcpy(store->bytes + store->size, src, r->bytes);
  store->size += r->bytes;
  return 0;
}

static int restore_chunk(void *ctx, const vs_ref *r, void *dst) {
  Store *store = ctx;
  if (store->scene && !strcmp(r->pack,"scene")) return read_block(store->scene,r,dst);
  CHECK(!strcmp(r->pack, "checkpoint-000001"));
  CHECK(r->offset <= store->size && r->bytes <= store->size - r->offset);
  memcpy(dst, store->bytes + r->offset, r->bytes);
  return 0;
}

static int continued(void *ctx, const vs_sample *s) {
  const Host *reference = ctx;
  CHECK(s->tick == 2 && s->generation == 3);
  CHECK(!memcmp(column(s, "pieces", "P", VS_F32, 3)->host, reference->poses[2], 3*sizeof(float)));
  CHECK(!memcmp(column(s, "pieces", "orient", VS_F32, 4)->host, reference->poses[2]+3, 4*sizeof(float)));
  CHECK(!column(s, "events", "kind", VS_U32, 1)->count);
  CHECK(*(const int64_t *)column(s, "links", "broken", VS_I64, 1)->host == 1);
  return 1;
}

/* Simulate a jump arriving just after the worker polls for tick 2.
   Count actual ticks instead of imposing a machine-dependent time limit. */
static int superseded(void *ctx, const char *json) {
  Host *h = ctx;
  CHECK(json && *json);
  return h->samples != 0;
}

static int in_flight(void *ctx, const vs_sample *s) {
  Host *h = ctx;
  vs_error err;
  CHECK(s->tick == 2 && ++h->samples == 1);
  CHECK(vs_lease(h->world, s->generation, &h->lease, &err) == VS_OK);
  h->held = column(s, "pieces", "P", VS_F32, 3)->host;
  return 0;
}

static void resume(Host *reference) {
  Host src = {0}, dst = {0};
  Store store = {0};
  vs_error err;
  const char *index;
  load_scene(&src, 1, 0, 1);
  CHECK(vs_advance(src.world, 1, NULL, &err) == VS_OK);
  CHECK(vs_save(src.world, save_chunk, &store, &index, &err) == VS_OK);
  char copy[4096];
  CHECK(store.size && strlen(index) < sizeof copy);
  memcpy(copy, index, strlen(index)+1);
  vs_callbacks stale = {&src, in_flight, superseded};
  CHECK(vs_advance(src.world, 1000, &stale, &err) == VS_CANCELLED && src.samples == 1);
  CHECK(vs_advance(src.world, 2, &stale, &err) == VS_OK);
  CHECK(vs_restore(src.world, copy, strlen(copy), restore_chunk, &store, &err) == VS_ERROR);
  load_scene(&dst, 4, 0, 1);
  store.bytes[0] ^= 1;
  CHECK(vs_restore(dst.world, copy, strlen(copy), restore_chunk, &store, &err) == VS_ERROR);
  store.bytes[0] ^= 1;
  CHECK(vs_restore(dst.world, copy, strlen(copy), restore_chunk, &store, &err) == VS_OK);
  vs_callbacks cb = {reference, continued};
  CHECK(vs_advance(dst.world, 2, &cb, &err) == VS_CANCELLED);
  CHECK(!memcmp(src.held, reference->poses[2], 3*sizeof(float)));
  vs_release(src.world, src.lease, 0);
  vs_close(src.world);
  vs_close(dst.world);
}

static void bake(Host *h, unsigned threads, uint64_t budget) {
  load(h, threads, budget);
  vs_error err;
  vs_callbacks cb = {h, sample, stop, NULL, NULL, threads == 1 ? write_block : NULL};
  CHECK(vs_advance(h->world, 2, &cb, &err) == VS_CANCELLED && !h->samples);
  cb.progress = NULL;
  CHECK(vs_advance(h->world, 2, &cb, &err) == VS_CANCELLED && h->samples == 1);
  CHECK(vs_advance(h->world, 0, &cb, &err) == VS_OK && h->samples == 1);
  if (budget || h->refuse_write) {
    CHECK(vs_advance(h->world, 2, &cb, &err) == VS_ERROR);
    CHECK(err.code == (budget ? VS_BUDGET : VS_IO));
    CHECK(!budget || h->bytes <= budget);
    CHECK(vs_advance(h->world, 2, &cb, &err) == VS_ERROR);
    vs_release(h->world, h->lease, 0);
    vs_close(h->world);
    return;
  }
  CHECK(vs_advance(h->world, 2, &cb, &err) == VS_OK && h->samples == 3);
  CHECK(vs_advance(h->world, 1, &cb, &err) == VS_ERROR);
  CHECK(h->breaks == 1 && (threads != 1 || h->writes > 0));
  CHECK(h->poses[0][2] == 2 && h->poses[1][2] < 2 && h->poses[2][2] < h->poses[1][2]);
  vs_release(h->world, h->lease, 0);
  vs_close(h->world);
}

/* Offset compound, COM one metre along X. A pure torque threshold
 * releases the fixed joint even with infinite force capacity. Tick two
 * combines an x-gradient field with a ramped force and torque. */
static int loads(void *ctx, const vs_sample *s) {
  Host *h = ctx;
  CHECK(s->tick == h->samples++);
  const float *v = column(s,"pieces","v",VS_F32,3)->host;
  const float *w = column(s,"pieces","w",VS_F32,3)->host;
  const vs_column *events = column(s,"events","linear_impulse",VS_F32,3);
  if (s->tick==2) {
    CHECK(!events->count);
    // Two grid evaluations at COM x=1 and x=1.005, midpoint load samples,
    // and program force y=t and torque z=1 after release.
    CHECK(v[0]>.20049f && v[0]<.20051f && v[1]>.4149f && v[1]<.4151f && v[2]==-1.5f);
    CHECK(w[2]>1.4999f && w[2]<1.5001f);
  }
  if (!s->tick) CHECK(v[0]==1 && v[1]==0 && w[2]==3);
  if (s->tick==1) {
    CHECK(events->count==1);
    const float *j = events->host;
    const float *l = column(s,"events","angular_impulse",VS_F32,3)->host;
    const float *p = column(s,"events","P",VS_F32,3)->host;
    const float *n = column(s,"events","N",VS_F32,3)->host;
    CHECK(j[0]>.999f && j[0]<1.001f && j[1]==0 && j[2]==-.5f);
    CHECK(l[0]==0 && l[1]==0 && l[2]>.549f && l[2]<.551f);
    CHECK(p[0]==1 && p[1]==0 && p[2]==2);
    CHECK(n[0]>.894f && n[0]<.895f && n[1]==0 && n[2]<-.447f && n[2]>-.448f);
    CHECK(*(const uint64_t *)column(s,"events","link",VS_U64,1)->host==LINK);
    CHECK(*(const int64_t *)column(s,"events","tick",VS_I64,1)->host==1);
    CHECK(*(const float *)column(s,"events","frac",VS_F32,1)->host==.5f);
    CHECK(*(const int64_t *)column(s,"links","broken",VS_I64,1)->host==1);
  }
  return 0;
}

// Three 2 kg solid spheres start at the floor at -2 m/s. In each 10 ms
// step gravity adds -.1 m/s. A rolls on the floor, B rebounds at +2 m/s
// and returns after 41 steps. C's .18 m/s rebound never leaves the
// speculative range but opens a 2.6 mm gap and returns within tick 1.
// The checkpoint lies inside A's and C's resting episodes.
static int impacts(void *ctx, const vs_sample *s) {
  Host *h = ctx;
  CHECK(s->tick == h->samples++);
  const vs_column *kind = column(s,"events","kind",VS_U32,1);
  // All three pairs begin inside an episode. Only the two returns fire.
  CHECK(kind->count == (s->tick == 0 ? 0 : 1));
  for (uint64_t i = 0; i < kind->count; ++i) {
    int body = s->tick == 2 ? 1 : 2;
    float x = s->tick == 2 ? 3.f : -3.f;
    float down = s->tick == 2 ? 8.2f : .2f;
    CHECK(((const uint32_t *)kind->host)[i] == 1);
    CHECK(((const uint64_t *)column(s,"events","a",VS_U64,1)->host)[i] == PIECE + body);
    CHECK(((const uint64_t *)column(s,"events","b",VS_U64,1)->host)[i] == PIECE + 3);
    CHECK(((const int64_t *)column(s,"events","tick",VS_I64,1)->host)[i] == s->tick);
    float frac = ((const float *)column(s,"events","frac",VS_F32,1)->host)[i];
    CHECK(frac == (s->tick == 2 ? 16.f / 25 : 4.f / 25));
    const float *p = (const float *)column(s,"events","P",VS_F32,3)->host + 3*i;
    const float *n = (const float *)column(s,"events","N",VS_F32,3)->host + 3*i;
    const float *j = (const float *)column(s,"events","linear_impulse",VS_F32,3)->host + 3*i;
    CHECK(fabsf(p[0]-x) < 1e-5f && fabsf(p[1]) < 1e-5f && fabsf(p[2]) < 1e-5f);
    CHECK(fabsf(n[0]) < 1e-5f && fabsf(n[1]) < 1e-5f && fabsf(n[2]+1) < 1e-5f);
    CHECK(fabsf(j[0]) < 1e-5f && fabsf(j[1]) < 1e-5f);
    CHECK(fabsf(j[2] + down) < 3e-5f);
    float magnitude = ((const float *)column(s,"events","impulse",VS_F32,1)->host)[i];
    CHECK(fabsf(magnitude - down) < 3e-5f);
  }
  return 0;
}

// Seven independent dynamic B / static A pairs, dynamic rows first.
// The first pass records all poses, the second resumes with different workers.
static float joint_poses[14 * 7];
static int joints(void *ctx, const vs_sample *s) {
  Host *h = ctx;
  CHECK(s->tick == h->samples++);
  if (s->tick != 2) return 0;
  const float *p = column(s,"pieces","P",VS_F32,3)->host;
  const float *q = column(s,"pieces","orient",VS_F32,4)->host;
  // Separations 3 and .5 converge to opposite ends of [1,2].
  CHECK(p[0] > 1.999f && p[0] < 2.001f && p[6] > .999f && p[6] < 1.001f);
  // From outside the cone, quaternion components converge to sin(limit/2).
  CHECK(q[4*4+1] > .149f && q[4*4+1] < .150f); // Y .3
  CHECK(q[6*4+2] > .247f && q[6*4+2] < .248f); // Z .5
  CHECK(q[8*4] < -.099f && q[8*4] > -.101f);   // X -.2
  // Fixed: Rz(1.1 - .5), P = (1,50,0) - Rz(.6) * (0,1,0).
  CHECK(q[10*4+2] > .293f && q[10*4+2] < .298f);
  CHECK(p[30] > 1.56f && p[30] < 1.57f && p[31] > 49.17f && p[31] < 49.18f);
  // X spring and twist spring settle at .75 m and .35 rad.
  CHECK(p[36] > .749f && p[36] < .751f && q[48] > .174f && q[48] < .175f);
  if (h->serial) {
    CHECK(!memcmp(joint_poses, p, 42*sizeof(float)));
    CHECK(!memcmp(joint_poses+42, q, 56*sizeof(float)));
  } else {
    memcpy(joint_poses, p, 42*sizeof(float));
    memcpy(joint_poses+42, q, 56*sizeof(float));
    h->serial = 1;
  }
  return 0;
}

void concurrent(void (*run)(void));

static void close_with_lease(void) {
  Host h = {0};
  load(&h, 4, 0);
  vs_error err;
  vs_callbacks cb = {&h, sample, NULL, NULL, NULL, NULL};
  CHECK(vs_advance(h.world, 2, &cb, &err) == VS_CANCELLED);
  CHECK(vs_advance(h.world, 1, &cb, &err) == VS_OK && h.samples == 2);
  vs_close(h.world);
  CHECK(!memcmp(h.held, h.poses[0], 3*sizeof(float)));
  vs_release(h.world, h.lease, 0);
}

int main(int argc, char **argv) {
  if (argc == 2 && !strcmp(argv[1], "concurrent")) {
    close_with_lease(); /* alone first, so a checked build reports it cleanly */
    concurrent(close_with_lease);
    return 0;
  }
  if (argc==2 && (!strcmp(argv[1],"loads") || !strcmp(argv[1],"joints") || !strcmp(argv[1],"events"))) {
    Host h = {0};
    vs_error error;
    load(&h, 2, 0);
    h.pack = fopen("packs/scene.pack", "rb");
    CHECK(h.pack);
    vs_callbacks cb = {&h, !strcmp(argv[1],"loads") ? loads : !strcmp(argv[1],"events") ? impacts : joints, NULL, NULL, read_block, NULL};
    if (vs_advance(h.world,2,&cb,&error)) {
      fprintf(stderr,"%s\n",error.json);
      return 1;
    }
    CHECK(h.samples==3);
    // Resume at the intermediate tick, changing worker count.
    Host restored = {0};
    Store store = {0};
    const char *index;
    vs_close(h.world);
    load(&restored, 1, 0);
    vs_callbacks read = {&h, NULL, NULL, NULL, read_block, NULL};
    CHECK(vs_advance(restored.world, 1, &read, &error) == VS_OK);
    CHECK(vs_save(restored.world, save_chunk, &store, &index, &error) == VS_OK);
    FILE *pack = h.pack;
    load(&h, 4, 0);
    h.pack = pack;
    store.scene = &h;
    h.samples = 2;
    CHECK(vs_restore(h.world, index, strlen(index), restore_chunk, &store, &error) == VS_OK);
    vs_close(restored.world);
    CHECK(vs_advance(h.world, 2, &cb, &error) == VS_OK && h.samples==3);
    fclose(h.pack);
    vs_close(h.world);
    return 0;
  }
  vs_error err;
  vs_open_info info = {VS_ABI, 0, 0, 0, 0, 0, NULL};
  CHECK(!vs_open(&info, NULL, &err) && err.code == VS_INVALID && err.json);
  vs_device device = {0};
  info.threads = 1;
  info.device = &device;
  CHECK(!vs_open(&info, NULL, &err) && err.code == VS_UNSUPPORTED);
  Host a = {0}, b = {0};
  bake(&a, 1, 0);
  bake(&b, 4, 0);
  resume(&a);
  Host limited = {0}, failed = {0};
  failed.refuse_write = 1;
  bake(&failed, 1, 0);
  bake(&limited, 1, a.bytes - 1);
  CHECK(!memcmp(a.poses, b.poses, sizeof a.poses));
  return 0;
}
