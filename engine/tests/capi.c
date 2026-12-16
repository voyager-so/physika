// SPDX-License-Identifier: MIT OR Apache-2.0
/* A C host using only the installed ABI. Run in tests/break.vsim. */
#include "physika.h"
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

static void load(Host *h, unsigned threads, uint64_t budget) {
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

typedef struct {
  unsigned char bytes[16384];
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

static void resume(Host *reference) {
  Host src = {0}, dst = {0};
  Store store = {0};
  vs_error err;
  const char *index;
  load(&src, 1, 0);
  CHECK(vs_advance(src.world, 1, NULL, &err) == VS_OK);
  CHECK(vs_save(src.world, save_chunk, &store, &index, &err) == VS_OK);
  char copy[4096];
  CHECK(store.size && strlen(index) < sizeof copy);
  memcpy(copy, index, strlen(index)+1);
  vs_close(src.world);
  load(&dst, 4, 0);
  store.bytes[0] ^= 1;
  CHECK(vs_restore(dst.world, copy, strlen(copy), restore_chunk, &store, &err) == VS_ERROR);
  store.bytes[0] ^= 1;
  CHECK(vs_restore(dst.world, copy, strlen(copy), restore_chunk, &store, &err) == VS_OK);
  vs_callbacks cb = {reference, continued};
  CHECK(vs_advance(dst.world, 2, &cb, &err) == VS_CANCELLED);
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

int main(void) {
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
