// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sparse.h"
#include "sparse_build.h"

namespace physika::core {
namespace {
using namespace gpu;
constexpr uint32_t threads = 64, bindings = 8;
enum Pass : uint32_t { merge, mark, scan, measure, compact, clear, insert, hash_slots, neighbours };
constexpr const char *names[] = {"merge", "mark", "scan", "measure", "compact",
                                  "clear", "insert", "hash", "neighbours"};

class SparseGrid final : public Sparse {
  GridDecl grid;
  uint32_t candidates, slots = 1, batch;
  std::string prefix;
  Plan arrays;

 public:
  SparseGrid(const GridDecl &g, uint32_t cap, const Limits &limits)
      : grid(g), candidates(cap), batch(std::min(4096u, limits.groups[0]) * threads),
        prefix(g.name + "/_sparse/") {
    if (!batch || limits.bindings < bindings || g.capacity > UINT32_MAX / 512)
      throw Error("sparse.layout", "Unsupported grid capacity or device limits",
                  "Reduce tile count or use a device with eight storage bindings", g.name);
    // Reuse Grid's schema checks without reserving any simulation storage.
    auto schema = g;
    schema.capacity = 0;
    Grid validated(std::move(schema));
    while (slots < 2*g.capacity) slots *= 2;
    Role keys = PUBLISHED;
    for (auto &f : g.fields) {
      auto &c = f.column;
      if (c.roles & STATE) keys = BOTH;
      Array a{g.name + "/" + c.name, g.capacity, uint32_t(512*c.stride()), Role(c.roles)};
      layout(a, limits, 0);
      arrays.push_back(a);
    }
    auto add = [&](std::string name, uint32_t n, uint32_t stride, Role role = SCRATCH) {
      Array a{std::move(name), n, stride, role};
      if (layout(a, limits, 0).pages > 1)
        throw Error("sparse.layout", "Sparse directory or sort buffer exceeds binding range",
                    "Reduce tile or candidate capacity", a.name);
      arrays.push_back(a);
    };
    add(g.name + "/keys", g.capacity, 12, keys);
    add(g.name + "/nbrs0", g.capacity, 12, PUBLISHED);
    add(g.name + "/nbrs1", g.capacity, 12, PUBLISHED);
    add(g.name + "/lookup", slots, 8, PUBLISHED);
    add(prefix + "size", 1, 8, keys);
    add(prefix + "args", 1, 20);
    add(prefix + "unused", 1, 12);
    for (auto suffix : {"0", "1"}) {
      add(prefix + "keys" + suffix, cap, 12);
      add(prefix + "rank" + suffix, cap, 4);
    }
  }

  Plan plan() const override { return arrays; }
  uint64_t uploads() const override {
    auto runs = [&](uint32_t n) -> uint64_t { return (n + batch - 1) / batch; };
    uint64_t passes = 2; // mark and compact
    for (uint32_t w = 1; w < candidates; w *= 2) passes += 2;
    auto rows = std::min(candidates, grid.capacity);
    uint32_t live_slots = 1;
    while (live_slots < 2 * rows) live_slots *= 2;
    return 20 * (passes*runs(candidates) + 1 + 2*runs(live_slots) + 3*runs(rows));
  }
  DeviceGrid bind(const Views &views) const override {
    auto get = [&](const std::string &name) -> const View & { return views.at(grid.name + "/" + name); };
    Directory d{get("keys"), get("nbrs0"), get("nbrs1"), get("lookup"),
                views.at(prefix + "size").pages.at(0)};
    Views fields;
    for (auto &f : grid.fields) fields.emplace(f.column.name, get(f.column.name));
    return {grid.h, std::move(d), std::move(fields), grid.clip};
  }

  void rebuild(Step &step, const Candidates &in, const Directory &out, Page required) const override {
    auto scratch = [&](const char *name) -> const View & { return step.next.at(prefix + name); };
    const auto unused = scratch("unused").pages.at(0);
    auto page = [&](const View &v) {
      if (v.pages.size() > 1 || (v.capacity && v.pages.empty()))
        throw Error("sparse.layout", "Expected one device page", "Check sparse plan", grid.name);
      return v.capacity ? v.pages.front() : unused;
    };
    // The input view may bound a live prefix of the admitted candidate
    // buffer. The shader checks the produced count against this same bound.
    const auto bound = uint32_t(std::min<uint64_t>(candidates, in.origins.capacity));
    if ((bound && in.origins.stride != 12) || (bound && page(in.origins).bytes < 12ull * bound))
      throw Error("sparse.layout", "Candidate buffer does not match plan", "Check origin capacity", grid.name);
    Page src = page(in.origins), ranks = unused, table = unused;
    auto dispatch = [&](Pass pass, uint32_t n, Page dst, uint32_t width = 0) {
      for (uint32_t base = 0; base < n; base += batch) {
        uint32_t args[] = {pass, width, base, bound, grid.capacity};
        step.upload(scratch("args"), {args, sizeof args});
        auto units = std::min(batch, n-base);
        Dispatch work{"sparse_build", {(units+threads-1)/threads,1,1},
                      {page(scratch("args")), in.count, src, ranks, table, dst, out.size, required}};
        step.chunks.push_back({std::string("sparse.") + names[pass], units,
                               {Barrier{}, std::move(work), Barrier{}}});
      }
    };
    uint32_t ping = 0;
    for (uint32_t w = 1; w < bound; w *= 2) {
      auto next = page(scratch(ping ? "keys1" : "keys0"));
      dispatch(merge, bound, next, w);
      src = next;
      ping ^= 1;
    }
    auto rank = page(scratch("rank0"));
    dispatch(mark, bound, rank);
    ranks = rank;
    ping = 1;
    for (uint32_t w = 1; w < bound; w *= 2) {
      auto next = page(scratch(ping ? "rank1" : "rank0"));
      dispatch(scan, bound, next, w);
      ranks = next;
      ping ^= 1;
    }
    dispatch(measure, 1, unused);
    dispatch(compact, bound, page(out.keys));
    src = page(out.keys);
    auto lookup = page(out.lookup);
    auto rows = std::min(bound, grid.capacity);
    uint32_t live_slots = 1;
    while (live_slots < 2 * rows) live_slots *= 2;
    dispatch(clear, live_slots, lookup);
    dispatch(insert, rows, lookup);
    dispatch(hash_slots, live_slots, lookup);
    table = lookup;
    dispatch(neighbours, rows, page(out.nbrs0), 0);
    dispatch(neighbours, rows, page(out.nbrs1), 3);
  }
};
} // namespace

gpu::Kernel Sparse::kernel() {
  return {"sparse_build", embedded::sparse_build, {threads,1,1}, bindings};
}

std::unique_ptr<Sparse> sparse(const GridDecl &grid, uint32_t capacity, const gpu::Limits &limits) {
  return std::make_unique<SparseGrid>(grid, capacity, limits);
}
} // namespace physika::core
