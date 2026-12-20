// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "capi/cli.h"
#include "core/vsim/blocks.h"
#include "solvers/smoke/module.h"
#include "vdb.h"
#include <future>

namespace physika::vdb {
// The C API's host columns expire on return from sample(). Own at most
// one snapshot, and drain it before taking the next or saving a checkpoint.
struct Sequence {
  struct Grid {
    double pitch;
    std::optional<Domain> domain;
  };
  std::map<std::string, Grid> grids;
  std::filesystem::path root;
  unsigned threads = 1;
  vs_world *world = nullptr;
  std::filesystem::path destination;
  std::future<void> pending;
  std::vector<std::filesystem::path> unpublished;

  ~Sequence() {
    if (pending.valid())
      pending.wait();
    std::error_code ignored;
    for (auto &path : unpublished)
      std::filesystem::remove(path, ignored);
  }

  void open(vs_world &w, const std::filesystem::path &take,
            const std::string &manifest, unsigned n) {
    world = &w;
    threads = n;
    root = take / "vdb";
    core::vsim::Json json(manifest);
    json.root()["grids"].items([&](std::string name, core::vsim::Value grid) {
      auto dot = name.find('.');
      if ((name.substr(0, dot) != "dust" && name.substr(0, dot) != "fire") ||
          dot == name.npos || dot + 1 == name.size() ||
          name.find_first_not_of("0123456789", dot + 1) != name.npos)
        return;
      grids[name].pitch = grid["h"].real();
      std::filesystem::create_directories(root / name);
    });
    size_t fire = 0;
    if (!grids.empty())
      json.root()["intent"].each([&](core::vsim::Value record) {
        if (record["kind"].str() != "fire")
          return;
        auto name = "fire." + std::to_string(fire++);
        if (record.has("flame_range") &&
            !json.root()["grids"][name.c_str()]["clip"].null()) {
          auto range = record["flame_range"].vec<std::array<float, 2>>();
          grids.at(name).domain = Domain{range[0], range[1]};
        }
      });
    // Reserve before any rename. Moving a path into an existing slot cannot
    // throw.
    unpublished.reserve(grids.size());
  }

  static std::string filename(int64_t tick) {
    return core::vsim::pack_name(tick) + ".vdb";
  }

  void resume(const std::filesystem::path &source, int64_t last) {
    for (auto &[name, grid] : grids)
      for (int64_t k = 0; k <= last; ++k) {
        auto frame = source / "vdb" / name / filename(k);
        cli::charge_output(*world, std::filesystem::file_size(frame));
        std::filesystem::copy_file(frame, root / name / filename(k));
      }
  }

  void finish() {
    if (!pending.valid())
      return;
    auto tmp = destination;
    tmp += ".tmp";
    try {
      pending.get();
      cli::charge_output(*world, std::filesystem::file_size(tmp));
      std::filesystem::rename(tmp, destination);
      unpublished.push_back(std::move(destination));
    } catch (...) {
      std::error_code ignored;
      std::filesystem::remove(tmp, ignored);
      throw;
    }
  }

  void submit(const vs_sample &sample) {
    if (grids.empty())
      return;
    core::vsim::Json index(sample.index_json);
    for (auto &[name, grid] : grids) {
      finish();
      std::vector<Key> keys;
      std::vector<Field> fields;
      for (size_t i = 0; i < sample.count; ++i) {
        auto &col = sample.columns[i];
        if (name != col.table)
          continue;
        std::string field = col.name;
        if (field != "keys" && field != "density" && field != "temperature" &&
            !(grid.domain && field == "fuel") && field != "front" && field != "flame" && field != "vel" && field != "color")
          continue;
        core::vsim::check(!col.count || col.host, "volume host column");
        if (field == "keys") {
          keys.resize(col.count);
          if (col.count)
            std::memcpy(keys.data(), col.host, col.count * sizeof(Key));
        } else {
          Field f{field == "vel" ? "velocity" : field,
                  col.lanes,
                  {}};
          auto p = static_cast<const float *>(col.host);
          if (col.count)
            f.values.assign(p, p + col.count * col.lanes);
          fields.push_back(std::move(f));
        }
      }
      destination = root / name / filename(sample.tick);
      auto tmp = destination;
      tmp += ".tmp";
      auto signature = index.root()["grids"][name.c_str()]["hash"].str();
      signature.append(reinterpret_cast<const char *>(&grid.pitch),
                       sizeof grid.pitch);
      if (grid.domain) {
        auto d = *grid.domain;
        for (float value : {d.low, d.high})
          signature.append(reinterpret_cast<const char *>(&value), sizeof value);
      }
      auto digest = core::hex(core::hash({signature.data(), signature.size()}));
      pending = std::async(std::launch::async, [tmp, digest, domain = grid.domain, pitch = grid.pitch,
                                                n = threads,
                                                limit = cli::disk_left(*world),
                                                keys = std::move(keys),
                                                fields = std::move(fields)]() mutable {
        try {
          if (domain) domain->map(fields);
          write(tmp, pitch, keys, fields, n, digest, limit);
        } catch (const BudgetExceeded &) {
          throw core::Error("world.disk", "VDB exceeds disk budget",
                            "Increase disk budget or reduce tick count");
        }
      });
    }
  }
};
} // namespace physika::vdb
