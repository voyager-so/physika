// SPDX-License-Identifier: MIT OR Apache-2.0
#include "state.h"
#include <Jolt/Physics/StateRecorder.h>

namespace physika::rigid {
namespace {
struct Recorder final : StateRecorder {
  core::Checkpoint &io;
  explicit Recorder(core::Checkpoint &stream) : io(stream) {}
  void WriteBytes(const void *p, size_t n) override { io.write(p, n); }
  void ReadBytes(void *p, size_t n) override { io.read(p, n); }
  bool IsEOF() const override { return false; }
  bool IsFailed() const override { return false; }
};
}

void Solver::checkpoint(core::Checkpoint &io, int tick, const Sample &sample) {
  auto &s = *state;
  io(s.breaks);
  io(s.closed_welds);
  io(s.releases);
  io(s.impacts);
  auto shard_bytes = s.shard_bytes;
  io(shard_bytes);
  if (io.reading()) io.admit(shard_bytes, 0, 1);
  s.glue->topology(io);
  // Reconstruct constraint slots and sampled shapes in authoring order.
  // No PhysicsSystem::Update, host sampling or effect emission on this path.
  if (io.reading()) {
    size_t broken = 0, cut = 0, split = 0;
    for (int k = 1; k <= tick; ++k) {
      sample(k);
      begin_frame(k - 1);
      // Each centre-of-mass delta adjusts local joint anchors. Preserve
      // the order and rounding of those adjustments, even for future joints.
      if (!s.resizing.empty())
        for (int j = 1; j <= s.settings.substeps; ++j)
          s.resize_step(float(j) / s.settings.substeps);
      // Recreate shard geometry from the exact local partition inputs.
      // Jolt restores velocities and sleep state after all slots exist.
      while (cut < s.impacts.size() && s.impacts[cut].tick == k) {
        s.glue->restore_splits(split);
        auto &hit = s.impacts[cut++];
        auto source = s.bodies.at(hit.parent).impact;
        io.require(bool(source));
        auto parts = fracture::partition(*source, hit.point, hit.energy);
        io.require(parts.size() >= 2);
        s.spawn(hit, parts);
        s.retire(hit.parent, hit.end);
        s.births.clear();
        s.glue->track_impacts();
      }
      while (broken < s.breaks.size() && s.breaks[broken].tick == k) {
        auto &c = s.cons.at(s.breaks[broken++].link);
        io.require(c.c && c.live);
        c.c->SetEnabled(false);
        c.live = false;
        s.filter->release(c.pair);
      }
    }
    for (auto link : s.closed_welds) {
      const auto &c = s.cons.at(link);
      io.require(c.c && !c.live && c.authored_fixed);
      s.filter->acquire(c.pair);
    }
    s.glue->restore_splits(split);
    io.require(cut == s.impacts.size() && shard_bytes == s.shard_bytes);
    io.require(broken == s.breaks.size() && s.next_release == s.releases.size());
  }
  for (auto i : s.kin) io(*s.bodies[i].samples);
  s.glue->checkpoint(io);
  io.match(core::hash({s.ids.data(), s.ids.size() * sizeof(BodyID)}));
  Recorder recorder(io);
  if (io.reading()) io.require(s.sys.RestoreState(recorder));
  else s.sys.SaveState(recorder);
  auto &locks = s.sys.GetBodyLockInterfaceNoLock();
  for (auto id : s.ids) {
    auto *body = locks.TryGetBody(id);
    io.require(body);
    // Jolt skips removed bodies. Their final poses still appear in pieces.
    if (!body->IsInBroadPhase()) {
      if (io.reading()) body->RestoreState(recorder);
      else body->SaveState(recorder);
    }
    bool invalid = body->IsCollisionCacheInvalid();
    io(invalid);
    if (io.reading() && invalid) s.sys.GetBodyInterfaceNoLock().InvalidateContactCache(id);
  }
  // End-only diagnostics are provisional when extending an earlier bake.
  io(s.stats.broken);
  io(s.stats.recoveries);
  io.array(s.stats.emitted_chips.data(), s.stats.emitted_chips.size());
  for (auto *set : {&s.stats.outside, &s.stats.fast_kinematic, &s.stats.capped_velocity, &s.stats.moving}) {
    std::vector<size_t> ids(set->ids.begin(), set->ids.end());
    io(ids);
    if (io.reading()) set->ids = {ids.begin(), ids.end()};
  }
  if (io.reading() && tick < s.settings.f1) s.stats.moving.ids.clear();
}
}
