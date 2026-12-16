// SPDX-License-Identifier: MIT OR Apache-2.0
#include "state.h"
#include "core/effects.h"
#include "solvers/dust/sweep.h"
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/RayCast.h>

namespace physika::rigid {
namespace {
Vec3 vec(dust::XYZ v) { return Vec3(v[0], v[1], v[2]); }
dust::XYZ xyz(Vec3 v) { return {v.GetX(), v.GetY(), v.GetZ()}; }
}

void Solver::State::emit_chips(size_t first) {
  if (first == glue->events.size()) return;
  std::vector<dust::Event> events(glue->events.begin() + first, glue->events.end());
  dust::prepare(events);
  auto &live = chips;
  auto random = [&] { return float(chip_rng() >> 8) / 16777216.f; };
  auto signed_random = [&] { return 2 * random() - 1; };
  // Function argument evaluation order differs across C++ compilers.
  auto random_vector = [&] {
    float z = signed_random();
    float y = signed_random();
    return Vec3(signed_random(), y, z);
  };
  Vec3 gravity = sys.GetGravity();
  Vec3 up = (-gravity).NormalizedOr(Vec3::sAxisZ());
  // Only project actual overlaps, along their minimum separating axis.
  // The tracer is the foot of the rendered chip.
  SphereShape foot(.0005f);
  foot.SetEmbedded();
  auto statics_only = SpecifiedBroadPhaseLayerFilter(BPLayers::NON_MOVING);
  auto emit = [&](dust::Event &e, float amount) {
    auto &m = effects::debris_profiles[e.material];
    bool bond = e.closing < 0;
    float yield = bond ? 1.f : std::clamp((e.closing - 2.5f) * .08f, 0.f, 1.f);
    if (!yield) return;
    int count = int(amount * m.count * yield + random());
    if (!count) return;
    if (live.size() + count > (1u << 20))
      throw BudgetError("debris.memory", (live.size() + count) * sizeof(live.front()), "over one million moving chips, reduce debris amount");
    Vec3 origin = vec(e.position);
    bool clear = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
      ClosestHitCollisionCollector<CollideShapeCollector> overlap;
      sys.GetNarrowPhaseQueryNoLock().CollideShape(&foot, Vec3::sOne(), RMat44::sTranslation(origin),
                                                  {}, origin, overlap, statics_only);
      if (!overlap.HadHit()) {
        clear = true;
        break;
      }
      auto &h = overlap.mHit;
      origin -= h.mPenetrationAxis.NormalizedOr(-up) * (h.mPenetrationDepth + .0002f);
    }
    if (!clear) return;  // No room between opposing contacts.
    for (int i = 0; i < count; ++i) {
      float length = m.length * (.16f + .84f * Square(random()));
      Vec3 scale(length, length * m.width * (.55f + .6f * random()), length * m.thickness);
      Vec3 direction = random_vector();
      direction = (direction + up * (bond ? .22f : .8f)).NormalizedOr(up);
      float speed = m.launch * std::min(20.f, bond ? 3.f + e.speed : e.closing) * (.4f + random());
      Vec3 velocity = vec(e.velocity);
      // A patch's mean velocity can still point into the support at impact.
      if (!bond) velocity -= up * std::min(0.f, velocity.Dot(up));
      Vec3 spin = random_vector();
      live.push_back({origin, velocity + direction * speed,
                      spin * JPH_PI, spin * std::min(65.f, speed / length), scale, e.material});
    }
  };
  if (settings.chips.empty()) {
    for (auto &e : events) emit(e, settings.debris);
  }
  for (size_t i = 0; i < settings.chips.size(); ++i) {
    auto &c = settings.chips[i];
    auto before = live.size();
    for (auto &e : events)
      if (c.amount && c.matches(e.a, e.b)) {
        e.material = c.material;
        emit(e, c.amount);
      }
    stats.emitted_chips[i] += live.size() - before;
  }
}

void Solver::State::advance_chips(float dt) {
  auto &locks = sys.GetBodyLockInterfaceNoLock();
  Vec3 gravity = sys.GetGravity();
  Vec3 up = (-gravity).NormalizedOr(Vec3::sAxisZ());
  for (auto &c : chips) {
    if (c.asleep) continue;
    auto &m = effects::debris_profiles[c.material];
    Vec3 delta = dt * (c.v + gravity * (.5f * dt));
    c.v += gravity * dt;
    c.angles += c.spin * dt;
    Vec3 end = c.p + delta;
    dust::Hit hit;
    if (!chip_solids.crossing(c.p, end, hit)) {
      c.p = end;
      continue;
    }
    auto &body = *locks.TryGetBody(ids[hit.body]);
    Vec3 p = hit.point, n = hit.normal;
    Vec3 surface = body.GetPointVelocity(p);
    Vec3 relative = c.v - surface;
    float vn = relative.Dot(n);
    Vec3 tangent = relative - n * vn;
    float bounce = std::max(0.f, -vn * m.restitution);
    float slip = tangent.Length();
    float loss = m.friction * std::max(0.f, bounce - vn);
    tangent *= std::max(0.f, 1 - loss / std::max(.001f, slip));
    // A moving surface can carry a tracer into another static solid.
    Vec3 target = dust::separated(p, n, .0002f);
    if (!body.IsStatic() && target != c.p) {
      RRayCast push(c.p, target - c.p);
      RayCastResult block;
      if (sys.GetNarrowPhaseQueryNoLock().CastRay(push, block, SpecifiedBroadPhaseLayerFilter(BPLayers::NON_MOVING))) {
        Vec3 contact = push.GetPointOnRay(block.mFraction);
        auto &wall = *locks.TryGetBody(block.mBodyID);
        Vec3 normal = wall.GetWorldSpaceSurfaceNormal(block.mSubShapeID2, contact);
        // Stay on the clear part of the push ray at corners. If the
        // retreat rounds onto the plane, keep the last clear position.
        target = push.GetPointOnRay(std::max(0.f, block.mFraction - .0002f / push.mDirection.Length()));
        if ((target - contact).Dot(normal) <= 0) target = c.p;
      }
    }
    c.p = target;
    c.v = surface + tangent + n * (vn > 0 ? vn : bounce);
    c.spin = .45f * c.spin + .55f * n.Cross(tangent) / c.scale.GetX();
    if (n.Dot(up) > .7f && bounce < .18f && vn <= 0) {
      c.v = surface + tangent;
      auto tilt = Quat::sFromTo(Vec3::sAxisZ(), n);
      c.angles = (tilt * Quat::sRotation(Vec3::sAxisZ(), c.angles.GetZ())).GetEulerAngles();
      c.asleep = body.IsStatic() && c.v.LengthSq() < .0025f;
    }
  }
}

size_t Solver::chip_count() const { return state->chips.size(); }

void Solver::chips(int frame, std::vector<ChipSample> &out) {
  Vec3 up = (-state->sys.GetGravity()).NormalizedOr(Vec3::sAxisZ());
  auto &live = state->chips;
  out.reserve(live.size());
  size_t keep = 0;
  for (auto &c : live) {
    out.push_back({xyz(c.p + up * c.scale.GetZ()), xyz(c.angles), xyz(c.scale), float(frame),
                   float(c.asleep ? settings().f1 : frame), float(c.material)});
    if (!c.asleep) live[keep++] = c;
  }
  live.resize(keep);
}
}  // namespace physika::rigid
