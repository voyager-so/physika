// SPDX-License-Identifier: MIT OR Apache-2.0
#include "population.h"
#include "solvers/dust/dispersion.h"
#include "solvers/rigid/state.h"
#include "core/philox.h"
#include "core/effects.h"
#include "solvers/dust/sweep.h"
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/RayCast.h>

namespace physika::debris {
using namespace rigid;
namespace {
Vec3 vec(dust::XYZ v) { return Vec3(v[0], v[1], v[2]); }
dust::XYZ xyz(Vec3 v) { return {v.GetX(), v.GetY(), v.GetZ()}; }
}

// Follow both equivalent XYZ branches through pitch reversals. PC2 needs
// continuous components, including turns larger than half a revolution.
static Vec3 continuous(Quat q, Vec3 previous) {
  auto nearest = [previous](Vec3 v) {
    for (int i = 0; i < 3; ++i)
      v.SetComponent(i, v[i] - 2*JPH_PI*std::round((v[i]-previous[i])/(2*JPH_PI)));
    return v;
  };
  auto e = q.GetEulerAngles();
  auto a = nearest(e);
  auto b = nearest(Vec3(e.GetX()+JPH_PI, JPH_PI-e.GetY(), e.GetZ()+JPH_PI));
  return (a-previous).LengthSq() <= (b-previous).LengthSq() ? a : b;
}

struct Population::Data {
  Solver::State &state;
  explicit Data(Solver::State &s) : state(s) {}
  struct Chip {
    Vec3 p, v, angles, spin, scale;
    Quat orientation;
    int material;
    uint64_t id, a, b;
    bool asleep = false;
  };
  std::vector<Chip> chips;
};
Population::Population(Solver &solver) : data(std::make_unique<Data>(*solver.state)) {}
Population::~Population() = default;
void Population::checkpoint(core::Checkpoint &io) {
  auto &chips = data->chips;
  size_t capacity = chips.capacity();
  io(capacity);
  size_t n = chips.size();
  io(n);
  io.require(n <= capacity && capacity <= (1u << 22));
  if (io.reading()) {
    io.admit(n, 5*sizeof(dust::XYZ) + sizeof(Quat) + sizeof(int) + 3*sizeof(core::Id), sizeof(Data::Chip));
    io.admit(capacity - n, 0, sizeof(Data::Chip));
    chips.reserve(capacity);
    chips.resize(n);
  }
  // Settled chips live in the take. Only moving tracers survive samples().
  for (auto &chip : chips) {
    for (auto v : {&chip.p, &chip.v, &chip.angles, &chip.spin, &chip.scale}) {
      dust::XYZ value{};
      if (!io.reading()) value = xyz(*v);
      io(value);
      if (io.reading()) *v = vec(value);
    }
    io(chip.orientation);
    io(chip.material);
    io(chip.id);
    io(chip.a);
    io(chip.b);
    io.require(chip.material >= 0 && chip.material < 3 && core::stream(chip.id));
  }
}
uint64_t Population::allocated() const { return data->chips.capacity() * sizeof(Data::Chip); }
uint32_t Population::size() const { return uint32_t(data->chips.size()); }
void Population::begin(const Frame &poses) {
  data->state.chip_solids.update(poses, {}, true);
}
void Population::emit(std::vector<dust::Event> &events, uint32_t tick, const Birth &birth, uint64_t limit) {
  if (events.empty()) return;
  auto &sys = data->state.sys;
  auto &settings = data->state.settings;
  auto &stats = data->state.stats;
  auto &live = data->chips;
  core::Draws random(0, 0, 0, 0, 0);
  dust::Dispersion basis(settings.gravity);
  auto axes = Mat44::sIdentity();
  axes.SetAxisX(vec(basis.x));
  axes.SetAxisY(vec(basis.y));
  axes.SetAxisZ(vec(basis.z));
  auto rotation = axes.GetQuaternion();
  auto signed_random = [&] { return 2 * random() - 1; };
  // Function argument evaluation order differs across C++ compilers.
  auto random_vector = [&] {
    float z = signed_random();
    float y = signed_random();
    return Vec3(signed_random(), y, z);
  };
  Vec3 up = vec(basis.lift);
  // Only project actual overlaps, along their minimum separating axis.
  // The tracer is the foot of the rendered chip.
  SphereShape foot(.0005f);
  foot.SetEmbedded();
  auto statics_only = SpecifiedBroadPhaseLayerFilter(BPLayers::NON_MOVING);
  auto emit = [&](dust::Event &e, float amount, uint64_t key, size_t source) {
    auto draws = [&](uint32_t particle) {
      return core::Draws(settings.seed ^ key, 0, tick, e.ordinal, particle);
    };
    auto &m = effects::debris_profiles[e.material];
    bool bond = e.closing < 0;
    float yield = bond ? 1.f : std::clamp((e.closing - 2.5f) * .08f, 0.f, 1.f);
    if (!yield) return;
    int count = int(amount * m.count * yield + draws(0)());
    if (!count) return;
    if (live.size() + count > (1u << 22))
      throw BudgetError("debris.memory", (live.size() + count) * sizeof(live.front()), "over four million moving chips, reduce debris amount");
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
    if (live.size() + count > live.capacity()) {
      auto capacity = std::min<size_t>(1u << 22, std::max(live.size() + count, 2*live.capacity()));
      if (capacity > (limit - allocated()) / sizeof(Data::Chip))
        throw BudgetError("debris.memory", allocated() + capacity*sizeof(Data::Chip), "Reduce debris amount");
      live.reserve(capacity);
    }
    auto id = birth(e, source, count);
    for (int i = 0; i < count; ++i) {
      random = draws(i + 1);
      float length = m.length * (.16f + .84f * Square(random()));
      Vec3 scale(length, length * m.width * (.55f + .6f * random()), length * m.thickness);
      Vec3 direction = vec(basis.world(xyz(random_vector())));
      direction = (direction + up * (bond ? .22f : .8f)).NormalizedOr(up);
      float speed = m.launch * std::min(20.f, bond ? 3.f + e.speed : e.closing) * (.4f + random());
      Vec3 velocity = vec(e.velocity);
      // A patch's mean velocity can still point into the support at impact.
      if (!bond) velocity -= up * std::min(0.f, velocity.Dot(up));
      Vec3 spin = random_vector();
      auto q = rotation * Quat::sEulerAngles(spin * JPH_PI);
      live.push_back({origin, velocity + direction * speed, q.GetEulerAngles(),
                      rotation * spin * std::min(65.f, speed / length), scale, q, e.material, id++, e.incident_a, e.incident_b});
    }
  };
  for (size_t i = 0; i < settings.chips.size(); ++i) {
    auto &c = settings.chips[i];
    auto before = live.size();
    for (auto &e : events)
      if (c.amount && c.matches(e.a, e.b)) {
        e.material = c.material;
        emit(e, c.amount, c.random_key, i);
      }
    stats.emitted_chips[i] += live.size() - before;
  }
}

void Population::advance(size_t substep, const Frame &poses, const std::vector<ColliderMotion> &motion,
                         std::vector<Trail>* trails) {
  auto &state = data->state;
  auto &chips = data->chips;
  auto &sys = state.sys;
  auto &chip_solids = state.chip_solids;
  for (size_t i = 0; i < state.resizing.size(); ++i) {
    auto index = substep * state.resizing.size() + i;
    chip_solids.replace(state.resizing[i].index, *state.collider_shapes.at(index));
  }
  chip_solids.update(poses, {}, false, int(substep));
  float dt = state.settings.step_seconds();
  auto &locks = sys.GetBodyLockInterfaceNoLock();
  Vec3 gravity = sys.GetGravity();
  Vec3 up = (-gravity).NormalizedOr(Vec3::sZero());
  // All contacts read the same completed rigid step. Only the chip's own
  // state changes, so scheduling cannot change emission or output order.
  // Preserve chip order around the parallel integration.
  size_t first = trails ? trails->size() : 0;
  if (trails) {
    trails->resize(first+chips.size());
    for (size_t i=0;i<chips.size();++i) {
      auto& c=chips[i];
      (*trails)[first+i]={c.a,c.b,xyz(c.p),{},float(substep)/state.settings.substeps,
                          float(substep+1)/state.settings.substeps,c.scale.GetX()*c.scale.GetY()};
    }
  }
  auto advance = [&](Data::Chip &c) {
    if (c.asleep) return;
    auto &m = effects::debris_profiles[c.material];
    Vec3 delta = dt * (c.v + gravity * (.5f * dt));
    c.v += gravity * dt;
    float omega = c.spin.Length();
    if (omega > 0) {
      float turn = omega * dt;
      if (!std::isfinite(turn) || turn > 65536)
        throw std::runtime_error("Debris rotation exceeds playback precision");
      int steps = std::max(1, int(std::ceil(turn / (JPH_PI/2))));
      auto delta_q = Quat::sRotation(c.spin / omega, turn / steps);
      for (int j = 0; j < steps; ++j) {
        c.orientation = (delta_q * c.orientation).Normalized();
        c.angles = continuous(c.orientation, c.angles);
      }
    }
    Vec3 end = c.p + delta;
    dust::Hit hit;
    if (!chip_solids.crossing(c.p, end, hit)) {
      c.p = end;
      return;
    }
    auto &body = *locks.TryGetBody(state.ids[hit.body]);
    Vec3 p = hit.point, n = hit.normal;
    auto &mover = motion[hit.body];
    Vec3 surface = vec(mover.v) + vec(mover.w).Cross(p - chip_solids.center(hit.body));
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
      // Lay the local thin axis on the support and preserve the in-plane heading.
      Vec3 thin = c.orientation * Vec3::sAxisZ();
      if (thin.Dot(n) < 0) thin = -thin;
      c.orientation = (Quat::sFromTo(thin, n) * c.orientation).Normalized();
      c.angles = continuous(c.orientation, c.angles);
      c.asleep = body.IsStatic() && c.v.LengthSq() < .0025f;
    }
  };
  size_t count = std::min<size_t>(state.jobs.GetMaxConcurrency(), (chips.size() + 1023) / 1024);
  state.parallel_ranges("Chips", chips.size(), count, [&](size_t first, size_t last) {
    for (size_t i = first; i < last; ++i) advance(chips[i]);
  });
  if (trails) {
    size_t out=first;
    for (size_t i=0;i<chips.size();++i) {
      auto& segment=(*trails)[first+i];
      auto delta=chips[i].p-vec(segment.start);
      if (delta==Vec3::sZero()) continue;
      segment.delta=xyz(delta);
      (*trails)[out++]=segment;
    }
    trails->resize(out);
  }
}
void Population::publish(int64_t tick, core::Table &out) {
  auto &state = data->state;
  auto up = (-state.sys.GetGravity()).NormalizedOr(Vec3::sZero());
  auto &live = data->chips;
  out.resize(size());
  auto p = out.get<float>("P", 3), angles = out.get<float>("rigid.euler", 3);
  auto scale = out.get<float>("scale", 3);
  auto material = out.get<uint32_t>("material");
  auto ids = out.get<core::Id>("id");
  auto first = out.get<int64_t>("rigid.first"), last = out.get<int64_t>("rigid.last");
  size_t keep = 0;
  for (size_t i = 0; i < live.size(); ++i) {
    auto &c = live[i];
    std::copy_n(xyz(c.p + up * c.scale.GetZ()).data(), 3, p + 3*i);
    std::copy_n(xyz(c.angles).data(), 3, angles + 3*i);
    std::copy_n(xyz(c.scale).data(), 3, scale + 3*i);
    material[i] = uint32_t(c.material);
    ids[i] = c.id;
    first[i] = tick;
    last[i] = c.asleep ? INT64_MAX : tick;
    if (!c.asleep) live[keep++] = c;
  }
  live.resize(keep);
}
}  // namespace physika::debris
