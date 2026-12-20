// SPDX-License-Identifier: MIT OR Apache-2.0
#include "state.h"

#include <tuple>

namespace physika::rigid {
std::vector<Shard> Solver::births() { return std::move(state->births); }

uint64_t Solver::shard_bytes() const { return state->shard_bytes; }

size_t Solver::live_shards() const { return state->live_shards.size(); }

Frame Solver::shards() const {
  Frame result;
  result.reserve(live_shards());
  for (auto i : state->live_shards) {
    auto &body = *state->sys.GetBodyLockInterfaceNoLock().TryGetBody(state->ids[i]);
    auto p = body.GetPosition();
    auto q = body.GetRotation();
    result.push_back({i,{p.GetX(),p.GetY(),p.GetZ(),q.GetX(),q.GetY(),q.GetZ(),q.GetW()}});
  }
  return result;
}

void Solver::State::spawn(const ImpactCut &cut, const std::vector<fracture::Part> &parts) {
  auto i = cut.parent;
  auto origin = cut.origin;
  auto q = cut.rotation;
  auto end = cut.end;
  auto body = [&](size_t j) -> Body & { return *sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[j]); };
  for (auto &part : parts) {
    if (bodies.size() >= sys.GetMaxBodies()) throw std::runtime_error("impact shard capacity exceeded");
    // Budget generated slots like authored bodies, plus the solid, float
    // collision input, cooked mesh, two sweep trees.
    shard_bytes += 2048 + 16 * part->xyz.size() + 48 * part->triangles.size()
                   + 2 * 1024;
    const auto &source = bodies[i];
    PieceSetup child{};
    child.active = true;
    child.id = source.id;
    child.mass = source.mass;
    child.mask = source.mask;
    child.friction = source.friction;
    child.restitution = source.restitution;
    child.lin_damp = source.lin_damp;
    child.ang_damp = source.ang_damp;
    child.deact = source.deact;
    child.linear_sleep = source.linear_sleep;
    child.angular_sleep = source.angular_sleep;
    child.chip_material = source.chip_material;
    child.impact = part;
    child.mass = float(child.mass * part->volume / bodies[i].impact->volume);
    child.start_deact = child.use_margin = 0;
    for (int k = 0; k < 3; ++k) {
      child.xf.s[k] = 1;
      child.xf.p[k] = origin[k];
    }
    for (int k = 0; k < 4; ++k) child.xf.q[k] = q.GetXYZW()[k];
    auto shape = std::make_shared<CollisionShape>();
    if (part->remainder) {
      // A hull would close the opening and overlap every ejected chip.
      shape->kind = "MESH";
      for (auto vertex : part->triangles)
        for (int d = 0; d < 3; ++d) shape->data.push_back(float(part->xyz[3*vertex+d]));
    } else {
      shape->kind = "CONVEX_HULL";
      shape->data.push_back(float(part->xyz.size()/3));
      shape->data.insert(shape->data.end(), part->xyz.begin(), part->xyz.end());
    }
    child.shape = std::move(shape);
    size_t j = bodies.size();
    bodies.push_back(std::move(child));
    ids.emplace_back();
    constexpr float zero[3]{};
    add_body(uint(j),zero,zero);
    roots.push_back(roots[i]);
    if (settings.debris > 0) chip_solids.add(body(j), bodies[j], end);
    live_shards.insert(j);
    births.push_back({j,i,roots[i],bodies[j].mass,part});
  }
}

void Solver::State::retire(size_t i, int end) {
  auto &parent = *sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]);
  if (settings.debris > 0) chip_solids.retire(i,parent,end);
  sys.GetBodyInterfaceNoLock().RemoveBody(ids[i]);
  live_shards.erase(i);
  bodies[i].impact.reset();
}

void Solver::State::split(int tick, int end) {
  auto &bi = sys.GetBodyInterfaceNoLock();
  auto &hits = glue->strikes;
  auto key = [](const auto &h) {
    auto p = h.point;
    return std::make_tuple(h.body, h.other, p.GetX(), p.GetY(), p.GetZ(), h.impulse, h.energy,
                           h.normal.GetX(), h.normal.GetY(), h.normal.GetZ());
  };
  std::sort(hits.begin(), hits.end(), [&](auto &a, auto &b) { return key(a) < key(b); });
  auto body = [&](size_t i) -> Body & { return *sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]); };
  struct Cut {
    size_t index;
    std::array<double, 3> point;
    double energy;
    size_t other;
    float impulse;
    Vec3 direction;
    std::vector<fracture::Part> parts;
  };
  std::vector<Cut> cuts;
  for (size_t start = 0; start < hits.size();) {
    size_t i = hits[start].body;
    // Use the strongest contact pair, combining its manifold points
    // and weighting the local contact centroid by normal impulse.
    size_t other = i;
    float best = 0, energy = 0, width = 0;
    Vec3 hit = Vec3::sZero(), direction = Vec3::sZero();
    while (start < hits.size() && hits[start].body == i) {
      const auto &first = hits[start];
      Vec3 center = Vec3::sZero(), impulse = Vec3::sZero();
      float weight = 0, work = 0;
      do {
        auto &h = hits[start++];
        work += h.energy;
        center += h.point * h.impulse;
        weight += h.impulse;
        impulse += h.normal * h.impulse;
      } while (start < hits.size() && hits[start].body == i && hits[start].other == first.other);
      if (weight > best) {
        other = first.other;
        width = first.width;
        best = weight;
        energy = work;
        hit = center / weight;
        direction = impulse / weight;
      }
    }
    if (bodies[i].impact->fails(best, energy, width))
      cuts.push_back({i, {hit.GetX(), hit.GetY(), hit.GetZ()}, energy, other, best, direction, {}});
  }
  hits.clear();
  if (cuts.empty()) return;
  // Only geometry runs on workers. Allocate IDs and commit in parent order.
  parallel_ranges("Impact cuts", cuts.size(), std::min<size_t>(jobs.GetMaxConcurrency(), cuts.size()),
           [&](size_t begin, size_t end) {
    for (size_t k = begin; k < end; ++k) {
      auto &cut = cuts[k];
      cut.parts = fracture::partition(*bodies[cut.index].impact, cut.point, cut.energy);
    }
  });
  for (auto &cut : cuts) {
    auto i = cut.index;
    auto &parts = cut.parts;
    if (parts.size() < 2) continue;
    auto &parent = body(i);
    Vec3 v = parent.GetLinearVelocity(), w = parent.GetAngularVelocity();
    auto q = parent.GetRotation();
    auto origin = parent.GetPosition(), com = parent.GetCenterOfMassPosition();
    Vec3 momentum = v * bodies[i].mass;
    Vec3 spin = parent.GetInverseInertia().Inversed3x3().Multiply3x3(w);
    size_t first = bodies.size();
    float total = 0;
    Vec3 offset = Vec3::sZero();
    // ImpactCut is checkpointed verbatim. GetPosition's spare SIMD lane
    // can differ after restore, so construct the canonical XYZ vector.
    impacts.push_back({tick, end, i, cut.point, cut.energy,
                       Vec3(origin.GetX(), origin.GetY(), origin.GetZ()), q});
    spawn(impacts.back(), parts);
    for (size_t j = first; j < bodies.size(); ++j) {
      total += bodies[j].mass;
      offset += bodies[j].mass * (body(j).GetCenterOfMassPosition() - com);
    }
    // Parallel-axis sum about the actual child COM. Hull approximation can
    // shift it relative to the original shape, so translate angular momentum.
    offset /= total;
    Mat44 inertia = Mat44::sZero();
    auto arm = [&](size_t j) { return body(j).GetCenterOfMassPosition() - com - offset; };
    Vec3 point = origin + q * Vec3(float(cut.point[0]),float(cut.point[1]),float(cut.point[2]));
    // Concentrate forward motion in the excavated material. Project
    // translation and rotation out of the separation field before
    // spending any of the inelastic work on fragment motion.
    std::vector<Vec3> release(parts.size(), Vec3::sZero());
    Vec3 mean = Vec3::sZero(), torque = Vec3::sZero();
    for (size_t j = first; j < bodies.size(); ++j) {
      auto cross = Mat44::sCrossProduct(arm(j));
      inertia += body(j).GetInverseInertia().Inversed3x3() - (cross * cross) * bodies[j].mass;
      if (!parts[j-first]->remainder) {
        auto radial = body(j).GetCenterOfMassPosition() - point;
        auto &dv = release[j-first];
        dv = cut.direction + radial.NormalizedOr(Vec3::sZero());
        mean += bodies[j].mass * dv;
        torque += arm(j).Cross(bodies[j].mass * dv);
      }
    }
    mean /= total;
    auto inverse = inertia.Inversed3x3();
    auto rotation = inverse.Multiply3x3(torque);
    w = inverse.Multiply3x3(spin - offset.Cross(momentum));
    double norm = 0;
    for (size_t j = first; j < bodies.size(); ++j) {
      auto &dv = release[j-first];
      dv -= mean + rotation.Cross(arm(j));
      norm += bodies[j].mass * dv.LengthSq() +
              rotation.Dot(body(j).GetInverseInertia().Inversed3x3().Multiply3x3(rotation));
    }
    float scale = norm > 0 ? float(std::sqrt(.2 * cut.energy / norm)) : 0;
    for (size_t j = first; j < bodies.size(); ++j) {
      Vec3 linear = momentum / total + w.Cross(arm(j)) + scale * release[j-first];
      bi.SetLinearAndAngularVelocity(ids[j], linear, w - scale * rotation);
    }
    // Check the velocities actually accepted by Jolt, including speed limits.
    Vec3 dp = -momentum, dl = -spin;
    float pscale = momentum.Length(), lscale = spin.Length();
    for (size_t j = first; j < bodies.size(); ++j) {
      auto &b = body(j);
      Vec3 p = bodies[j].mass * b.GetLinearVelocity();
      Vec3 orbital = (b.GetCenterOfMassPosition() - com).Cross(p);
      Vec3 local = b.GetInverseInertia().Inversed3x3().Multiply3x3(b.GetAngularVelocity());
      dp += p;
      dl += orbital + local;
      pscale += p.Length();
      lscale += orbital.Length() + local.Length();
    }
    if (!(dp.Length() <= 1e-4f * pscale + 1e-6f && dl.Length() <= 1e-4f * lscale + 1e-6f))
      throw std::runtime_error("impact momentum outside tolerance");
    auto as_xyz = [](Vec3 p) -> dust::XYZ { return {p.GetX(),p.GetY(),p.GetZ()}; };
    dust::Event event{as_xyz(point), as_xyz(parent.GetPointVelocity(point)),
                      float(2*cut.energy/cut.impulse), 1.f, -1, bodies[i].chip_material};
    for (size_t j=0; j<parts.size(); ++j) {
      for (auto p : parts[j]->fresh_sites) {
        Vec3 x = origin + q * Vec3(float(p[0]),float(p[1]),float(p[2]));
        event.rim.push_back(as_xyz(x));
        event.site_velocity.push_back(as_xyz(body(first+j).GetPointVelocity(x)));
        event.site_area = float(parts[j]->sample_area);
      }
    }
    event.a = i;
    event.b = cut.other;
    event.impulse = cut.impulse;
    event.normal = as_xyz(-cut.direction.NormalizedOr(Vec3::sZero()));
    event.relative = as_xyz(-cut.direction * event.speed);
    glue->emit_break(std::move(event), settings.needs_events());
    retire(i, end);
    ++stats.broken;
  }
  glue->assign_cut_work();
  glue->track_impacts();
}
}  // namespace physika::rigid
