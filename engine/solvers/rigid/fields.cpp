// SPDX-License-Identifier: MIT OR Apache-2.0
#include "state.h"
#include <cfenv>
#include <exception>
#include <Jolt/Core/FPException.h>
#include <Jolt/Geometry/ClosestPoint.h>

namespace physika::rigid {
namespace {
Vec3 xyz(const float *p) { return Vec3(p[0], p[1], p[2]); }

float attenuation(Field::Range range, float x) {
  if (range.maximum >= 0 && x > range.maximum) return 0;
  return std::pow(1.f + std::max(0.f, x - range.minimum), -range.power);
}

// Improved Perlin noise, with the host's permutation and three octave weights.
float perlin(const Field &f, Vec3 p) {
  auto fade = [](float t) { return t*t*t*(10 + t*(6*t - 15)); };
  auto hash = [&](int i) { return f.permutation[i & 255]; };
  if (!std::isfinite(p.LengthSq())) throw std::runtime_error("invalid noise coordinates");
  Vec3 base(std::floor(p.GetX()), std::floor(p.GetY()), std::floor(p.GetZ()));
  Vec3 d = p - base;
  float sum = 0;
  for (int i = 0; i < 8; ++i) {
    int h = 0;
    float weight = 1;
    float q[3];
    for (int j = 0; j < 3; ++j) {
      int bit = (i >> j) & 1;
      h = hash(h + int(std::fmod(base[j], 256.f)) + bit);
      q[j] = d[j] - bit;
      float t = fade(d[j]);
      weight *= bit ? t : 1 - t;
    }
    h &= 15;
    float u = h < 8 ? q[0] : q[1];
    float v = h < 4 ? q[1] : (h == 12 || h == 14 ? q[0] : q[2]);
    sum += weight * ((h & 1 ? -u : u) + (h & 2 ? -v : v));
  }
  return sum;
}

float weight(const Field &f, Vec3 p, Vec3 delta, Vec3 n) {
  Vec3 offset = f.curve() ? delta : p - xyz(f.origin);
  float z = n.Dot(offset);
  if (z * f.side < 0) return 0;
  float distance = delta.Length();
  float w = f.weight * attenuation(f.distance, f.falloff == "SPHERE" ? distance : std::abs(z));
  if (f.falloff == "TUBE") w *= attenuation(f.radial, (offset - n*z).Length());
  if (f.falloff == "CONE") {
    float cosine = n.Dot(offset.NormalizedOr(Vec3::sZero()));
    w *= attenuation(f.radial, std::acos(std::clamp(cosine, -1.f, 1.f)) * 57.29578f);
  }
  return w;
}

// Blender restarts this generator per affected body and substep. Only points
// inside the falloff draw samples, so the sequence depends on the body's pose.
float jitter(uint64_t &state, float amplitude) {
  auto next = [&]() {
    state = (state * 0x5deece66dULL + 11) & ((1ULL << 48) - 1);
    return int(state >> 17);
  };
  int r = (next() + 1U) % 128;
  float divisor = 1 + next() / 2147483648.f;
  return (r > 64 ? r : -r) / divisor * amplitude / 128;
}

Vec3 physical(const Field &f, Vec3 p, Vec3 velocity, Vec3 delta, Vec3 n, float w, uint64_t &rng) {
  float strength = f.strength, damping = f.damping;
  if (f.noise > 0) {
    strength += jitter(rng, f.noise);
    if (f.type == "HARMONIC" || f.type == "DRAG") damping += jitter(rng, f.noise);
  }
  Vec3 offset = f.curve() ? delta : p - xyz(f.origin);
  float distance = delta.Length();
  // Blender's pd_point_from_loc uses integer render FPS, even at fractional rates.
  float k = strength * w / f.fps;
  Vec3 force = Vec3::sZero();
  if (f.type == "GUIDE") force = delta / f.fps;
  if (f.type == "WIND") force = n*k;
  if (f.type == "FORCE" && distance > 0) {
    if (f.inverse_square) k = distance < 1.192093e-7f ? 0 : k / (distance*distance);
    force = delta * (k / distance);
  }
  if (f.type == "VORTEX") {
    if (f.point_force()) {
      force = n.Cross(delta).NormalizedOr(Vec3::sZero()) * (k * distance);
    } else {
      Vec3 axis = f.curve() ? n : xyz(f.axis);
      Vec3 tangent = axis.Cross(offset) * k;
      force = tangent + axis.Cross(tangent) * (strength*w) - velocity;
    }
  }
  if (f.type == "MAGNET") {
    Vec3 direction = f.point_force() || f.shape == "LINE" || f.shape == "PARTICLE_LINE" ? n.Cross(delta) : n;
    force = velocity.Cross(direction.NormalizedOr(Vec3::sZero())) * (strength*w);
  }
  if (f.type == "HARMONIC")
    return (delta.NormalizedOr(Vec3::sZero()) * f.size - delta) * k
           - velocity * (2*damping*std::sqrt(std::abs(strength)));
  if (f.type == "DRAG")
    return -velocity * (w * (std::min(strength, 2.f)*velocity.Length()*f.fps + std::min(damping, 2.f)));
  if (f.type == "TURBULENCE") {
    Vec3 q = f.global ? p : offset + (f.curve() ? n : xyz(f.axis));
    if (f.size != 0) q /= f.size;
    auto noise = [&](Vec3 a) {
      return (4*perlin(f,a) + 2*perlin(f,a*2) + perlin(f,a*4)) / 7;
    };
    force = Vec3(noise(q), noise(Vec3(q.GetY(),q.GetZ(),q.GetX())),
                 noise(Vec3(q.GetZ(),q.GetX(),q.GetY()))) * k;
  }
  // Rigid points have neither charge nor interaction radius. Flow still applies.
  return force - velocity * (w*f.flow);
}

template<class Visit>
void visit_sources(const ActiveField &f, Vec3 p, Vec3 v, Visit visit) {
  Vec3 n = xyz(f.axis), delta = p - xyz(f.origin);
  if (f.points()) {
    for (size_t j = 0; j < f.geometry.size(); j += 2) {
      visit(p - xyz(f.geometry[j].data()), xyz(f.geometry[j+1].data()));
      if (f.shape == "POINTS" && f.type == "HARMONIC") break;  // Rigid points always have index zero.
    }
    return;
  }
  if (!f.tree.empty()) {
    f.nearest(p, v, delta, n);
  } else if (f.shape == "LINE" || (f.shape == "PLANE" && f.type == "VORTEX")) {
    delta -= n * n.Dot(delta);
  } else if (f.shape == "PLANE") {
    delta = n * n.Dot(delta);
  }
  visit(delta, n);
}
}  // namespace

// Build once per changed surface sample. Split by the widest axis and
// keep source indices for deterministic ties on shared edges.
ActiveField::ActiveField(Field &&sample) : Field(std::move(sample)) {
  if (type == "NONE" || points() || geometry.empty()) return;
  const size_t width = stride();
  for (size_t i = 0; i < geometry.size(); i += width) order.push_back(i);
  auto build = [&](auto &self, size_t lo, size_t hi) -> size_t {
    size_t node = tree.size();
    auto &box = tree.emplace_back().bounds;
    for (size_t i = lo; i < hi; ++i)
      for (size_t j = 0; j < width; ++j) box.Encapsulate(xyz(geometry[order[i]+j].data()));
    if (hi - lo > 8) {
      int axis = box.GetExtent().GetHighestComponentIndex();
      size_t mid = (lo + hi) / 2;
      auto center = [&](size_t i) {
        float sum = 0;
        for (size_t j = 0; j < width; ++j) sum += geometry[i+j][axis];
        return sum;
      };
      std::nth_element(order.begin()+lo, order.begin()+mid, order.begin()+hi,
                       [&](size_t a, size_t b) { return center(a) < center(b); });
      self(self, lo, mid);
      tree[node].right = self(self, mid, hi);
    }
    return node;
  };
  build(build, 0, order.size());
}

void ActiveField::nearest(Vec3 p, Vec3 v, Vec3 &delta, Vec3 &normal) const {
  Vec3 query = p + v;
  float best = std::numeric_limits<float>::max();
  size_t chosen = geometry.size();
  auto search = [&](auto &self, size_t node, size_t lo, size_t hi) -> void {
    if (tree[node].bounds.GetSqDistanceTo(query) > best) return;
    if (size_t right = tree[node].right) {
      size_t mid = (lo + hi) / 2;
      bool left = tree[node+1].bounds.GetSqDistanceTo(query) <= tree[right].bounds.GetSqDistanceTo(query);
      if (left) self(self, node+1, lo, mid);
      self(self, right, mid, hi);
      if (!left) self(self, node+1, lo, mid);
      return;
    }
    for (size_t i = lo; i < hi; ++i) {
      size_t j = order[i];
      Vec3 a = xyz(geometry[j].data()) - p, b = xyz(geometry[j+1].data()) - p;
      bool edge = stride() == 2;
      Vec3 c = edge ? a : xyz(geometry[j+2].data()) - p;
      uint32 region;
      Vec3 d = edge ? -ClosestPoint::GetClosestPointOnLine(a-v,b-v,region)
                    : -ClosestPoint::GetClosestPointOnTriangle(a-v,b-v,c-v,region);
      float distance = d.LengthSq();
      if (distance < best || (distance == best && j < chosen)) {
        best = distance;
        chosen = j;
        delta = d - v;
        normal = (edge ? a-b : (b-a).Cross(c-a)).NormalizedOr(Vec3::sZero());
      }
    }
  };
  search(search, 0, 0, order.size());
}

void Solver::State::apply_fields(int frame) {
  auto &bi = sys.GetBodyInterfaceNoLock();
  struct Target {
    BodyID id;
    Vec3 p, velocity, force;
  };
  std::vector<Target> targets;
  for (size_t i = 0; i < ids.size(); ++i) {
    auto id = ids[i];
    if (bi.GetMotionType(id) != EMotionType::Dynamic) continue;
    if (std::any_of(fields.begin(), fields.end(), [&](const auto &entry) {
          return entry.second.owner == bodies[i].name;
        })) continue;
    targets.push_back({id, Vec3(bi.GetCenterOfMassPosition(id)), bi.GetLinearVelocity(id), Vec3::sZero()});
  }

  struct Request {
    Target *target;
    Vec3 normal;
    float influence;
  };
  std::vector<Request> requests;
  std::vector<std::array<float, 3>> points;
  // Batch consecutive physical fields. Each job owns a disjoint range of
  // targets, visiting fields and sources in their original order. A host
  // sample splits batches so its requests and additions stay ordered too.
  auto sampled = [](const ActiveField &f) { return f.type == "TEXTURE" || f.type == "FLUID_FLOW"; };
  for (auto first = fields.cbegin(); first != fields.cend();) {
    if (first->second.type == "NONE") {
      ++first;
      continue;
    }
    bool host = sampled(first->second);
    auto last = std::next(first);
    if (!host)
      while (last != fields.cend() && !sampled(last->second)) ++last;
    requests.clear();
    points.clear();
    auto evaluate = [&](size_t begin, size_t end) {
      for (auto it = first; it != last; ++it) {
        const auto &f = it->second;
        if (f.type == "NONE") continue;
        for (size_t i = begin; i < end; ++i) {
          auto &target = targets[i];
          uint64_t rng = (uint64_t(f.seed + std::abs(frame)) << 16) | 0x330e;
          visit_sources(f, target.p, target.velocity, [&](Vec3 delta, Vec3 n) {
            float w = weight(f, target.p, delta, n);
            if (!(w > 0)) return;
            if (host) {
              // 2D world textures use the closest surface or vertex normal.
              Vec3 p = target.p;
              if (f.project) p -= n * n.Dot(p);
              points.push_back({p.GetX(), p.GetY(), p.GetZ()});
              float strength = f.strength;
              if (f.noise > 0) strength += jitter(rng, f.noise);
              requests.push_back({&target, n, w * strength});
            } else {
              target.force += physical(f, target.p, target.velocity, delta, n, w, rng);
            }
          });
        }
      }
    };
    size_t count = host ? 1 : std::min<size_t>(jobs.GetMaxConcurrency(), targets.size());
    if (count <= 1) {
      evaluate(0, targets.size());
    } else {
      std::vector<std::exception_ptr> errors(count);
      auto run = [&](size_t i) {
        // Jolt enables hardware traps on some workers. Let field validation
        // report invalid arithmetic just as it does on the calling thread.
        [[maybe_unused]] FPExceptionDisableOverflow overflow;
        [[maybe_unused]] FPExceptionDisableInvalid invalid;
        [[maybe_unused]] FPExceptionDisableDivByZero divide;
        try {
          evaluate(i * targets.size() / count, (i + 1) * targets.size() / count);
        } catch (...) {
          errors[i] = std::current_exception();
        }
      };
      auto *barrier = jobs.CreateBarrier();
      for (size_t i = 0; i < count; ++i)
        barrier->AddJob(jobs.CreateJob("Fields", Color::sGreen, [&run, i] { run(i); }));
      jobs.WaitForJobs(barrier);
      jobs.DestroyBarrier(barrier);
      for (auto &error : errors) if (error) std::rethrow_exception(error);
    }
    const auto &entry = *first;
    const auto &f = entry.second;
    first = last;
    if (points.empty()) continue;
    // A host can change rounding mode. Restore the caller's environment
    // before mixing its computations with results from pool threads.
    auto values = [&] {
      struct Restore {
        std::fenv_t env;
        ~Restore() { std::fesetenv(&env); }
      };
      std::fenv_t env;
      if (std::fegetenv(&env)) throw std::runtime_error("cannot save floating-point environment");
      Restore restore{env};
      return sample_host(frame, entry.first, points);
    }();
    for (size_t j = 0; j < requests.size(); ++j) {
      auto [target, normal, w] = requests[j];
      auto &value = values.at(j);
      Vec3 force = xyz(value.data());
      if (f.type == "TEXTURE") {
        if (f.global) force -= normal * normal.Dot(force);
      } else {
        force = (force / f.fps - target->velocity * f.flow) * value[3];
      }
      target->force += force * w;
    }
  }
  for (auto &target : targets) {
    if (!std::isfinite(target.force.LengthSq())) throw std::runtime_error("non-finite field force");
    if (target.force != Vec3::sZero()) bi.AddForce(target.id, target.force, EActivation::Activate);
  }
}
}  // namespace physika::rigid
