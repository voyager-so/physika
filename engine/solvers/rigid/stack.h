// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once

#include <Jolt/Core/UnorderedMap.h>
#include <Jolt/Core/UnorderedSet.h>
#include <Jolt/Physics/Constraints/TwoBodyConstraint.h>

JPH_NAMESPACE_BEGIN

// Measure rotational changes as surface speed so a change of scene
// units scales both terms.
class StackConvergence {
  struct Sample { const Body *body; float radius; Vec3 v, w; };
  Array<Sample> samples;
public:
  void add(const Body &b) {
    AABox bounds = b.GetShape()->GetLocalBounds();
    float radius = (bounds.GetExtent() + bounds.GetCenter().Abs()).Length();
    samples.push_back({&b, radius, Vec3::sZero(), Vec3::sZero()});
  }
  void init(const BodyManager &manager, const BodyID *first, const BodyID *last) {
    samples.reserve(last - first);
    for (; first != last; ++first) add(manager.GetBody(*first));
  }
  void capture() {
    for (auto &s : samples) {
      s.v = s.body->GetLinearVelocity();
      s.w = s.body->GetAngularVelocity();
    }
  }
  bool done(float tolerance) const {
    for (const auto &s : samples)
      if ((s.body->GetLinearVelocity() - s.v).LengthSq()
          + Square(s.radius) * (s.body->GetAngularVelocity() - s.w).LengthSq() > Square(tolerance)) return false;
    return true;
  }
};

// A squeeze is a pair of opposing bearings on a more mobile member.
// Use that topology only to schedule local work. Test the actual projected
// point residual on either side, including bias and both angular velocities.
struct SqueezeGraph {
  // Bucket dynamic endpoints by body index, keeping the ID in each
  // link to disambiguate collisions. Each pair is tested just once,
  // when the later of its two constraints is inserted.
  // Keep the normal on the link. Looking it up through the constraint
  // offset for every incident pair reloads a scattered contact manifold.
  struct Edge { Vec3 normal; uint32 body, next, bearing; float outer; };
  Array<Edge> edges;
  // One cursor per endpoint, even for a slab with many opposing
  // patches. Materializing their Cartesian product can exhaust memory.
  struct Bearing { uint32 edge, opposite; float mass; bool free; };
  Array<Bearing> bearings;
  Array<uint32> head;
  uint32 mask = 1;

  uint32 next(const Edge &e, uint32 k) const {
    return e.outer > 0 ? edges[k].next : edges[k].bearing;
  }

  uint32 opposing(const Edge &e, uint32 k, float m, bool free, float &cosine, float &exchange) const {
    for (; k != ~0u; k = next(e, k)) {
      const auto &p = edges[k];
      if (p.body != e.body) continue;
      // Recoil bounds the transmission even on a common axis.
      exchange = (m / (m + e.outer)) * (m / (m + p.outer));
      if (exchange <= .5f) continue;
      cosine = e.normal.Dot(-p.normal);
      if (cosine > 0 && (!free || exchange * Square(cosine) > .5f)) break;
    }
    return k;
  }

  // Only read immutable row data here. The split batches can warm
  // start and solve velocities while this island's links are built.
  void prepare(Constraint **active, const uint32 *first, const uint32 *last,
               const ContactConstraintManager &contacts, const uint32 *begin, const uint32 *end) {
    if (begin == end || begin + 1 == end) return;
    // Uniform beds cannot seed this search. Avoid building the
    // entire adjacency graph just to discover that fact.
    auto seed = begin;
    for (; seed != end; ++seed) {
      if (end - seed > 8) contacts.PrefetchBearing(seed[8]);
      float x, y;
      contacts.BearingMasses(*seed, x, y);
      if (x && y && x != y) break;
    }
    if (seed == end) return;
    while (mask < uint32(end - begin)) mask *= 2;
    head.resize(mask, ~0u);
    Array<uint32> backing(mask, ~0u);
    --mask;
    edges.reserve(2 * (end - begin));
    // A guide can cancel transverse motion even when the two
    // normals do not line up. Keep the measured defect in that case.
    UnorderedSet<BodyID> guided;
    for (auto *c = first; c != last; ++c) {
      if (active[*c]->GetType() != EConstraintType::TwoBodyConstraint) continue;
      const auto *joint = static_cast<const TwoBodyConstraint *>(active[*c]);
      const Body *a = joint->GetBody1(), *b = joint->GetBody2();
      if (a->IsDynamic()) guided.insert(a->GetID());
      if (b->IsDynamic()) guided.insert(b->GetID());
    }
    auto insert = [&](const Body *body, float m, float outer, Vec3 n) {
      uint32 id = body->GetID().GetIndex();
      auto& bucket = head[id & mask];
      auto& seeds = backing[id & mask];
      // Only a mobile backing body can seed a squeeze. Other endpoints
      // need never visit each other, even on a multiply supported slab.
      bool seed_bearing = outer > 0 && outer < m;
      // If the other body is at least as mobile, recoil alone
      // limits exchange to half even against a fixed support.
      edges.push_back({n, id, bucket, seeds, outer});
      if (outer < m) {
        bool free = guided.empty() || guided.find(body->GetID()) == guided.end();
        float cosine, exchange;
        uint32 k = opposing(edges.back(), seed_bearing ? bucket : seeds, m, free, cosine, exchange);
        if (k != ~0u) bearings.push_back({uint32(edges.size() - 1), k, m, free});
      }
      bucket = uint32(edges.size() - 1);
      if (seed_bearing) seeds = bucket;
    };
    for (auto *c = begin; c != end; ++c) {
      const Body *a, *b;
      contacts.GetAffectedBodies(*c, a, b);
      if (end - c > 16) contacts.PrefetchBearing(c[16]);
      if (end - c > 8) {
        const Body *u, *v;
        contacts.GetAffectedBodies(c[8], u, v);
        PrefetchL1(&u->GetID());
        PrefetchL1(&v->GetID());
      }
      float x, y;
      contacts.BearingMasses(*c, x, y);
      Vec3 n = contacts.SupportNormal(*c);
      if (x) insert(a, x, y, n);
      else edges.push_back({});
      if (y) insert(b, y, x, -n);
      else edges.push_back({});
    }
  }

  // Project along a common pressure change on both patches. This is
  // the slow mode of alternating impulses: the intermediate body can
  // transmit a large load with almost no net change in velocity.
  static void transmit(ContactConstraintManager &contacts, uint32 a, uint32 b) {
    struct Response {
      Body *body;
      Vec3 n = Vec3::sZero(), v = Vec3::sZero(), r = Vec3::sZero(), w = Vec3::sZero();
    };
    Response response[4];
    uint bodies = 0;
    struct Patch {
      ContactConstraintPart1<EMotionType::Static> *rows[ContactConstraintManager::MaxContactPoints];
      uint count = 0;
    };
    Patch patches[2];
    float speed = 0, lower = -FLT_MAX;
    for (uint side = 0; side < 2; ++side) {
      auto &patch = patches[side];
      contacts.VisitBearing(side ? b : a, [&](auto &c) {
        Vec3 normal = c.GetWorldSpaceNormal();
        float sum = 0, minimum = FLT_MAX;
        Vec3 arm[2], spin[2];
        for (int j : {0, 1}) arm[j] = spin[j] = Vec3::sZero();
        for (uint i = 0; i < c.mNumContactPoints; ++i) {
          auto &row = c.mContactPoints[i].mNonPenetrationConstraint;
          if (!row.IsActive() || row.GetTotalLambda() <= 0) continue;
          patch.rows[patch.count++] = &row;
          minimum = min(minimum, row.GetTotalLambda());
          float defect;
          row.SolveVelocityConstraintGetTotalLambda(
              c.mBody1->GetLinearVelocity(), c.mBody1->GetAngularVelocity(),
              c.mBody2->GetLinearVelocity(), c.mBody2->GetAngularVelocity(), normal, nullptr, &defect);
          sum += defect;
          for (int j : {0, 1}) {
            Vec3 r = Vec3::sZero(), w = Vec3::sZero();
            row.AngularRow(j == 0, r, w);
            arm[j] += r;
            spin[j] += w;
          }
        }
        if (!patch.count) return;
        float weight = 1.f / patch.count;
        speed += weight * sum;
        lower = max(lower, -minimum * patch.count);
        for (int j : {0, 1}) {
          Body *body = j ? c.mBody2 : c.mBody1;
          if (!body->IsDynamic()) continue;
          uint i = 0;
          while (i < bodies && response[i].body != body) ++i;
          if (i == bodies) response[bodies++].body = body;
          auto &p = response[i];
          Vec3 n = j ? normal : -normal;
          p.n += n;
          p.v += (j ? c.mInvMass2 : c.mInvMass1) * n;
          p.r -= weight * arm[j];
          p.w -= weight * spin[j];
        }
      });
      if (!patch.count) return;
    }
    // Sum per body before taking the kinetic norm. Subtracting the
    // two large diagonal terms afterwards loses the backing mobility.
    float mobility = 0;
    for (uint i = 0; i < bodies; ++i) {
      auto &p = response[i];
      mobility += p.n.Dot(p.v) + p.r.Dot(p.w);
    }
    if (!(mobility > 0)) return;
    float impulse = max(lower, speed / mobility);
    for (auto &patch : patches) for (uint i = 0; i < patch.count; ++i) {
      auto *row = patch.rows[i];
      row->SetTotalLambda(max(0.f, row->GetTotalLambda() + impulse / patch.count));
    }
    for (uint i = 0; i < bodies; ++i) {
      auto &p = response[i];
      auto *motion = p.body->GetMotionProperties();
      motion->AddLinearVelocityStep(impulse * p.v);
      motion->AddAngularVelocityStep(impulse * p.w);
    }
  }

  void finish(Constraint **active, const uint32 *first, const uint32 *last,
              ContactConstraintManager &contacts, const uint32 *begin, const uint32 *end,
              float dt, const PhysicsSettings &settings, uint base) {
    if (bearings.empty()) return;
    UnorderedSet<BodyID> loaded;
    struct Pair { uint32 a, b, budget; bool persistent; };
    Array<Pair> candidates;
    Array<uint> selected;
    constexpr uint limit = 1u << 14;
    const float shell = settings.mPenetrationSlop / dt;
    const float tolerance = .01f * shell;
    // Both patches must admit a common axis. Test their bisector
    // against the normal tolerance of each manifold (cos 2a).
    const float common_axis = 2 * Square(settings.mContactNormalCosMaxDeltaRotation) - 1;
    Array<float> errors(end - begin, -1.f);
    auto defect = [&](uint32 index) {
      float &error = errors[index];
      if (error < 0) error = contacts.NormalError(begin[index]);
      return error;
    };
    for (auto [edge, start, m, free] : bearings) {
      const auto &e = edges[edge];
      float cosine, exchange;
      for (uint32 k = start; (k = opposing(e, k, m, free, cosine, exchange)) != ~0u; k = next(e, k)) {
        uint32 index = edge / 2;
        const auto &p = edges[k];
        float error = max(defect(index), defect(k / 2));
        if (error <= tolerance) continue;
        const Body *a_body, *b_body;
        contacts.GetAffectedBodies(begin[index], a_body, b_body);
        const Body *body = edge & 1 ? b_body : a_body;
        float outer = edges[edge].outer;
        Vec3 normal = p.normal, n = edges[edge].normal;
        if (free) {
          // Two opposed normals can still roll the member out of the
          // load path. Project the pressure resultants in the full
          // kinetic metric J M^-1 J^T, including the angular rows.
          Vec3 r1, r2, w1, w2;
          Vec3 slip1, slip2;
          float a = contacts.BearingRow(begin[index], body, r1, w1, slip1);
          float b = contacts.BearingRow(begin[k / 2], body, r2, w2, slip2);
          // Resolve compression common to the two contact planes.
          // Sliding along the intersection of the contact planes
          // contributes no normal velocity to either row.
          error -= max(std::abs(slip1.Dot(normal)), std::abs(slip2.Dot(n)));
          if (error <= tolerance) continue;
          Vec3 r = r1 + r2, w = w1 + w2;
          float distance = sqrtf(max(0.f, r.Dot(w)));
          // Allow the resultants to move towards a common line of
          // action anywhere within the two angular patch bounds.
          if (a + b > 0) {
            float divisor = max(distance, a + b);
            r1 -= (a / divisor) * r;
            w1 -= (a / divisor) * w;
            r2 -= (b / divisor) * r;
            w2 -= (b / divisor) * w;
          }
          float coupling = (m * cosine - r1.Dot(w2)) /
                           sqrtf((m + r1.Dot(w1)) * (m + r2.Dot(w2)));
          cosine = min(cosine, coupling);
          if (cosine <= 0 || exchange * Square(cosine) <= .5f) continue;
        }
        // In a network each exchange loses pressure both to support
        // recoil and to motion across the two contact planes. Apply
        // those losses together before estimating the surviving error.
        if (free) {
          auto mobility = [&](uint32 row, float inv) {
            if (!inv) return 0.f;
            const Body *a, *b;
            contacts.GetAffectedBodies(begin[row], a, b);
            Vec3 r, w, slip;
            float reach = contacts.BearingRow(begin[row], a == body ? b : a, r, w, slip);
            return inv + Square(max(0.f, sqrtf(max(0.f, r.Dot(w))) - reach));
          };
          float x = mobility(index, outer), y = mobility(k / 2, p.outer);
          exchange = Square(min(1.f, cosine)) * (m / (m + x)) * (m / (m + y));
        }
        float returned = error * exchange;
        if (returned <= (error - returned) + tolerance) continue;
        float demand = logf(error / tolerance);
        float rate = -logf(exchange);
        uint budget = uint(min(float(limit), ceilf(2 * demand / max(rate, FLT_MIN))));
        float retained = error * powf(exchange, float(base));
        // A shared network still has competing unilateral projections.
        // Resolve the transmitted defect if it would move the opposing
        // points through the contact shell before the next update.
        candidates.push_back({index, k / 2, budget, retained > (error - retained) + shell});
      }
    }
    if (candidates.empty()) return;
    // Competing pressure errors share the solve on a moving body.
    // A tangent or inactive neighbor has no correction to exchange.
    // If a later impulse disturbs it, the coupled solve below picks it up.
    // Each candidate excludes only its own two rows. Cache at most
    // three witnesses per body so an unloaded slab does not rescan
    // all its resting supports for every candidate.
    struct Witnesses { uint32 rows[3]; uint count = 0; };
    UnorderedMap<BodyID, Witnesses> competing;
    auto shared = [&](const Pair &pair, uint32 i) {
      const Body *a, *b;
      contacts.GetAffectedBodies(begin[i], a, b);
      for (const Body *body : {a, b}) if (body->IsDynamic()) {
        auto [it, inserted] = competing.try_emplace(body->GetID());
        auto &w = it->second;
        if (inserted) {
          uint32 id = body->GetID().GetIndex();
          for (uint32 e = head[id & mask]; e != ~0u; e = edges[e].next) {
            if (edges[e].body != id || defect(e / 2) <= tolerance) continue;
            w.rows[w.count++] = e / 2;
            if (w.count == 3) break;
          }
        }
        for (uint k = 0; k < w.count; ++k)
          if (w.rows[k] != pair.a && w.rows[k] != pair.b) return true;
      }
      return false;
    };
    // Keep one slowest opposing direction per incoming row. A slab
    // touching many supports must not revisit their Cartesian product
    // each sweep. The ordinary solve still includes every selected row.
    struct Opposite { uint32 row, budget; };
    Array<Opposite> opposite;
    for (const auto &pair : candidates) {
      if (!pair.persistent && (shared(pair, pair.a) || shared(pair, pair.b))) continue;
      if (selected.empty()) selected.resize(end - begin, 0);
      if (pair.budget == limit || first != last) {
        if (opposite.empty()) opposite.resize(end - begin, Opposite{~0u, 0});
        if (pair.budget > opposite[pair.a].budget) opposite[pair.a] = {pair.b, pair.budget};
      }
      selected[pair.a] = max(selected[pair.a], pair.budget);
      selected[pair.b] = max(selected[pair.b], pair.budget);
    }
    if (selected.empty()) return;
    // The all-contact list is complete. Compress out static
    // endpoints for follower traversal and collect incident rows directly
    // from the selected bodies instead of rehashing the entire island.
    Array<uint8> touched(selected.size(), 0);
    Array<uint32> mobile(head.size(), ~0u);
    for (uint32 e = 0; e < edges.size(); ++e) {
      auto &p = edges[e];
      if (!p.outer) continue;
      auto &slot = mobile[p.body & mask];
      p.bearing = slot;
      slot = e;
    }
    // Followers may have no initial error of their own. Follow
    // compressive paths through them, excluding parallel contacts on
    // the same side and immovable floors.
    Array<uint32> path;
    for (uint32 i = 0; i < selected.size(); ++i)
      if (selected[i]) path.push_back(i);
    for (size_t pos = 0; pos < path.size(); ++pos) {
      uint32 i = path[pos];
      const Body *a, *b;
      contacts.GetAffectedBodies(begin[i], a, b);
      for (const Body *body : {a, b}) {
        if (!body->IsDynamic()) continue;
        uint32 id = body->GetID().GetIndex();
        if (loaded.insert(body->GetID()).second)
          for (uint32 e = head[id & mask]; e != ~0u; e = edges[e].next)
            if (edges[e].body == id) touched[e / 2] = 1;
        for (uint32 e = mobile[id & mask]; e != ~0u; e = edges[e].bearing) {
          if (edges[e].body != id) continue;
          uint32 k = e / 2;
          if (selected[k]) continue;
          const Body *u, *v;
          contacts.GetAffectedBodies(begin[k], u, v);
          float dot = contacts.SupportNormal(begin[i]).Dot(contacts.SupportNormal(begin[k]));
          if (((body == u) == (body == a) ? -dot : dot) + FLT_EPSILON < common_axis) continue;
          selected[k] = selected[i];
          path.push_back(k);
        }
      }
    }
    // A joint on a loaded body can oppose the squeeze itself. Keep
    // these rows coupled throughout refinement. An immovable floor
    // cannot transmit velocity changes to the rest of a pile.
    auto affected = [&](const Body *b) { return loaded.find(b->GetID()) != loaded.end(); };
    // Preserve island order. The constraint offsets themselves depend on
    // parallel allocation and can change across checkpoint restores.
    Array<uint32> rows, joints, indices;
    for (size_t i = 0; i < selected.size(); ++i)
      if (selected[i]) { rows.push_back(begin[i]); indices.push_back(uint32(i)); }
    UnorderedMap<BodyID, Array<BodyID>> links;
    for (auto *c = first; c != last; ++c) {
      if (active[*c]->GetType() != EConstraintType::TwoBodyConstraint) continue;
      const auto *joint = static_cast<const TwoBodyConstraint *>(active[*c]);
      const Body *a = joint->GetBody1(), *b = joint->GetBody2();
      if (a->IsDynamic() && b->IsDynamic()) {
        links[a->GetID()].push_back(b->GetID());
        links[b->GetID()].push_back(a->GetID());
      }
    }
    Array<BodyID> queue;
    if (!links.empty()) for (BodyID id : loaded) queue.push_back(id);
    for (size_t i = 0; i < queue.size(); ++i) {
      auto it = links.find(queue[i]);
      if (it != links.end()) for (BodyID id : it->second)
        if (loaded.insert(id).second) {
          queue.push_back(id);
          for (uint32 e = head[id.GetIndex() & mask]; e != ~0u; e = edges[e].next)
            if (edges[e].body == id.GetIndex()) touched[e / 2] = 1;
        }
    }
    for (auto *c = first; c != last; ++c) {
      if (active[*c]->GetType() != EConstraintType::TwoBodyConstraint) continue;
      const auto *joint = static_cast<const TwoBodyConstraint *>(active[*c]);
      if (affected(joint->GetBody1()) || affected(joint->GetBody2())) joints.push_back(*c);
    }
    // Propagate only into constraints whose projected error increases.
    // A moving support can also touch an entire bed of resting bodies.
    struct Neighbor { uint32 row; float before; };
    Array<Neighbor> neighbors;
    for (uint32 i = 0; i < touched.size(); ++i)
      if (touched[i] && !selected[i]) neighbors.push_back({begin[i], defect(i)});
    auto residual = [&]() {
      float worst = 0;
      for (auto row : rows) worst = max(worst, contacts.NormalError(row));
      return worst;
    };
    // Long-lived rows must not extend the work of independent contacts.
    // Preserve deterministic island order when retiring converged rows.
    Array<uint32> adjacent;
    float previous = FLT_MAX;
    for (uint step = 0; step < limit;) {
      // Close a complete isolated load path to tolerance. With other
      // incident contacts, check the coupled residual before granting
      // further sweeps. A small improvement on the neighbors must
      // never renew the work of every pressure row in a joint network.
      uint stop = min(limit, max(2 * step, neighbors.empty() ? base : 1u));
      bool stalled = false;
      for (; step < stop; ++step) {
        // A joint can reflect load back into a bearing even after
        // its predicted free-body relaxation time has elapsed.
        if (!opposite.empty() && step % base == 0)
          for (size_t i = 0; i < rows.size(); ++i) {
            uint32 a = indices[i];
            auto [b, budget] = opposite[a];
            if (b != ~0u && selected[b] && (budget == limit || (!joints.empty() && step >= budget)))
              transmit(contacts, begin[a], begin[b]);
          }
        bool applied = !joints.empty() && ConstraintManager::sSolveVelocityConstraints(
            active, joints.data(), joints.data() + joints.size(), dt);
        if (!contacts.SolveVelocityConstraints(rows.data(), rows.data() + rows.size()) && !applied) {
          stalled = true;
          ++step;
          break;
        }
        if ((step + 1) % base == 0 && residual() <= tolerance) { ++step; break; }
      }
      // A later corner can close an earlier one. Keep the original
      // defect as the reference until that disturbance is resolved.
      // Return to the bearing rows as soon as a neighbor reopens them.
      float error = residual();
      bool disturbed = false;
      for (uint sweep = 0; sweep < base; ++sweep) {
        adjacent.clear();
        for (auto &n : neighbors) {
          float current = contacts.NormalError(n.row);
          if (current > n.before + tolerance) adjacent.push_back(n.row);
          else n.before = min(n.before, current);
        }
        if (adjacent.empty()) {
          if (stalled) return;
          break;
        }
        if (!contacts.SolveVelocityConstraints(adjacent.data(), adjacent.data() + adjacent.size())) break;
        disturbed = true;
        error = residual();
        if (error > tolerance) break;
      }
      if (error <= tolerance) return;
      bool improving = error < previous;
      previous = min(previous, error);
      size_t count = 0;
      for (size_t i = 0; i < rows.size(); ++i) if (selected[indices[i]] > step || (!disturbed && improving)) {
        rows[count] = rows[i];
        indices[count++] = indices[i];
      } else selected[indices[i]] = 0;
      rows.resize(count);
      if (!count || residual() <= tolerance) break;
    }
  }
};

// A sequential impulse sweep propagates support diffusively. The slowest
// mode of a column needs O(depth^2) sweeps. Treat only upright stacks this
// way: in a broad pile the total height need not describe a single chain.
inline uint stack_steps(const BodyManager &manager, const BodyID *begin, const BodyID *end,
                        const ContactConstraintManager &contacts, uint32 *first, uint32 *last,
                        Vec3Arg gravity, float dt, uint steps, uint &minimum) {
  constexpr uint limit = 512;
  if (end - begin <= 1 || gravity.IsNearZero()) return 0;
  // Physika uses the world count or a higher override for thin sheets.
  // Counts above 255 use Jolt's zero sentinel. Start from the actual
  // world setting and include every override regardless of wake order.
  if (steps >= limit || Square(float(end - begin)) <= steps) return 0;

  Vec3 up = -gravity.Normalized();
  Vec3 across = up.GetNormalizedPerpendicular();
  Vec3 side = up.Cross(across);
  Mat44 frame = Mat44(Vec4(across, 0), Vec4(side, 0), Vec4(up, 0), Vec3::sZero()).Transposed3x3();
  AABox extent;
  double sum = 0;
  // Gravity has already been applied. Exclude impacts and free falls,
  // but let a minority of sliding bodies move through a resting stack.
  float gravity_step_sq = gravity.LengthSq() * Square(dt);
  uint moving = 0;
  for (auto *id = begin; id != end; ++id) {
    const Body &body = manager.GetBody(*id);
    steps = max(steps, uint(body.GetMotionProperties()->GetNumVelocityStepsOverride()));
    if (body.GetLinearVelocity().LengthSq() > 4 * gravity_step_sq) ++moving;
    // Bound the shape in the gravity frame directly. Projecting its
    // world AABB again fattens identical layers under diagonal gravity.
    AABox bounds = body.GetShape()->GetWorldSpaceBounds(frame * body.GetCenterOfMassTransform(), Vec3::sOne());
    extent.Encapsulate(bounds);
    sum += bounds.GetSize().GetZ();
  }
  Vec3 span = extent.GetSize();
  if (sum <= 0 || Square(span.GetZ()) <= Square(span.GetX()) + Square(span.GetY())) return 0;

  // Follow the longest upward load path. A rack carrying many rows in
  // parallel costs one layer, even if a stack fits inside its bounds.
  // Only predominantly vertical normals carry the stack. A horizontal
  // push or a moving support must not shorten the path from below.
  struct Node { uint next = ~0u, depth = 0, supports = 0, chain = 1; bool visiting = false; };
  struct Edge { uint next; BodyID above; };
  UnorderedMap<BodyID, Node> nodes;
  UnorderedSet<uint64> pairs;
  Array<Edge> edges;
  Array<Node *> path;
  nodes.reserve(uint(end - begin));
  edges.reserve(last - first);
  path.reserve(end - begin);
  for (auto *c = first; c != last; ++c) {
    const Body *a, *b;
    contacts.GetAffectedBodies(*c, a, b);
    float vertical = contacts.SupportNormal(*c).Dot(up);
    if (Square(vertical) < 0.5f) continue;
    if (vertical < 0) std::swap(a, b);
    if (!a->IsDynamic() || !b->IsDynamic()) continue;
    // Multiple patches between two compounds share both velocities.
    // Count the bearing once, keeping all its solver rows.
    uint64 pair = (uint64(a->GetID().GetIndex()) << 32) | b->GetID().GetIndex();
    if (!pairs.insert(pair).second) continue;
    ++nodes[b->GetID()].supports;
    auto &from = nodes[a->GetID()];
    edges.push_back({from.next, b->GetID()});
    from.next = uint(edges.size() - 1);
  }
  // A body trapped between two shelves can load the same support in
  // both directions. Ignore back edges, retaining every outgoing branch.
  // The map is complete before taking pointers to its elements.
  uint layers = 0, chain = 0;
  for (auto &item : nodes) {
    if (item.second.depth) continue;
    path.push_back(&item.second);
    while (!path.empty()) {
      Node &node = *path.back();
      node.visiting = true;
      if (node.next == ~0u) {
        node.depth = max(node.depth, 1u);
        layers = max(layers, node.depth);
        chain = max(chain, node.chain);
        node.visiting = false;
        path.pop_back();
        continue;
      }
      const Edge &edge = edges[node.next];
      Node &above = nodes.find(edge.above)->second;
      if (!above.visiting && !above.depth) {
        path.push_back(&above);
        continue;
      }
      if (!above.visiting) {
        node.depth = max(node.depth, above.depth + 1);
        if (above.supports == 1) node.chain = max(node.chain, above.chain + 1);
      }
      node.next = edge.next;
    }
  }
  // An ascending sweep transmits support upward through many layers
  // but load travels back down one link at a time. Estimate visits per
  // layer from distinct bearings. Keep the diffusive budget when the
  // authored sweeps cannot cover this effective depth.
  float bearings = max(1.f, float(edges.size()) / max(1u, uint(nodes.size())));
  float depth = layers / bearings;
  bool parallel = bearings > 1 && depth <= steps;
  bool tipping = false;
  if (parallel) {
    // Keep the order through wake-up and impacts. Break ties by the
    // original deterministic rank, never the allocator's offset.
    struct Key { float height; uint32 rank, offset; };
    Array<Key> order;
    order.reserve(last - first);
    for (auto *c = first; c != last; ++c) {
      const Body *a, *b;
      contacts.GetAffectedBodies(*c, a, b);
      float h = (a->GetCenterOfMassPosition() + b->GetCenterOfMassPosition()).Dot(up);
      order.push_back({h, uint32(c - first), *c});
    }
    std::sort(order.begin(), order.end(), [](const Key &a, const Key &b) {
      return a.height == b.height ? a.rank < b.rank : a.height < b.height;
    });
    auto *out = first;
    for (const auto &key : order) *out++ = key.offset;

    // Parallel paths revisit each layer within the ordered sweep. A
    // sliding body down to one bearing loses that redundancy as it
    // tips. Its reaction must converge with the rest of the stack.
    for (auto &item : nodes)
      if (item.second.supports == 1 &&
          manager.GetBody(item.first).GetLinearVelocity().Cross(up).LengthSq() > gravity_step_sq / 16) {
        tipping = true;
        break;
      }
  }
  if (moving * 2 >= uint(end - begin)) return 0;
  // Below a gravity step of 0.1% of a layer, scale work with dt.
  // This bounds the work per simulated second as substeps increase.
  float height = float(sum / (end - begin));
  float fraction = min(1.0f, dt * sqrtf(gravity.Length() / (0.001f * height)));
  // A dense base must not hide the slow mode of a narrow column
  // above it. Keep the full budget for every single-support stretch.
  if (parallel && !tipping) {
    if (chain == 1) return 0;
    layers = chain;
  }
  float serial = parallel ? float(chain) : max(float(chain), depth);
  minimum = uint(min(float(limit), Square(serial) * fraction));
  return uint(min(float(limit), Square(float(layers)) * fraction) + 0.5f);
}

// Finish the stack budget after the authored sweep count. Only called
// with exclusive access to the entire island, before storing its lambdas.
inline void finish_stack(const BodyManager &manager, const IslandBuilder &islands, uint island,
                         ContactConstraintManager &contacts, const uint32 *begin, const uint32 *end,
                         Vec3Arg gravity, float dt, uint base, uint minimum, uint budget) {
  if (budget <= base) return;
  StackConvergence convergence;
  if (minimum < budget) {
    BodyID *first, *last;
    islands.GetBodiesInIsland(island, first, last);
    convergence.init(manager, first, last);
  }
  for (uint step = base + 1; step <= budget; ++step) {
    bool check = step >= minimum && step < budget && step % base == 0;
    if (check) convergence.capture();
    if (!contacts.SolveVelocityConstraints(begin, end) || (check && convergence.done(0.0005f * gravity.Length() * dt))) break;
  }
}

// A weld between independently supported bodies makes the reaction
// indeterminate. Establish bearing loads before sharing residuals through
// the weld. Always follow with the full coupled solve, including impacts.
inline void settle_support(const BodyManager &manager, const BodyID *first, const BodyID *last,
                           ContactConstraintManager &contacts, const uint32 *begin, const uint32 *end,
                           Constraint **constraints, const uint32 *start, const uint32 *stop,
                           Vec3Arg gravity, float dt) {
  if (last - first < 2 || end - begin < 2) return;
  for (; start != stop; ++start)
    if (constraints[*start]->GetSubType() == EConstraintSubType::Fixed) break;
  if (start == stop) return;
  StackConvergence convergence;
  convergence.init(manager, first, last);
  for (uint i = 0; i < 64; ++i) {
    convergence.capture();
    if (!contacts.SolveVelocityConstraints(begin, end) || convergence.done(0.0005f * gravity.Length() * dt)) break;
  }
}

JPH_NAMESPACE_END
