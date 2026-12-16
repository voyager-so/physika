// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solids.h"
#include <Jolt/Jolt.h>
#include <Jolt/Physics/Collision/Shape/EmptyShape.h>
#include <Jolt/Core/UnorderedSet.h>
#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Collision/Shape/CompoundShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include "sweep.h"

namespace physika::dust {
using namespace JPH;

static Vec3 lerp(Vec3 x, Vec3 y, float t) { return x + (y-x)*t; }

struct Solids::Data {
  struct Body {
    RefConst<Shape> shape;
    Mat44 from, to;
    AABox bounds;
    std::vector<Mat44> intermediate;
    size_t owner = 0;
    float bend = 0, offset = 0;

    const Mat44 &at(int k) const {
      return k == 0 ? from : k > int(intermediate.size()) ? to : intermediate[k-1];
    }

    // Each interval uses the same subdivision so a ray fraction is
    // also a time fraction. Limit the rotation of each chord to 15°.
    void sample() {
      bend = 0;
      if (shape->GetSubType() == EShapeSubType::Sphere) return;
      int intervals = int(intermediate.size()) + 1;
      float cosine = 1;
      for (int i = 0; i < intervals; ++i) {
        auto &a = at(i), &b = at(i+1);
        if (a.GetRotation() != b.GetRotation())
          cosine = std::min(cosine, std::abs(a.GetQuaternion().Dot(b.GetQuaternion())));
      }
      bend = 1-cosine;
      if (cosine >= .99144486f) return;
      int steps = int(std::ceil(24 * std::acos(cosine) / JPH_PI));
      bend = 1-std::cos(std::acos(cosine)/steps);
      std::vector<Mat44> samples;
      samples.reserve(intervals*steps-1);
      for (int i = 0; i < intervals; ++i) {
        auto &a = at(i), &b = at(i+1);
        if (i) samples.push_back(a);
        for (int j = 1; j < steps; ++j) {
          float t = float(j)/steps;
          Vec3 p = lerp(a.GetTranslation(), b.GetTranslation(), t);
          samples.push_back(Mat44::sRotationTranslation(a.GetQuaternion().SLERP(b.GetQuaternion(), t), p));
        }
      }
      intermediate.swap(samples);
    }
  };
  struct Node {
    AABox bounds;
    size_t next, body;
    // Parallel, diagonal slats can all share a world bounding box.
    // A second slab along their thin axis separates whole subtrees.
    Vec3 axis = Vec3::sZero();
    float low = 0, high = 0;
  };
  struct Child { size_t parent, index; Mat44 local; };
  struct Source {
    RefConst<Shape> shape;
    Mat44 pose;
    bool active, compound;
    int begin = 0, end = INT_MAX;
  };
  std::vector<Source> sources;
  bool changed = false;
  std::vector<size_t> born, retired;
  void append(const Source &source);
  std::vector<Body> bodies;
  std::vector<size_t> roots, leaves;
  std::vector<Child> children;
  std::vector<size_t> order;
  std::vector<Node> tree;
  int intervals = 1, recorded = 0, offset = 0;

  struct Departure { const Body *body; Vec3 point; };
  struct Contact {
    float fraction = 1;
    Vec3 point, normal;
  };
  const Body *cast(Vec3 a, Vec3 b, int interval, float time, const Departure *departures, int count,
                   const std::function<bool(size_t)> &accept, Contact &contact) const {
    auto &[fraction, point, normal] = contact;
    AABox path(Vec3::sMin(a,b), Vec3::sMax(a,b));
    const Body *solid = nullptr;
    for (size_t i = 0; i < tree.size();) {
      auto &node = tree[i];
      if (!node.bounds.Overlaps(path)) { i = node.next; continue; }
      if (node.axis != Vec3::sZero()) {
        float x = a.Dot(node.axis), y = b.Dot(node.axis);
        if (std::min(x,y) > node.high || std::max(x,y) < node.low) { i = node.next; continue; }
      }
      if (++i != node.next) continue;
      auto &body = bodies[node.body];
      auto &source = sources[body.owner];
      if (interval + offset < source.begin || interval + offset >= source.end) continue;
      if (accept && !accept(body.owner)) continue;
      auto local = [](const Mat44 &pose, Vec3 p) {
        return pose.Multiply3x3Transposed(p-pose.GetTranslation());
      };
      int steps = body.intermediate.empty() ? 1 : (int(body.intermediate.size())+1) / intervals;
      int first = std::min(int(time*steps), steps-1);
      auto pose = [&](int k) -> const Mat44 & {
        return body.at(body.intermediate.empty() ? k : interval*steps+k);
      };
      Vec3 start_local = lerp(local(pose(first), a), local(pose(first+1), a), time*steps-first);
      // Keep each resolved exit at this instant. Overlapping solids
      // can share an exit, while new obstacles need the entire sweep.
      for (int j = count-1; j >= 0; --j)
        if (departures[j].body == &body) {
          // The constrained remainder slides in this contact frame.
          // Sampling the original world line would start inside again.
          start_local = departures[j].point;
          first = steps-1;
          break;
        }
      float begin = 0;
      for (int k = first; k < steps && begin <= fraction; ++k) {
        float finish = k+1 == steps ? 1 : (float(k+1)/steps-time)/(1-time);
        Vec3 target = local(pose(k+1), k+1 == steps ? b : lerp(a,b,finish));
        RayCast ray(start_local, target-start_local);
        RayCastResult hit;
        bool found;
        if (departures) {
          found = body.shape->CastRay(ray, {}, hit);
        } else {
          Crossing crossing;
          RayCastSettings settings;
          settings.mTreatConvexAsSolid = false;
          body.shape->CastRay(ray, settings, {}, crossing);
          found = crossing.HadHit();
          if (found) hit = crossing.mHit;
        }
        if (!found) {
          start_local = target;
          begin = finish;
          continue;
        }
        float f = begin + (finish-begin)*hit.mFraction;
        if (solid && f >= fraction) break;
        fraction = f;
        solid = &body;
        point = ray.GetPointOnRay(hit.mFraction);
        normal = body.shape->GetSurfaceNormal(hit.mSubShapeID2, point);
        if (hit.mFraction == 0) {
          // Recover an embedded source along the nearest face normal.
          Vec3 offset = normal * (body.shape->GetLocalBounds().GetSize().Length() + .001f);
          RayCast reverse(point + offset, -offset);
          RayCastResult exit;
          if (body.shape->CastRay(reverse, {}, exit)) point = reverse.GetPointOnRay(exit.mFraction);
        } else if (normal.Dot(ray.mDirection) > 0) normal = -normal;
        break;
      }
    }
    return solid;
  }

  // Preorder with escape indices: a miss skips the entire subtree.
  void build(size_t lo, size_t hi) {
    size_t index = tree.size();
    AABox box;
    for (size_t i = lo; i < hi; ++i) box.Encapsulate(bodies[order[i]].bounds);
    tree.push_back({box, 0, order[lo]});
    if (hi-lo > 1) {
      int axis = box.GetExtent().GetHighestComponentIndex();
      size_t mid = (lo+hi)/2;
      std::nth_element(order.begin()+lo, order.begin()+mid, order.begin()+hi, [&](size_t a, size_t b) {
        float x = bodies[a].bounds.GetCenter()[axis], y = bodies[b].bounds.GetCenter()[axis];
        return x == y ? a < b : x < y;
      });
      build(lo, mid);
      size_t right = tree.size();
      build(mid, hi);
      auto &a = tree[index+1], &b = tree[right];
      if (a.axis == b.axis) {
        tree[index].axis = a.axis;
        tree[index].low = std::min(a.low, b.low);
        tree[index].high = std::max(a.high, b.high);
      }
    } else {
      auto &body = bodies[order[lo]];
      if (body.from == body.to && body.intermediate.empty()) {
        auto local = body.shape->GetLocalBounds();
        int d = local.GetExtent().GetLowestComponentIndex();
        auto &node = tree[index];
        node.axis = body.to.GetColumn3(d);
        float center = node.axis.Dot(body.to.GetTranslation());
        float padding = 16*FLT_EPSILON*(box.mMin.Abs()+box.mMax.Abs()).ReduceMax();
        node.low = center + local.mMin[d] - padding;
        node.high = center + local.mMax[d] + padding;
      }
    }
    tree[index].next = tree.size();
  }
};

Solids::Solids() : data(new Data) {}
Solids::~Solids() = default;

static Mat44 transform(const Shape *shape, const float *p, const float *q) {
  Quat rotation(q[0], q[1], q[2], q[3]);
  auto center = Vec3(p[0],p[1],p[2]) + rotation * shape->GetCenterOfMass();
  if (shape->GetSubType() == EShapeSubType::Sphere) return Mat44::sTranslation(center);
  return Mat44::sRotationTranslation(rotation, center);
}

void Solids::add(const JPH::Body &body, const PieceSetup &record, int birth) {
  data->sources.push_back({body.GetShape(), body.GetCenterOfMassTransform(),
                           record.becomes_dynamic(), record.children && record.children->size() > 1});
  if (birth) {
    data->sources.back().begin = birth;
    data->born.push_back(data->sources.size()-1);
  }
  data->append(data->sources.back());
}

// Each consumer uses the most recent shape at its next sweep.
void Solids::retire(size_t id, const JPH::Body &body, int end) {
  // Chips consume one substep immediately. Smoke consumes a complete
  // trajectory later, including the intervals before the split.
  if (!end) {
    replace(id, *new EmptyShape());
    return;
  }
  auto &source = data->sources[id];
  source.end = end;
  source.pose = body.GetCenterOfMassTransform();
  data->retired.push_back(id);
}

void Solids::begin_frame() {
  for (auto id : data->born) data->sources[id].begin = 0;
  for (auto id : data->retired) {
    data->sources[id].end = INT_MAX;
    replace(id, *new EmptyShape());
  }
  data->born.clear();
  data->retired.clear();
}

void Solids::replace(size_t id, const Shape &shape) {
  data->sources[id].shape = &shape;
  data->changed = true;
}

void Solids::Data::append(const Source &source) {
  size_t root = bodies.size();
  size_t owner = roots.size();
  roots.push_back(root);
  auto pose = source.pose;
  const Shape *shape = source.shape;
  bodies.push_back({shape, pose, pose, {}, {}, owner});
  // Recover against one convex piece at a time. Active mesh parts
  // can sit inside COM decorators, even under an authored compound.
  // Passive mesh shells keep their paired triangle BVHs together.
  auto visit = [&](auto &self, const Shape *part, Mat44 local) -> void {
    bool active = source.active;
    if (active && part->GetSubType() == EShapeSubType::OffsetCenterOfMass) {
      auto *shift = static_cast<const OffsetCenterOfMassShape *>(part);
      self(self, shift->GetInnerShape(), local * Mat44::sTranslation(-shift->GetOffset()));
    } else if (active && part->GetSubType() == EShapeSubType::RotatedTranslated) {
      auto *rotated = static_cast<const RotatedTranslatedShape *>(part);
      self(self, rotated->GetInnerShape(), local * Mat44::sRotation(rotated->GetRotation()));
    } else if (part->GetType() == EShapeType::Compound &&
               (active || (part == shape && source.compound))) {
      for (auto &child : static_cast<const CompoundShape *>(part)->GetSubShapes())
        self(self, child.mShape, local * Mat44::sRotationTranslation(child.GetRotation(), child.GetPositionCOM()));
    } else if (part == shape) {
      if (part->GetSubType() != EShapeSubType::Empty) leaves.push_back(root);
    } else {
      size_t index = bodies.size();
      children.push_back({root, index, local});
      leaves.push_back(index);
      bodies.push_back({part, pose * local, pose * local, {}, {}, owner});
    }
  };
  visit(visit, shape, Mat44::sIdentity());
}

// The previous sweep is consumed before the next substep. Delay allocating
// a trajectory until the surface moves, then restore the stationary prefix
// so changes of speed and reversals retain their exact timing.
void Solids::record(const Frame &poses) {
  for (auto &[id, t] : poses) {
    auto &b = data->bodies[data->roots[id]];
    if (!data->recorded) b.intermediate.clear();
    auto pose = transform(b.shape, t.data(), t.data()+3);
    if (b.intermediate.empty()) {
      if (pose == b.to)
        continue;
      b.intermediate.resize(data->recorded, b.to);
    }
    b.intermediate.push_back(pose);
  }
  ++data->recorded;
}

void Solids::update(const Frame &poses, const Frame &animated, bool first, int offset) {
  data->offset = offset;
  data->intervals = 1;
  if (data->changed) {
    // Rebuild leaves once for the whole batch. Rebase the previous
    // endpoint and this frame's samples to the new local centre of mass.
    auto bodies = std::move(data->bodies);
    auto roots = std::move(data->roots);
    data->bodies.clear();
    data->roots.clear();
    data->children.clear();
    data->leaves.clear();
    for (size_t i = 0; i < roots.size(); ++i) {
      auto &old = bodies[roots[i]];
      auto source = data->sources[i];
      Vec3 delta = source.shape->GetCenterOfMass() - old.shape->GetCenterOfMass();
      source.pose = old.to.PreTranslated(delta);
      data->append(source);
      if (data->recorded) {
        auto &path = data->bodies[data->roots.back()].intermediate;
        path = std::move(old.intermediate);
        if (delta != Vec3::sZero())
          for (auto &pose : path) pose = pose.PreTranslated(delta);
      }
    }
    data->changed = false;
  }
  for (auto &b : data->bodies) b.from = b.to;
  if (!data->recorded)
    for (size_t i : data->roots) data->bodies[i].intermediate.clear();
  for (auto *frame : {&poses, &animated})
    for (auto &[id, t] : *frame) {
      auto &b = data->bodies[data->roots[id]];
      b.to = transform(b.shape, t.data(), t.data()+3);
    }
  if (!data->retired.empty()) {
    data->intervals = data->recorded + 1;
    for (auto id : data->retired) {
      if (offset + data->intervals < data->sources[id].end) continue;
      auto &b = data->bodies[data->roots[id]];
      b.to = data->sources[id].pose;
      if (!b.intermediate.empty()) b.intermediate.resize(data->recorded, b.to);
    }
  }
  for (size_t i : data->roots) {
    auto &b = data->bodies[i];
    if (first) b.from = b.to;
    if (data->recorded && (b.from != b.to || !b.intermediate.empty())) {
      b.intermediate.resize(data->recorded, b.from);
      data->intervals = data->recorded + 1;
    }
    b.sample();
  }
  data->recorded = 0;
  for (auto &child : data->children) {
    auto &parent = data->bodies[child.parent], &leaf = data->bodies[child.index];
    leaf.to = parent.to * child.local;
    leaf.bend = parent.bend;
    leaf.offset = child.local.GetTranslation().Length();
    leaf.intermediate.clear();
    for (auto &pose : parent.intermediate) leaf.intermediate.push_back(pose * child.local);
  }
  data->tree.clear();
  data->order = data->leaves;
  for (size_t i : data->order) {
    auto &b = data->bodies[i];
    // Sphere spin leaves the boundary unchanged. A chord between two
    // rotating local coordinates would cut through a stationary sphere.
    if (b.shape->GetSubType() == EShapeSubType::Sphere) {
      b.to = Mat44::sTranslation(b.to.GetTranslation());
      for (auto &pose : b.intermediate) pose = Mat44::sTranslation(pose.GetTranslation());
    }
    if (first) b.from = b.to;
    AABox box = b.shape->GetLocalBounds();
    b.bounds = box.Transformed(b.from);
    b.bounds.Encapsulate(box.Transformed(b.to));
    for (auto &pose : b.intermediate) b.bounds.Encapsulate(box.Transformed(pose));
    // A thin rotating tip may reach beyond both ends of a short arc.
    if (b.bend > 0)
      b.bounds.ExpandBy(Vec3::sReplicate(b.bend * (b.offset + box.GetSize().Length())));
  }
  if (!data->order.empty()) data->build(0, data->order.size());
}

void Solids::visit_bounds(const AABox &path, const std::function<void(const AABox &)> &visit) const {
  for (size_t i = 0; i < data->tree.size();) {
    auto &node = data->tree[i];
    if (!node.bounds.Overlaps(path)) i = node.next;
    else if (++i == node.next) visit(node.bounds);
  }
}

bool Solids::crossing(const Vec3 &from, const Vec3 &to, Hit &hit,
                      const std::function<bool(size_t)> &accept) const {
  Data::Contact contact;
  auto *body = data->cast(from, to, 0, 0, nullptr, 0, accept, contact);
  if (!body) return false;
  hit = {body->owner, contact.fraction, body->to * contact.point, body->to.Multiply3x3(contact.normal)};
  return true;
}

bool Solids::move(XYZ start, XYZ &end, XYZ &velocity, float dt, float time) const {
  if (dt == 0 || time >= 1) return true;
  Vec3 a(start[0],start[1],start[2]), b(end[0],end[1],end[2]);
  Vec3 v(velocity[0],velocity[1],velocity[2]);
  // Air integration supplies one frame trajectory. Split that line at
  // rigid samples, changing the remainder only after an actual contact.
  int steps = data->intervals;
  Vec3 target = b;
  float elapsed = time * steps;
  for (int k = std::min(int(elapsed), steps-1); k < steps; ++k) {
    time = std::max(0.f, elapsed-k);
    b = k+1 == steps ? target : lerp(a, target, (1-time)/(steps-k-time));
    Vec3 remaining = target - b;
    constexpr int max_contacts = 4;
    Data::Departure departures[max_contacts];
    int count = 0;
    for (int contact = 0; contact <= max_contacts; ++contact) {
      Data::Contact hit;
      auto *solid = data->cast(a, b, k, time, departures, count, {}, hit);
      if (!solid) break;
      if (contact == max_contacts) return false;
      auto &[fraction, point, normal] = hit;
      int stride = (int(solid->intermediate.size())+1) / steps;
      auto &from = solid->at(k*stride), &to = solid->at((k+1)*stride);
      Vec3 past = from * point, now = to * point;
      Vec3 n = to.Multiply3x3(normal);
      Vec3 travel = now - past;
      v -= n * std::min(0.f, n.Dot(v - travel/(dt/steps)));
      // Drag makes mean travel differ from terminal velocity. Project
      // each independently, preserving the tangential air displacement.
      int end_interval = std::min(steps, data->sources[solid->owner].end);
      remaining -= n * std::min(0.f, n.Dot(remaining - travel * float(end_interval-k-1)));
      a = lerp(a, b, fraction);
      b += n * std::max(0.f, skin - n.Dot(b-now));
      time += (1-time)*fraction;
      if (fraction > 0) count = 0;
      departures[count++] = {solid, point + normal*skin};
    }
    if (count) target = b + remaining;
    a = b;
  }
  end = {b.GetX(),b.GetY(),b.GetZ()};
  velocity = {v.GetX(),v.GetY(),v.GetZ()};
  return true;
}
}
