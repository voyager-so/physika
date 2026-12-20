// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once

#include <algorithm>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/TriangleShape.h>

// A polytope plus a ball. Jolt's hull radius instead bevels the *inside*
// and vanishes for planar hulls. Use the same support map for GJK, EPA and
// linear casts. Scale is baked into the vertices before adding the shell.
class MarginShape final : public JPH::ConvexShape {
  using Vec3 = JPH::Vec3;
  using Vec3Arg = JPH::Vec3Arg;
  JPH::RefConst<ConvexShape> core;
  // Geometry and margin are immutable. Both the broad phase and
  // relative-pose validation query these bounds on every step.
  JPH::AABox bounds;
  float inner;
  JPH::HullSupport points;

  void set_bounds(JPH::AABox box, float radius) {
    bounds = box;
    bounds.ExpandBy(Vec3::sReplicate(points.GetConvexRadius()));
    inner = radius + points.GetConvexRadius();
  }

  struct Map final : Support {
    const MarginShape &shape;
    float scale;
    bool include;
    Map(const MarginShape &s, float k, bool i) : shape(s), scale(k), include(i) {}
    Vec3 GetSupport(Vec3Arg d) const override {
      Vec3 best = shape.points.GetSupport(d);
      return scale * (include ? best + shape.points.GetConvexRadius() * d.NormalizedOr(Vec3::sAxisX()) : best);
    }
    float GetConvexRadius() const override { return include ? 0 : scale * shape.points.GetConvexRadius(); }
  };

 public:
  // Points and segments have a support map but no polygonal faces.
  MarginShape(Vec3Arg a, Vec3Arg b, float r)
      : ConvexShape(JPH::EShapeSubType::UserConvex1) {
    points.reset(2, r);
    points.set(0, a);
    points.set(1, b);
    set_bounds(JPH::AABox(Vec3::sMin(a, b), Vec3::sMax(a, b)), 0);
  }
  MarginShape(const JPH::ConvexHullShape *hull, float r)
      : ConvexShape(JPH::EShapeSubType::UserConvex1), core(hull) {
    points.reset(hull->GetNumPoints(), r);
    for (JPH::uint i = 0; i < hull->GetNumPoints(); ++i) points.set(i, hull->GetPoint(i));
    set_bounds(core->GetLocalBounds(), core->GetInnerRadius());
  }
  MarginShape(Vec3Arg a, Vec3Arg b, Vec3Arg c, float r)
      : ConvexShape(JPH::EShapeSubType::UserConvex1), core(new JPH::TriangleShape(a, b, c)) {
    points.reset(3, r);
    points.set(0, a);
    points.set(1, b);
    points.set(2, c);
    set_bounds(core->GetLocalBounds(), core->GetInnerRadius());
  }

  bool triangle() const { return core && core->GetSubType() == JPH::EShapeSubType::Triangle; }
  const Support *GetSupportFunction(ESupportMode mode, SupportBuffer &buffer, Vec3Arg scale) const override {
    JPH_ASSERT(scale == Vec3::sReplicate(scale.GetX()));
    if (scale.GetX() == 1 && mode != ESupportMode::IncludeConvexRadius) return &points;
    return new (&buffer) Map(*this, scale.GetX(), mode == ESupportMode::IncludeConvexRadius);
  }
  void GetSupportingFace(const JPH::SubShapeID &id, Vec3Arg d, Vec3Arg scale,
                         JPH::Mat44Arg transform, SupportingFace &face) const override {
    if (!core) return;
    core->GetSupportingFace(id, d, scale, transform, face);
    if (core->GetSubType() == JPH::EShapeSubType::Triangle &&
        core->GetSurfaceNormal(id, points.point(0)).Dot(d) > 0)
      std::reverse(face.begin(), face.end());
    float radius = points.GetConvexRadius();
    Vec3 offset = transform.Multiply3x3(-radius * scale.GetX() * d.NormalizedOr(Vec3::sAxisX()));
    for (auto &v : face) v += offset;
  }
  JPH::AABox GetLocalBounds() const override { return bounds; }
  Vec3 GetCenterOfMass() const override { return core ? core->GetCenterOfMass() : Vec3::sZero(); }
  float GetInnerRadius() const override { return inner; }
  Vec3 GetSurfaceNormal(const JPH::SubShapeID &id, Vec3Arg p) const override {
    if (!core) {
      Vec3 axis = points.point(1) - points.point(0), delta = p - points.point(0);
      float length_sq = axis.LengthSq();
      if (length_sq > 0) delta -= axis * std::clamp(delta.Dot(axis) / length_sq, 0.f, 1.f);
      return delta.NormalizedOr(Vec3::sAxisX());
    }
    return core->GetSurfaceNormal(id, p);
  }
  // The collision shell adds no material to the hull.
  JPH::MassProperties GetMassProperties() const override { return core ? core->GetMassProperties() : JPH::MassProperties{}; }
  float GetVolume() const override { return core ? core->GetVolume() : 0; }
  Stats GetStats() const override { return Stats(sizeof(*this) + points.bytes(), points.size() - 2); }
  void CollideSoftBodyVertices(JPH::Mat44Arg transform, Vec3Arg scale,
                               const JPH::CollideSoftBodyVertexIterator &vertices,
                               JPH::uint count, int index) const override {
    if (core) core->CollideSoftBodyVertices(transform, scale, vertices, count, index);
  }
};
