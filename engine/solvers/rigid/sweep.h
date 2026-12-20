// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once

#include <Jolt/Geometry/RayAABox.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/TransformedShape.h>

JPH_NAMESPACE_BEGIN

inline bool skip_duplicate_cast(const Body &a, const Body &b, Vec3Arg da, Vec3Arg db) {
  if (min(a.GetShape()->GetInnerRadius(), b.GetShape()->GetInnerRadius()) <= cDefaultCollisionTolerance) {
    // Only one absolute sweep may reach the other body's initial
    // bounds. Mirror Jolt's broad phase before breaking a tie by
    // the contribution along relative motion.
    auto reaches = [](const Body &from, const Body &to, Vec3Arg delta) {
      AABox box = from.GetShape()->GetWorldSpaceBounds(from.GetCenterOfMassTransform(), Vec3::sOne());
      const AABox &target = to.GetWorldSpaceBounds();
      return RayAABox(box.GetCenter(), RayInvDirection(delta),
                      target.mMin - box.GetExtent(), target.mMax + box.GetExtent()) <= 1;
    };
    bool ab = reaches(a, b, da), ba = reaches(b, a, db);
    if (ab != ba) return ba;
    // da·(da-db) - db·(db-da) = |da|² - |db|².
    float x = da.LengthSq(), y = db.LengthSq();
    if (x != y) return x < y;
  }
  return a.GetID() > b.GetID();
}

// A speculative tangent can cut across a trajectory that clears an edge.
// Pose alone can't tell whether we'll defer the contact to a sweep.
inline bool sphere_sweep_pair(const Body &a, const Body &b, const PhysicsSettings &settings, float dt) {
  auto type = a.GetShape()->GetType();
  bool stationary = b.IsStatic() || (b.IsKinematic() && b.GetLinearVelocity() == Vec3::sZero() &&
                                     b.GetAngularVelocity() == Vec3::sZero());
  return stationary && a.IsDynamic() && (a.GetShape()->GetSubType() == EShapeSubType::Sphere ||
         type == EShapeType::Compound || type == EShapeType::Decorated) &&
         a.GetMotionProperties()->GetMotionQuality() == EMotionQuality::LinearCast &&
         (a.GetLinearVelocity() * dt).LengthSq() > Square(settings.mLinearCastThreshold * a.GetShape()->GetInnerRadius());
}

inline bool defer_to_sweep(const Body &a, const Body &b, const CollideShapeResult &hit,
                           const PhysicsSettings &settings, float dt) {
  if (hit.mPenetrationDepth >= -settings.mPenetrationSlop || !sphere_sweep_pair(a, b, settings, dt))
    return false;

  // Jolt rotates before casting the remaining translation. Resolve the
  // sphere in that frame, including a compound child's offset and scale.
  SubShapeID id = hit.mSubShapeID1, rest;
  auto *leaf = a.GetShape()->GetLeafShape(id, rest);
  if (!leaf || leaf->GetSubType() != EShapeSubType::Sphere) return false;
  Vec3 offset = Vec3::sZero(), scale = Vec3::sOne();
  Quat rotation = a.GetRotation();
  for (auto *shape = a.GetShape(); shape != leaf;) {
    auto child = shape->GetSubShapeTransformedShape(id, offset, rotation, scale, rest);
    if (!child.mShape || child.mShape == shape) return false;
    offset = child.mShapePositionCOM;
    rotation = child.mShapeRotation;
    scale = child.GetShapeScale();
    shape = child.mShape;
    id = rest;
  }
  float radius = leaf->GetInnerRadius() * scale.Abs().ReduceMin();
  Vec3 turn = a.GetAngularVelocity() * dt;
  float angle = turn.Length();
  Vec3 rotated = angle > 1.e-6f ? Quat::sRotation(turn / angle, angle) * offset : offset;

  // Check support where the sphere would reach the tangent plane.
  // Testing only the original polygon would truncate a flat slide if
  // the impact lies across a seam or on another compound child.
  Vec3 normal = hit.mPenetrationAxis.Normalized();
  float closing = a.GetLinearVelocity().Dot(normal);
  float gap = -hit.mPenetrationDepth - (rotated - offset).Dot(normal);
  // Rotation alone reaches the plane before the translation cast.
  if (gap <= 0 || closing * dt < gap) return false;
  Vec3 travel = a.GetLinearVelocity() * (gap / closing);
  Quat inv = b.GetRotation().Conjugated();
  Vec3 center = inv * (Vec3(a.GetCenterOfMassPosition() - b.GetCenterOfMassPosition()) + rotated + travel);
  // Allow transform roundoff only. A different ledge can lie inside
  // penetration slop without touching the sphere anywhere on its path.
  float error = min(settings.mPenetrationSlop, 8 * FLT_EPSILON * (center.Abs().ReduceMax() + radius));
  RayCast ray(center, (inv * normal) * (radius + error));
  RayCastResult support;
  return !b.GetShape()->CastRay(ray, SubShapeIDCreator(), support) ||
         support.mFraction * (radius + error) < radius - error;
}

JPH_NAMESPACE_END
