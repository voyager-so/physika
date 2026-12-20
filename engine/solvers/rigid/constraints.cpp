// SPDX-License-Identifier: MIT OR Apache-2.0
#include "state.h"
#include "inertia.h"
#include "iterations.h"
#include <Jolt/Physics/Constraints/FixedConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/DistanceConstraint.h>
#include <Jolt/Physics/Constraints/SwingTwistConstraint.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>

#include <Jolt/Physics/Constraints/SliderConstraint.h>
#include <Jolt/Physics/Constraints/SixDOFConstraint.h>

namespace physika::rigid {
static void require(bool valid, const char *message) {
  if (!valid) throw std::runtime_error(message);
}

// Animated bodies follow their tracks freely. Anchor each dynamic interval
// at the current pose, so a release never snaps back to the original frame.
void Solver::State::update_locks(size_t i) {
  int mask = bodies[i].locks;
  if (!mask || !bodies[i].becomes_dynamic()) return;
  if (auto it = axis_locks.find(i); it != axis_locks.end()) {
    sys.RemoveConstraint(it->second);
    axis_locks.erase(it);
  }
  Body &body = *sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]);
  // Bullet's angular factor masks world-space impulses. Jolt's angular
  // DOFs use that same frame, whereas a swing limit turns with the body.
  if (mask >> 3) {
    auto *motion = body.GetMotionProperties();
    auto mass = dynamic_mass(body.GetShape(), bodies[i].mass, bodies[i].id);
    auto allowed = EAllowedDOFs(int(EAllowedDOFs::All) & ~(mask & 0x38));
    set_mass(motion, mass, body.IsDynamic() ? allowed : EAllowedDOFs::All);
    // Project the angular velocity inherited from MoveKinematic on release.
    if (body.IsDynamic()) body.SetAngularVelocity(body.GetAngularVelocity());
  }
  if (!body.IsDynamic() || !(mask & 7)) return;
  SixDOFConstraintSettings s;
  // Blender locks the object origin, which can be offset from the hull centre.
  s.mPosition1 = s.mPosition2 = body.GetPosition();
  for (int a = 0; a < 3; ++a)
    if (mask & (1 << a)) s.MakeFixedAxis(SixDOFConstraintSettings::EAxis(a));
  axis_locks[i] = s.Create(Body::sFixedToWorld, body);
  axis_locks[i]->SetNumVelocityStepsOverride(iteration_override(settings.iterations));
  sys.AddConstraint(axis_locks[i]);
}

void Solver::State::add_constraints(std::vector<LinkSetup> &joints) {
  auto build = [&](const LinkSetup &c, float dt) {
    return make_constraint(c, c.a, c.b, dt);
  };
  Settings current = settings;
  float dt = current.step_seconds();
  cons.resize(joints.size());
  for (size_t i = 0; i < joints.size(); ++i) {
    if (!joints[i].enabled) continue;  // includes bonds consumed by glue
    cons[i] = build(joints[i], dt);
    cons[i].c->SetNumVelocityStepsOverride(iteration_override(settings.iterations));
    sys.AddConstraint(cons[i].c);
    ++stats.constraints;
  }
  // Convert world anchors to local frames while both endpoints are still
  // in their rest poses. Rebuilding from a later pose would reset limits.
  std::vector<size_t> motors;
  for (size_t i = 0; i < joints.size(); ++i)
    if (joints[i].type == "MOTOR") motors.push_back(i);
  for (auto &[frame, change] : changes) {
    for (auto &[i, c] : change.joints) joints[i] = c;
    change.apply_world(current);
    if (dt != current.step_seconds()) {
      dt = current.step_seconds();
      for (auto i : motors) change.joints.emplace(i, joints[i]);
    }
    for (auto &[i, c] : change.joints)
      replacements[frame].emplace(i, build(c, dt));
    change.joints.clear();
  }
}

ConstraintRec Solver::State::make_constraint(LinkSetup c, size_t first, size_t second, float dt) {
  if (c.type == "MOTOR" && c.enabled && dt > 0)
    for (auto &motor : c.motors)
      require(!motor.enabled || std::isfinite(motor.impulse / dt), "invalid motor force or torque");
  auto &locks = sys.GetBodyLockInterfaceNoLock();
  Body *b1 = locks.TryGetBody(ids[first]);
  Body *b2 = locks.TryGetBody(ids[second]);
  Quat q = to_quat(c.xf);
  Vec3 p(c.xf.p[0], c.xf.p[1], c.xf.p[2]);
  Quat q2 = q;
  Vec3 p2 = p;
  auto space = EConstraintSpace::WorldSpace;
  if (c.local_frames) {
    // Local metres are relative to the piece origin. Stay in local space
    // to retain small offsets even far from the world origin.
    space = EConstraintSpace::LocalToBodyCOM;
    p -= b1->GetShape()->GetCenterOfMass();
    p2 = Vec3(c.frame_b.p[0], c.frame_b.p[1], c.frame_b.p[2]) - b2->GetShape()->GetCenterOfMass();
    q2 = to_quat(c.frame_b);
  }
  Vec3 ax = q * Vec3::sAxisX(), ay = q * Vec3::sAxisY(), az = q * Vec3::sAxisZ();
  Vec3 bx = q2 * Vec3::sAxisX(), by = q2 * Vec3::sAxisY(), bz = q2 * Vec3::sAxisZ();
  Ref<Constraint> con;
  // Jolt requires a fixed joint for a zero-width hinge or slider.
  bool locked_hinge = c.type == "HINGE" && c.axes[5].lo == c.axes[5].hi;
  bool locked_slider = c.type == "SLIDER" && c.axes[0].lo == c.axes[0].hi;
  if (locked_hinge || locked_slider) c.type = "FIXED";
  // At zero radius there is no radial direction. Constrain all three translations.
  bool pin = c.type == "DISTANCE" && c.distance[1] == 0;
  if (pin) c.type = "POINT";
  if (c.type == "DISTANCE") {
    DistanceConstraintSettings s;
    s.mSpace = space;
    s.mPoint1 = RVec3(p);
    s.mPoint2 = RVec3(p2);
    s.mMinDistance = c.distance[0];
    s.mMaxDistance = c.distance[1];
    con = s.Create(*b1, *b2);
  } else if (c.type == "CONE_TWIST") {
    SwingTwistConstraintSettings s;
    s.mSpace = space;
    s.mPosition1 = RVec3(p);
    s.mPosition2 = RVec3(p2);
    s.mTwistAxis1 = ax;
    // Jolt builds (twist, plane cross twist, plane) as its XYZ basis.
    s.mPlaneAxis1 = az;
    s.mTwistAxis2 = bx;
    s.mPlaneAxis2 = bz;
    s.mPlaneHalfConeAngle = c.swing[0];
    s.mNormalHalfConeAngle = c.swing[1];
    s.mTwistMinAngle = c.twist[0];
    s.mTwistMaxAngle = c.twist[1];
    con = s.Create(*b1, *b2);
  } else if (c.type == "FIXED") {
    FixedConstraintSettings s;
    s.mSpace = space;
    s.mAutoDetectPoint = false;
    s.mPoint1 = RVec3(p);
    s.mPoint2 = RVec3(p2);
    s.mAxisX1 = ax;
    s.mAxisX2 = bx;
    s.mAxisY1 = ay;
    s.mAxisY2 = by;
    if (locked_slider) s.mPoint1 += ax * c.axes[0].lo;
    if (locked_hinge) {
      Quat offset = Quat::sRotation(az, c.axes[5].lo);
      s.mAxisX1 = offset * ax;
      s.mAxisY1 = offset * ay;
    }
    con = s.Create(*b1, *b2);
  } else if (c.type == "POINT") {
    PointConstraintSettings s;
    // Reduce the residual from integrating a rotating lever by 0.8^32 < 0.001.
    s.mNumPositionStepsOverride = 32;
    s.mSpace = space;
    s.mPoint1 = RVec3(p);
    s.mPoint2 = RVec3(p2);
    con = s.Create(*b1, *b2);
  } else if (c.type == "HINGE") {
    HingeConstraintSettings s;
    s.mSpace = space;
    s.mPoint1 = RVec3(p);
    s.mPoint2 = RVec3(p2);
    s.mHingeAxis1 = az;
    s.mHingeAxis2 = bz;  // Blender's hinge turns about the constraint object's Z
    s.mNormalAxis1 = ax;
    s.mNormalAxis2 = bx;
    auto &a = c.axes[5];
    if (a.lo <= a.hi) {
      require(a.lo >= -JPH_PI && a.hi <= JPH_PI, "hinge limits must be within +/- pi");
      // Center intervals excluding zero by rotating the reference normal.
      float offset = std::clamp(0.f, a.lo, a.hi);
      s.mNormalAxis1 = Quat::sRotation(az, offset) * ax;
      s.mLimitsMin = a.lo - offset;
      s.mLimitsMax = a.hi - offset;
    }
    con = s.Create(*b1, *b2);
  } else if (c.type == "SLIDER") {
    SliderConstraintSettings s;
    s.mSpace = space;
    s.mPoint1 = RVec3(p);
    s.mPoint2 = RVec3(p2);
    s.mSliderAxis1 = ax;
    s.mSliderAxis2 = bx;
    s.mNormalAxis1 = ay;
    s.mNormalAxis2 = by;
    auto &a = c.axes[0];
    if (a.lo <= a.hi) {
      float offset = std::clamp(0.f, a.lo, a.hi);
      s.mPoint1 += ax * offset;
      s.mLimitsMin = a.lo - offset;
      s.mLimitsMax = a.hi - offset;
    }
    con = s.Create(*b1, *b2);
  } else {
    using Axis = SixDOFConstraintSettings::EAxis;
    SixDOFConstraintSettings s;
    s.mSpace = space;
    s.mPosition1 = RVec3(p);
    s.mPosition2 = RVec3(p2);
    s.mAxisX1 = ax;
    s.mAxisX2 = bx;
    s.mAxisY1 = ay;
    s.mAxisY2 = by;
    s.mSwingType = ESwingType::Pyramid;
    Vec3 locked_angles = Vec3::sZero();
    for (int i = 0; i < 6; ++i) {
      auto axis = Axis(i);
      auto &a = c.axes[i];
      if (c.type == "PISTON" && i % 3 != 0) {
        s.MakeFixedAxis(axis);
      } else if (a.lo <= a.hi) {
        require(i < 3 || (a.lo >= -JPH_PI && a.hi <= JPH_PI), "angular limits must be within +/- pi");
        if (a.lo == a.hi && a.lo != 0) {
          // Jolt's fully locked fast path ignores numerical offsets.
          if (i < 3) {
            s.mPosition1 += (i == 0 ? ax : i == 1 ? ay : az) * a.lo;
          } else {
            locked_angles.SetComponent(i - 3, a.lo);
          }
          s.MakeFixedAxis(axis);
        } else {
          s.SetLimitedAxis(axis, a.lo, a.hi);
        }
      }
      if (c.type == "GENERIC_SPRING" && !s.IsFixedAxis(axis))
        s.mMotorSettings[i].mSpringSettings = SpringSettings(ESpringMode::StiffnessAndDamping, a.stiffness, a.damping);
    }
    if (!locked_angles.IsNearZero()) {
      Quat frame2 = q2 * Quat::sEulerAngles(locked_angles).Conjugated();
      s.mAxisX2 = frame2.RotateAxisX();
      s.mAxisY2 = frame2.RotateAxisY();
    }
    auto *six = static_cast<SixDOFConstraint *>(s.Create(*b1, *b2));
    con = six;
    // Position motors drive the authored equilibrium independently of hard stops.
    if (c.type == "GENERIC_SPRING") {
      auto &t = c.linear_target;
      auto &r = c.angular_target;
      six->SetTargetPositionCS(Vec3(t[0], t[1], t[2]));
      six->SetTargetOrientationCS(Quat::sEulerAngles(Vec3(r[0], r[1], r[2])));
      for (int i = 0; i < 6; ++i)
        if (!six->IsFixedAxis(Axis(i)) && s.mMotorSettings[i].mSpringSettings.HasStiffnessOrDamping())
          six->SetMotorState(Axis(i), EMotorState::PositionAndVelocity);
    } else if (c.type == "MOTOR" && c.enabled && dt > 0) {
      // Blender drives A relative to B. Jolt drives B relative to A.
      auto &lin = c.motors[0], &ang = c.motors[1];
      if (lin.enabled) {
        six->GetMotorSettings(Axis::TranslationX).SetForceLimit(lin.impulse / dt);
        six->SetTargetVelocityCS(-lin.velocity * Vec3::sAxisX());
        six->SetMotorState(Axis::TranslationX, EMotorState::Velocity);
      }
      if (ang.enabled) {
        six->GetMotorSettings(Axis::RotationX).SetTorqueLimit(ang.impulse / dt);
        six->SetTargetAngularVelocityCS(-ang.velocity * Vec3::sAxisX());
        six->SetMotorState(Axis::RotationX, EMotorState::Velocity);
      }
    }
  }
  con->SetEnabled(c.enabled != 0);
  uint64_t pair = c.enabled && c.nocoll ? PairFilter::key((uint32_t)first, (uint32_t)second) : 0;
  return {c.type, con, c.break_force(), c.torque, c.breaking != 0, true,
          c.type == "FIXED" && !locked_hinge && !locked_slider, pair, b1->GetID(), b2->GetID()};
}

}  // namespace physika::rigid
