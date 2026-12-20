# Physika engine. SPDX-License-Identifier: MIT OR Apache-2.0
cmake_minimum_required(VERSION 3.20...3.24)
project(physika_engine C CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PHYSIKA_TEST_ASAN "Test with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(PHYSIKA_TEST_TSAN "Test with ThreadSanitizer" OFF)
if(PHYSIKA_TEST_ASAN OR PHYSIKA_TEST_TSAN)
  if(PHYSIKA_TEST_ASAN AND PHYSIKA_TEST_TSAN)
    message(FATAL_ERROR "Use separate build directories for ASan and TSan")
  endif()
  if(CMAKE_CONFIGURATION_TYPES OR NOT CMAKE_BUILD_TYPE STREQUAL "Debug" OR
     NOT CMAKE_C_COMPILER_ID MATCHES "Clang" OR NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "Sanitizer tests require a single-config Clang Debug build")
  endif()
  if(PHYSIKA_TEST_ASAN)
    set(sanitizer -fsanitize=address,undefined)
  else()
    set(sanitizer -fsanitize=thread)
  endif()
  add_compile_options(${sanitizer} -fno-sanitize-recover=all -fno-omit-frame-pointer -O1 -g)
  add_link_options(${sanitizer})
endif()
# Call at the end of each directory that adds tests. Instrumented runs are
# several times slower. Suppressions cover only the system Vulkan driver.
function(physika_checked_tests)
  if(NOT sanitizer)
    return()
  endif()
  set(dir "${PROJECT_SOURCE_DIR}/tests/sanitizers")
  get_property(tests DIRECTORY PROPERTY TESTS)
  foreach(test IN LISTS tests)
    get_test_property(${test} TIMEOUT timeout)
    if(timeout)
      math(EXPR timeout "${timeout} * 4")
      set_tests_properties(${test} PROPERTIES TIMEOUT ${timeout})
    endif()
    set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT "UBSAN_OPTIONS=print_stacktrace=1"
                 "LSAN_OPTIONS=suppressions=${dir}/lsan.supp" "TSAN_OPTIONS=suppressions=${dir}/tsan.supp")
  endforeach()
endfunction()

include(FetchContent)
include(cmake/Slang.cmake)
set(PROFILER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(USE_ASSERTS OFF CACHE BOOL "" FORCE)
# Match C++ exception type information with the host runtime. On Apple Clang,
# -fno-rtti can emit private copies of standard exception types.
set(CPP_RTTI_ENABLED ON CACHE BOOL "" FORCE)
# Checkpoint readers and writers may report an I/O error inside StateRecorder.
set(CPP_EXCEPTIONS_ENABLED ON CACHE BOOL "" FORCE)
set(ENABLE_OBJECT_STREAM OFF CACHE BOOL "" FORCE)
set(ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(JPH_USE_DX12 OFF CACHE BOOL "" FORCE)
set(JPH_USE_VK OFF CACHE BOOL "" FORCE)
set(JPH_USE_MTL OFF CACHE BOOL "" FORCE)
set(JPH_USE_CPU_COMPUTE OFF CACHE BOOL "" FORCE)
set(GENERATE_DEBUG_SYMBOLS OFF CACHE BOOL "" FORCE)
set(INTERPROCEDURAL_OPTIMIZATION ON CACHE BOOL "" FORCE)
# Portable builds: no AVX2/FMA assumptions on x64 (Jolt still uses SSE4.2).
set(USE_AVX OFF CACHE BOOL "" FORCE)
set(USE_AVX2 OFF CACHE BOOL "" FORCE)
set(USE_FMADD OFF CACHE BOOL "" FORCE)
set(USE_F16C OFF CACHE BOOL "" FORCE)
set(USE_LZCNT OFF CACHE BOOL "" FORCE)
set(USE_TZCNT OFF CACHE BOOL "" FORCE)
set(JoltPhysics_url "https://codeload.github.com/jrouwe/JoltPhysics/tar.gz/cf16769bb0ede9c45d57d06068ff0689e9702f5c")
if(DEFINED ENV{PHYSIKA_DEPS})
  set(JoltPhysics_url "$ENV{PHYSIKA_DEPS}/cf16769bb0ede9c45d57d06068ff0689e9702f5c.tar.gz")
endif()
FetchContent_Declare(JoltPhysics
  URL "${JoltPhysics_url}"
  URL_HASH SHA256=4a6b3fed152fd0fa3d9a855f0e8ed06e74ecd5fa1021ae2e1fc3249c30d769bd
  SOURCE_SUBDIR Build)
FetchContent_MakeAvailable(JoltPhysics)
# GCC can spill through MMX in Jolt's SSE2 contact jobs without issuing
# EMMS. Those registers alias the x87 stack used by subsequent remainders.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  target_compile_options(Jolt PRIVATE -mno-mmx)
endif()

# Generate an overlay from the pinned sources. Check the whole input on
# upgrades, including context outside the snippets we replace.
# Warm wheel builds reuse one binary tree across branches. A header from a
# different patch set must never shadow an upstream header. Changing the
# include path also invalidates objects when a patch is added or removed.
file(SHA256 "${CMAKE_CURRENT_LIST_FILE}" overlay_key)
string(SUBSTRING "${overlay_key}" 0 16 overlay_key)
set(jolt_overlay "${CMAKE_CURRENT_BINARY_DIR}/jolt-${overlay_key}")
target_include_directories(Jolt BEFORE PUBLIC "${jolt_overlay}")
function(patch_jolt path hash)
  set(source "${joltphysics_SOURCE_DIR}/${path}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
  file(READ "${source}" content)
  string(SHA256 actual "${content}")
  if(NOT actual STREQUAL hash)
    message(FATAL_ERROR "Review patches for changed ${path}")
  endif()
  # Index ARGV directly so C++ semicolons survive argument expansion.
  set(i 2)
  while(i LESS ARGC)
    set(before "${ARGV${i}}")
    math(EXPR i "${i}+1")
    set(after "${ARGV${i}}")
    math(EXPR i "${i}+1")
    string(FIND "${content}" "${before}" first)
    string(FIND "${content}" "${before}" last REVERSE)
    if(first LESS 0 OR NOT first EQUAL last)
      message(FATAL_ERROR "Expected one match in ${path} for ${before}")
    endif()
    string(REPLACE "${before}" "${after}" content "${content}")
  endwhile()
  set(output "${jolt_overlay}/${path}")
  file(CONFIGURE OUTPUT "${output}" CONTENT "${content}" @ONLY)
  if(path MATCHES "[.]cpp$")
    get_target_property(sources Jolt SOURCES)
    set(matches "${sources}")
    list(FILTER matches INCLUDE REGEX "/${path}$")
    list(FIND sources "${matches}" index)
    if(index LESS 0)
      message(FATAL_ERROR "Missing Jolt source ${path}")
    endif()
    list(REMOVE_AT sources ${index})
    set_property(TARGET Jolt PROPERTY SOURCES "${sources};${output}")
  endif()
endfunction()

# The default Jolt allocator returns null on failure. Report this while
# the solver is still being constructed, before Update locks the world.
patch_jolt(Jolt/Core/TempAllocator.h
  f9a63b3989093945c02b9fe65d00963a315efcd8b1801f8131ec1ead81509207
  "mBase = static_cast<uint8 *>(JPH::Allocate(inSize));"
  "mBase = static_cast<uint8 *>(JPH::Allocate(inSize));
        if (!mBase) throw std::bad_alloc();")

# Read the actual velocity-solve axes. A swing cone has one active normal,
# which cannot be recovered by rotating the three scalar lambdas as a vector.
patch_jolt(Jolt/Physics/Constraints/ConstraintPart/SwingTwistConstraintPart.h
  0a96a8cf3e7656b51849fb19e9f171fda6995df093b470e2e7176932ab5cf28a
  "/// Return lagrange multiplier for twist"
  [=[Vec3 GetWorldImpulse() const
  {
    Vec3 result = Vec3::sZero();
    if (float t = GetTotalTwistLambda()) result += t * mWorldSpaceTwistLimitRotationAxis;
    if (float y = GetTotalSwingYLambda()) result += y * mWorldSpaceSwingLimitYRotationAxis;
    if (float z = GetTotalSwingZLambda()) result += z * mWorldSpaceSwingLimitZRotationAxis;
    return result;
  }

  /// Return lagrange multiplier for twist]=])
patch_jolt(Jolt/Physics/Constraints/DistanceConstraint.h
  97bb0f2749b1714a91eda4fe016f4ec8c79c97850132dcd45bad1471c938970c
  "private:"
  [=[Vec3 GetWorldLinearImpulse() const { return mVelocityImpulse; }
private:
  Vec3 mVelocityImpulse = Vec3::sZero();]=])
# Position correction can rotate the line of action or deactivate a slack
# distance limit. Capture the reaction at the last velocity iteration.
patch_jolt(Jolt/Physics/Constraints/DistanceConstraint.cpp
  808e9ca1d485a0328ec4b19191f99c7531e47651d519e78e033bb718becd52ef
  # Refresh both attachments after integration, including slack-to-taut
  # transitions. Project the hard bound with the current Jacobian.
  "float distance = Vec3(mWorldSpacePosition2 - mWorldSpacePosition1).Dot(mWorldSpaceNormal);"
  "CalculateConstraintProperties(inDeltaTime);
        float distance = Vec3(mWorldSpacePosition2 - mWorldSpacePosition1).Length();"
  "// Update constraint properties (bodies may have moved)\n\t\t\tCalculateConstraintProperties(inDeltaTime);" ""
  "mWorldSpaceNormal, position_error, inBaumgarte);" "mWorldSpaceNormal, position_error, 1.0f);"
  "if (mAxisConstraint.IsActive())"
  [=[mVelocityImpulse = Vec3::sZero();
  if (mAxisConstraint.IsActive())]=]
  "return mAxisConstraint.SolveVelocityConstraint(*mBody1, *mBody2, mWorldSpaceNormal, mMinLambda, mMaxLambda);"
  [=[{
      bool changed = mAxisConstraint.SolveVelocityConstraint(*mBody1, *mBody2, mWorldSpaceNormal, mMinLambda, mMaxLambda);
      mVelocityImpulse = mWorldSpaceNormal * GetTotalLambdaPosition();
      return changed;
    }]=])
patch_jolt(Jolt/Physics/Constraints/SwingTwistConstraint.h
  7f60699f89b02b971613063680138b55189c6172cf224a819bdc117d824be1ce
  "private:"
  [=[Vec3 GetWorldAngularImpulse() const { return mSwingTwistConstraintPart.GetWorldImpulse(); }
private:]=])
patch_jolt(Jolt/Physics/Constraints/SixDOFConstraint.h
  bdcf74c3e220e955004accb18bcd5cd8c7c2a52a59dffb709dc7be473f53244d
  "private:"
  [=[Vec3 GetWorldAngularImpulse() const
  {
    Vec3 result = IsRotationFullyConstrained()? GetTotalLambdaRotation() : mSwingTwistConstraintPart.GetWorldImpulse();
    for (int i = 0; i < 3; ++i)
      if (float m = mMotorRotationConstraintPart[i].GetTotalLambda()) result += m * mRotationAxis[i];
    return result;
  }
  Vec3 GetWorldLinearImpulse() const
  {
    if (IsTranslationFullyConstrained()) return GetTotalLambdaPosition();
    Vec3 lambda = GetTotalLambdaPosition() + GetTotalLambdaMotorTranslation();
    Vec3 result = Vec3::sZero();
    for (int i = 0; i < 3; ++i)
      if (lambda[i]) result += lambda[i] * mTranslationAxis[i];
    return result;
  }
private:]=])

# The upstream recorder assumes infallible streams. Release the body locks
# on callback failure as well as on each normal or validation return.
set(manager Jolt/Physics/Body/BodyManager.cpp)
file(READ "${joltphysics_SOURCE_DIR}/${manager}" body_source)
string(FIND "${body_source}" "void BodyManager::SaveState(" start)
string(FIND "${body_source}" "void BodyManager::SaveBodyState(" end)
math(EXPR length "${end} - ${start}")
string(SUBSTRING "${body_source}" ${start} ${length} record)
string(REPLACE "UnlockAllBodies();" "" scoped "${record}")
string(REPLACE "LockAllBodies();" "LockAllBodies();
    JPH_SCOPE_EXIT([this]{ UnlockAllBodies(); });" scoped "${scoped}")
patch_jolt(${manager}
  b473bd0263ac6b6e0c43a2f029b9a2d91decbea9ea13ec6aeee5ba2ef32fe4e1
  "#include <Jolt/Physics/StateRecorder.h>" "#include <Jolt/Physics/StateRecorder.h>
#include <Jolt/Core/ScopeExit.h>"
  "${record}" "${scoped}")

# Jolt intersects the same three offset planes for every unscaled hull
# query. Build that immutable inset once. Keep the original scaled path,
# where the offset depends on the scale supplied by the caller.
set(hull Jolt/Physics/Collision/Shape/ConvexHullShape)
configure_file(solvers/rigid/hull_support.h "${jolt_overlay}/physika/hull_support.h" COPYONLY)
patch_jolt(${hull}.h
  62337d4420a0cfeb451777898bc7090f7d69d9c9deb7cabbfdb894ce27d66e9b
  "#include <Jolt/Physics/Collision/Shape/ConvexShape.h>" "#include <physika/hull_support.h>"
  "///< Points on the convex hull surface" "///< Points on the convex hull surface
    HullSupport mInset;
    void BuildInset();")
file(READ "${joltphysics_SOURCE_DIR}/${hull}.cpp" hull_source)
string(FIND "${hull_source}" "HullNoConvex *hull = new (&inBuffer) HullNoConvex(mConvexRadius);" start)
string(FIND "${hull_source}" "return hull;" end)

math(EXPR length "${end} - ${start}")
string(SUBSTRING "${hull_source}" ${start} ${length} inset)
string(FIND "${inset}" "for (const Point &point : mPoints)" loop)
string(SUBSTRING "${inset}" ${loop} -1 build_inset)
string(REPLACE "transformed_points.push_back(new_point);" "mInset.set(i++, new_point);" build_inset "${build_inset}")
patch_jolt(${hull}.cpp
  592c7a22821f5f9e8293b8b9834f2b65a22eb0f5b64ff63e4f7c44d3ea544100
  "outResult.Set(this);" "BuildInset();
    outResult.Set(this);"
  "inStream.Read(mInnerRadius);" "inStream.Read(mInnerRadius);
    if (!inStream.IsFailed() && !inStream.IsEOF()) BuildInset();"
  "class ConvexHullShape::HullNoConvex final" "void ConvexHullShape::BuildInset() {
    if (mConvexRadius == 0.0f) return;
    mInset.reset(uint(mPoints.size()), mConvexRadius);
    uint i = 0;
    ${build_inset}
}
class ConvexHullShape::HullNoConvex final"
  "${inset}return hull;" "return &mInset;"
  "const HullNoConvex *support = mConvexRadius > 0.0f?" "bool cached = mConvexRadius > 0 && ScaleHelpers::IsNotScaled(inScale);
    const HullNoConvex *support = mConvexRadius > 0 && !cached ?"
  "RVec3 shrunk_point = support" "RVec3 shrunk_point = cached ? transform * mInset.point(p) : support"
  "+ mPoints.size() * sizeof(Point)" "+ mPoints.size() * sizeof(Point) + mInset.bytes()")

# Bounded solver jitter may need the full authored-velocity dwell.
# Quiet probes qualify sooner. Both dwells require the same load balance.
patch_jolt(Jolt/Physics/Body/Body.cpp
  efc180941e7a7138f404faf29edcffce5d9dfd535e54a92781c36e577e8417ab
  "return mMotionProperties->AccumulateSleepTime(inDeltaTime, inTimeBeforeSleep);"
  # A large body's displacement probes can contain a slow glide or spin.
  # Require less than 1 mm of predicted travel at each probe in the short dwell.
  [=[const float rest_radius = Clamp(0.005f * GetShape()->GetInnerRadius(), 0.0005f, 0.005f);
    for (int i = 0; i < 3; ++i)
        if (mMotionProperties->mSleepTestSpheres[i].GetRadius() > rest_radius
            || GetPointVelocity(points[i]).LengthSq() >= Square(0.001f / inTimeBeforeSleep))
            return mMotionProperties->AccumulateSleepTime(inDeltaTime, 2.0f);
    return mMotionProperties->AccumulateSleepTime(inDeltaTime, inTimeBeforeSleep);]=])

# An identical pair of frames has an exact relative transform. Computing
# R^T R in float perturbs tied EPA faces for coincident symmetric shapes.
patch_jolt(Jolt/Physics/Collision/Shape/ConvexShape.cpp
  cbfd28354d1ebb7fa0d1300082ca108dbab760709869d44c806402f556b16283
  # A sphere supplies the whole Minkowski radius for a box cast. Use
  # the actual box support and converge to touch. A shell-distance
  # normal at a grazing corner spuriously opposes tangential motion.
  "ConvexShape::ESupportMode support_mode = inShapeCastSettings.mUseShrunkenShapeAndConvexRadius?"
  [=[const bool sphere_box = (cast_shape->GetSubType() == EShapeSubType::Sphere && shape->GetSubType() == EShapeSubType::Box)
        || (shape->GetSubType() == EShapeSubType::Sphere && cast_shape->GetSubType() == EShapeSubType::Box);
    ConvexShape::ESupportMode support_mode = !sphere_box && inShapeCastSettings.mUseShrunkenShapeAndConvexRadius?]=]
  "inShapeCast.mDirection, inShapeCastSettings.mCollisionTolerance,"
  "inShapeCast.mDirection, sphere_box ? 0.0f : inShapeCastSettings.mCollisionTolerance,"
  "Mat44 transform_2_to_1 = inverse_transform1 * inCenterOfMassTransform2;"
  [=[Mat44 transform_2_to_1 = inCenterOfMassTransform1 == inCenterOfMassTransform2
        ? Mat44::sIdentity() : inverse_transform1 * inCenterOfMassTransform2;]=])

# Stop EPA before roundoff can make a vertex appear above its own face.
patch_jolt(Jolt/Geometry/EPAPenetrationDepth.h
  a2e8dff0b05cc083b047f6797f9421b6c643e12724499992a15e28044c60c80e
  [=[			// If the triangle thinks this point is not front facing, we've reached numerical precision and we're done
			if (!t->IsFacing(w))]=] [=[			// At grazing contact the terms of this dot product can almost cancel.
			// Even an existing vertex can appear to be in front of its own triangle.
			// Stop if the advance is within roundoff at the scale of the dot product.
			Vec3 delta = w - t->mCentroid;
			float advance = t->mNormal.Dot(delta);
			float error = 3.0f * FLT_EPSILON * t->mNormal.Abs().Dot(w.Abs() + t->mCentroid.Abs());
			if (advance <= error)]=])

# Preserve the sphere's closest feature through edge removal. Recomputing
# it from the rounded world contact can pick the other edge of a skinny
# triangle. Order by unrounded distance even when float depths tie.
patch_jolt(Jolt/Physics/Collision/CollideShape.h
  7fe92fcbbe248512aba2556e2dd09d282b53505a577395f1d2ed40083421098d
  "using Face = StaticArray<Vec3, 32>;"
  [=[using Face = StaticArray<Vec3, 32>;
    uint32 mSphereFeature = 0;
    double mSphereDistanceSq = 0;]=])

# The GJK simplex routine treats a face below an absolute area as a
# segment. Sphere contacts need no simplex. Test the projected centre
# against oriented edge planes before finding the nearest boundary.
patch_jolt(Jolt/Physics/Collision/CollideSphereVsTriangles.cpp
  9eda40a17d440635f7461e0701c662b4010f080b7133b769a5a92c3f9170f3b3
  "Vec3 point2 = ClosestPoint::GetClosestPointOnTriangle(v0, v1, v2, closest_feature);"
  [=[Vec3 point2;
    double distance_sq = 0;
    DVec3 a(v0), b(v1), c(v2);
    DVec3 n = (b - a).Cross(c - a);
    if (n.LengthSq() > 0 && a.Cross(b).Dot(n) >= 0 && b.Cross(c).Dot(n) >= 0 && c.Cross(a).Dot(n) >= 0)
    {
        closest_feature = 0b111;
        point2 = Vec3(n * (a.Dot(n) / n.LengthSq()));
    }
    else
    {
        DVec3 best = a;
        closest_feature = 1;
        auto edge = [&](DVec3 p, DVec3 q, uint32 i, uint32 j) {
            DVec3 d = q - p;
            double t = d.LengthSq() > 0 ? Clamp(-p.Dot(d) / d.LengthSq(), 0.0, 1.0) : 0;
            DVec3 point = p + t * d;
            if (point.LengthSq() < best.LengthSq())
            {
                best = point;
                closest_feature = t == 0 ? i : t == 1 ? j : i | j;
            }
        };
        edge(a, b, 1, 2);
        edge(b, c, 2, 4);
        edge(c, a, 4, 1);
        point2 = Vec3(best);
        distance_sq = best.LengthSq();
    }]=]
  "result.mShape2Face.resize(3);"
  [=[result.mSphereFeature = closest_feature;
        result.mSphereDistanceSq = distance_sq;
        if (mScaleSign2 < 0.0f)
            result.mSphereFeature = (closest_feature & 1) | ((closest_feature & 2) << 1) | ((closest_feature & 4) >> 1);
        result.mShape2Face.resize(3);]=])

patch_jolt(Jolt/Physics/Collision/InternalEdgeRemovingCollector.h
  dfd1e625b621945291cf4deadd29a489da63260d2e1d41033a4ffd6eedb290d7
  "if (triangle_normal_len < 1e-6f)"
  "if (!inResult.mSphereFeature && triangle_normal_len < 1e-6f)"
  "if (triangle_normal.Dot(contact_normal) > 0.999848f * contact_normal_len * triangle_normal_len)"
  [=[if (inResult.mSphereFeature ? inResult.mSphereFeature == 7 :
            triangle_normal.Dot(contact_normal) > 0.999848f * contact_normal_len * triangle_normal_len)]=]
  "return mDelayedResults[inLHS].mPenetrationDepth > mDelayedResults[inRHS].mPenetrationDepth;"
  [=[const auto &a = mDelayedResults[inLHS], &b = mDelayedResults[inRHS];
            if (a.mPenetrationDepth != b.mPenetrationDepth)
                return a.mPenetrationDepth > b.mPenetrationDepth;
            return a.mSphereDistanceSq < b.mSphereDistanceSq;]=]
  "// Determine which vertex or which edge is the closest to the contact point"
  [=[if (r.mSphereFeature)
            {
                bool hidden = true;
                for (uint j = 0; j < 3; ++j)
                    if ((r.mSphereFeature & (1u << j)) && !IsVoided(r.mSubShapeID1, r.mShape2Face[j]))
                        hidden = false;
                if (!hidden)
                    Chain(r);
                VoidFeatures(r);
                continue;
            }
            // Determine which vertex or which edge is the closest to the contact point]=])

# MeshShape builds its BVH before compressing the vertices. Include the
# decoded extrema in each node or a crossing near a seam can be culled.
# Match TriangleCodec::EncodingContext::Finalize and Unpack exactly.
# The collector also needs enough precision to distinguish a grazing
# crossing from a miss at the joint between consecutive ray segments.
configure_file(solvers/rigid/mesh_ray.h "${jolt_overlay}/physika/mesh_ray.h" COPYONLY)
patch_jolt(Jolt/Physics/Collision/Shape/MeshShape.cpp
  6f2ac4774d069e436b05ac2fbf8362b4d99421bd070e33abd64c4df1b550c10b
  "#include <Jolt/Physics/Collision/Shape/MeshShape.h>"
  [=[#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <physika/mesh_ray.h>]=]
  "splitter->~TriangleSplitter();"
  [=[splitter->~TriangleSplitter();

	// Compression is monotone on each axis. Use the original root for
	// every node, including the root itself.
	const AABox bounds = root->mBounds;
	const Vec3 mask = Vec3::sReplicate(TriangleCodec::COMPONENT_MASK);
	const Vec3 scale = mask / Vec3::sMax(bounds.GetSize(), Vec3::sReplicate(1.0e-20f));
	auto decoded = [&](Vec3 v) {
		UVec4 code = ((v - bounds.mMin) * scale + Vec3::sReplicate(0.5f)).ToInt();
		return Vec3::sFusedMultiplyAdd(Vec3(code.ToFloat()), bounds.GetSize() / mask, bounds.mMin);
	};
	// The builder is mutable but exposes only a const view of its nodes.
	for (auto &node : const_cast<Array<AABBTreeBuilder::Node> &>(builder.GetNodes()))
	{
		node.mBounds.Encapsulate(decoded(node.mBounds.mMin));
		node.mBounds.Encapsulate(decoded(node.mBounds.mMax));
	}]=]
  "float fraction = RayTriangle(mRayOrigin, mRayDirection, inV0, inV1, inV2);"
  "float fraction = physika::rigid::mesh_ray(mRayOrigin, mRayDirection, inV0, inV1, inV2);")

# Jolt reports candidate CCD manifolds before resolving earlier interceptions.
# Expose the cast body during that callback and confirm it at the actual solve.
# Build a derived translation unit, leaving the pinned dependency untouched.
set(candidate "mContactManager.OnCCDContactAdded(contact_allocator, body, body2, manifold, ccd_body.mContactSettings);")
# Retain both moment arms at time of impact. Final COM positions include
# slop and position correction and can give an oblique hit false torque.
# Casts are sorted by fraction plus slop, but accepted by raw fraction.
# A second cast can already have advanced. Record the fraction actually
# applied, so its centre at impact is independent of resolution order.
set(sorted "CCDBody **sorted_ccd_bodies = (CCDBody **)temp_allocator->Allocate(num_ccd_bodies * sizeof(CCDBody *));")
set(move "body1.AddPositionStep(ccd_body->mDeltaPosition * ccd_body->mFractionPlusSlop);")
set(arm "Vec3 r2 = Vec3(ccd_body->mContactPointOn2 - body2.GetCenterOfMassPosition());")
# Recover the constraint impulse directly. Delta velocity can round to
# zero for a heavy driver even while a light target takes a large impulse.
set(normal_solve "contact_constraint.SolveVelocityConstraint(linear_velocity1, angular_velocity1, linear_velocity2, angular_velocity2, inInvM1, inv_m2, inContactNormal, -FLT_MAX, FLT_MAX);")
set(slide_solve "friction.SolveVelocityConstraint(linear_velocity1, angular_velocity1, linear_velocity2, angular_velocity2, inInvM1, inv_m2, friction_direction, -max_lambda_f, max_lambda_f);")
set(resolve "table[(int)body2.GetMotionType()](body1, inv_m1, inv_i1, r1_plus_u, body2, r2, ccd_body->mContactNormal, normal_velocity_bias, friction_direction, contact_settings);")
patch_jolt(Jolt/Physics/Constraints/CalculateSolverSteps.h
  c0326bd57c2a8ba64dd2ecd4203cb011c772201618b1b4b492d6f4c411ad0130
  "/// Get the results of the calculation"
  "float quiet_sq = 0;
    uint stack_budget = 0, stack_minimum = 0, split_index = 0;
    /// Get the results of the calculation")
# Evaluate the very same normal row as the impulse solve, before adding
# the accumulated impulse (which can round away a small correction).
patch_jolt(Jolt/Physics/Constraints/ConstraintPart/ContactConstraintPart.h
  06969841c71d5c8e0f07304b63796717bf9e84b951520a7ae9e9ca68f960ac3d
  "private:\n\t/// See AxisConstraintPart::ApplyVelocityStep"
  [=[public:
    void AngularRow(bool first, Vec3 &arm, Vec3 &response) const {
        if constexpr (Type1 == EMotionType::Dynamic) if (first) {
            arm = Vec3::sLoadFloat3Unsafe(this->mR1PlusUxAxis);
            response = Vec3::sLoadFloat3Unsafe(this->mInvI1_R1PlusUxAxis);
        }
        if constexpr (Type2 == EMotionType::Dynamic) if (!first) {
            arm = -Vec3::sLoadFloat3Unsafe(this->mR2xAxis);
            response = -Vec3::sLoadFloat3Unsafe(this->mInvI2_R2xAxis);
        }
    }
private:
    /// See AxisConstraintPart::ApplyVelocityStep]=]
  "Vec3Arg inAngularVelocity2, Vec3Arg inWorldSpaceAxis) const"
  "Vec3Arg inAngularVelocity2, Vec3Arg inWorldSpaceAxis, float *outError = nullptr, float *velocity = nullptr) const"
  "float lambda = this->mEffectiveMass * (jv - mBias);"
  [=[float lambda = this->mEffectiveMass * (jv - mBias);
        if (velocity) *velocity = jv - mBias;
        if (outError)
            *outError = this->IsActive() ? std::abs(max(-this->mTotalLambda, lambda)) / this->mEffectiveMass : 0;]=])
patch_jolt(Jolt/Physics/Constraints/ContactConstraintManager.h
  890cfc17f1d477f4718bb98882274be0c26a7478cdce2d670b5a6cd2b7cf1591
  "#pragma once" "#pragma once\n#include <Jolt/Core/Prefetch.h>"
  "/// Get the affected bodies for a given constraint"
  "static void InvalidatePairPose(BodyPairHandle pair) {
        static_cast<CachedBodyPair *>(pair)->mDeltaPosition.x = FLT_MAX;
    }
    template<EMotionType A, EMotionType B, class Base>
    static float NormalError(const Base &base, float *points) {
        const auto &c = static_cast<const ContactConstraint<A, B> &>(base);
        float worst = 0;
        for (uint i = 0; i < c.mNumContactPoints; ++i) {
            float error;
            c.mContactPoints[i].mNonPenetrationConstraint.SolveVelocityConstraintGetTotalLambda(
                c.mBody1->GetLinearVelocity(), c.mBody1->GetAngularVelocity(),
                c.mBody2->GetLinearVelocity(), c.mBody2->GetAngularVelocity(), c.GetWorldSpaceNormal(), &error);
            if (points) points[i] = error;
            worst = max(worst, error);
        }
        return worst;
    }
    float NormalError(uint32 offset, float *points = nullptr) const {
        const auto &c = *reinterpret_cast<const ContactConstraintBase *>(mConstraints + offset);
        using M = EMotionType;
        if (c.mBody1->IsStatic()) return NormalError<M::Static, M::Dynamic>(c, points);
        if (c.mBody1->IsKinematic()) return NormalError<M::Kinematic, M::Dynamic>(c, points);
        if (c.mBody2->IsStatic()) return NormalError<M::Dynamic, M::Static>(c, points);
        if (c.mBody2->IsKinematic()) return NormalError<M::Dynamic, M::Kinematic>(c, points);
        return NormalError<M::Dynamic, M::Dynamic>(c, points);
    }
    template<EMotionType A, EMotionType B, class Base>
    static float BearingRow(const Base &base, const Body *body, Vec3 &arm, Vec3 &response, Vec3 &slip) {
        const auto &c = static_cast<const ContactConstraint<A, B> &>(base);
        // Relative tangential velocity at the friction centroid,
        // including angular motion and any prescribed surface speed.
        auto tangent = [&](const auto &row, Vec3 axis) {
            float speed = 0;
            if (row.IsActive())
                row.SolveVelocityConstraintGetTotalLambda(
                    c.mBody1->GetLinearVelocity(), c.mBody1->GetAngularVelocity(),
                    c.mBody2->GetLinearVelocity(), c.mBody2->GetAngularVelocity(), axis, nullptr, &speed);
            return speed;
        };
        Vec3 t1, t2;
        c.GetTangents(t1, t2);
        slip = tangent(c.mFrictionConstraint1, t1) * t1 + tangent(c.mFrictionConstraint2, t2) * t2;
        arm = response = Vec3::sZero();
        uint sum = 0;
        float reach = 0;
        Vec3 arms[MaxContactPoints], responses[MaxContactPoints];
        for (uint i = 0; i < c.mNumContactPoints; ++i) {
            const auto &row = c.mContactPoints[i].mNonPenetrationConstraint;
            if (!row.IsActive() || row.GetTotalLambda() <= 0) continue;
            Vec3 r = Vec3::sZero(), w = Vec3::sZero();
            row.AngularRow(c.mBody1 == body, r, w);
            arms[sum] = r;
            responses[sum] = w;
            sum += 1;
            arm += r;
            response += w;
        }
        if (sum > 0) {
            arm /= float(sum);
            response /= float(sum);
            // Pressure can move within the patch as the other bearing
            // loads it. Discount the spread in angular mobility space.
            for (uint i = 0; i < sum; ++i)
                reach = max(reach, (arms[i] - arm).Dot(responses[i] - response));
        }
        return sqrtf(reach);
    }
    float BearingRow(uint32 offset, const Body *body, Vec3 &arm, Vec3 &response, Vec3 &slip) const {
        const auto &c = *reinterpret_cast<const ContactConstraintBase *>(mConstraints + offset);
        using M = EMotionType;
        if (c.mBody1->IsStatic()) return BearingRow<M::Static, M::Dynamic>(c, body, arm, response, slip);
        if (c.mBody1->IsKinematic()) return BearingRow<M::Kinematic, M::Dynamic>(c, body, arm, response, slip);
        if (c.mBody2->IsStatic()) return BearingRow<M::Dynamic, M::Static>(c, body, arm, response, slip);
        if (c.mBody2->IsKinematic()) return BearingRow<M::Dynamic, M::Kinematic>(c, body, arm, response, slip);
        return BearingRow<M::Dynamic, M::Dynamic>(c, body, arm, response, slip);
    }
    template<class Visitor>
    void VisitBearing(uint32 offset, Visitor visit) {
        auto &c = *reinterpret_cast<ContactConstraintBase *>(mConstraints + offset);
        using M = EMotionType;
        if (c.mBody1->IsStatic()) visit(static_cast<ContactConstraint<M::Static, M::Dynamic> &>(c));
        else if (c.mBody1->IsKinematic()) visit(static_cast<ContactConstraint<M::Kinematic, M::Dynamic> &>(c));
        else if (c.mBody2->IsStatic()) visit(static_cast<ContactConstraint<M::Dynamic, M::Static> &>(c));
        else if (c.mBody2->IsKinematic()) visit(static_cast<ContactConstraint<M::Dynamic, M::Kinematic> &>(c));
        else visit(static_cast<ContactConstraint<M::Dynamic, M::Dynamic> &>(c));
    }
    void BearingMasses(uint32 offset, float &x, float &y) const {
        const auto &c = *reinterpret_cast<const ContactConstraintBase *>(mConstraints + offset);
        x = c.mInvMass1;
        y = c.mInvMass2;
    }
    const uint32 *ContactOffsets() const { return mConstraintIdxToOffset; }
    void PrefetchBearing(uint32 offset) const {
        PrefetchL1(mConstraints + offset);
    }
    Vec3 SupportNormal(uint32 offset) const {
        return reinterpret_cast<const ContactConstraintBase *>(mConstraints + offset)->GetWorldSpaceNormal();
    }
    /// Get the affected bodies for a given constraint")
configure_file(solvers/rigid/stack.h "${jolt_overlay}/physika/stack.h" COPYONLY)
# Jolt colors large islands, then folds undersized batches back into
# one serial tail. Only a single batch owns a whole island's velocities.
# Keep the original ordering and synchronization of genuinely parallel work.
patch_jolt(Jolt/Physics/LargeIslandSplitter.h
  ab061e2a29182f1688da873c562ecba8e5f52466249882c75f368beb09782927
  "Split\t\t\t\tmSplits[cNumSplits];"
  "atomic<bool> arrived;
        struct SqueezeGraph *graph;
        const Body *const *bodies;
        BodyID *first, *last;
        float quiet_sq;
        uint stack_budget, stack_minimum;
        Split mSplits[cNumSplits];"
  "/// Get the island index of the island that was split for a particular split island index"
  "Splits &GetBatchInfo(uint index) { return mSplitIslands[index]; }
    /// Get the island index of the island that was split for a particular split island index")
patch_jolt(Jolt/Physics/LargeIslandSplitter.cpp
  609e25dbb1453cc34f8e2fc89d00622185ff87db04811de1c8be1f391a57b2b3
  "++iteration;"
  [=[++iteration;
                // At a sweep boundary only the final batch
                // owns the island. If the warm start and a
                // sweep balanced every body, go to the final sweep
                // so every batch still writes back its impulses.
                if (iteration == 2 && iteration < mNumIterations - 1 && quiet_sq > 0) {
                    BodyID *id = first;
                    for (; id != last; ++id) {
                        const Body &body = *bodies[id->GetIndex()];
                        if (body.GetLinearVelocity().LengthSq() +
                            body.GetAngularVelocity().LengthSq() * body.GetShape()->GetLocalBounds().GetExtent().LengthSq() > quiet_sq)
                            break;
                    }
                    if (id == last) iteration = mNumIterations - 1;
                }]=]
  "s->mNumIterations = s->mNumPositionSteps;"
  "s->quiet_sq = 0;
        s->mNumIterations = s->mNumPositionSteps;"
  "splits.StartFirstBatch();"
  [=[ioStepsCalculator.split_index = new_split_idx;
    splits.arrived.store(false, memory_order_relaxed);
    splits.stack_budget = splits.mNumSplits ? 0 : ioStepsCalculator.stack_budget;
    splits.bodies = bodies;
    splits.first = bodies_start;
    splits.last = bodies_end;
    splits.quiet_sq = ioStepsCalculator.quiet_sq;
    splits.stack_minimum = ioStepsCalculator.stack_minimum;
    if (splits.mNumSplits)
        splits.mNumIterations = max(splits.mNumIterations, int(ioStepsCalculator.stack_budget) + 1);
    splits.StartFirstBatch();]=])
# Several collision workers can defer contacts for the same sphere.
# Consume that request once when integrating the solved velocity.
patch_jolt(Jolt/Physics/Body/Body.h
  7b3d06efd50f0ea9845e0ce0a882bc239d0dbe245ce43dc6c6d0ceb2eebe38ee
  [=[#include "Body.inl"]=] "#include <Jolt/Physics/Body/Body.inl>"
  "enum class EFlags : uint8\n\t{"
  [=[enum class EFlags : uint8
    {
        DeferredSweep = 1 << 7,]=]
  "atomic<uint8>\t\t\tmFlags = 0;"
  "mutable atomic<uint8> mFlags = 0;"
  "inline bool\t\t\t\tIsCollisionCacheInvalid() const"
  [=[void RequestSweep() const { mFlags.fetch_or(uint8(EFlags::DeferredSweep), memory_order_relaxed); }
    bool ConsumeSweep() {
        return (mFlags.fetch_and(uint8(~uint8(EFlags::DeferredSweep)), memory_order_relaxed)
                & uint8(EFlags::DeferredSweep)) != 0;
    }
    inline bool IsCollisionCacheInvalid() const]=])
configure_file(solvers/rigid/sweep.h "${jolt_overlay}/physika/sweep.h" COPYONLY)
set(sweep_filter [=[if (defer_to_sweep(*mBody1, *mBody2, inResult, mSystem->mPhysicsSettings, mSystem->mPreviousStepDeltaTime)) {
                        mBody1->RequestSweep();
                        return;
                    }]=])
patch_jolt(Jolt/Physics/PhysicsSystem.cpp
  e3373f560e60cdd60ac0f237a4508cc78bf226789b07f0e8a7df11626cbece3d
  "#include <Jolt/Physics/PhysicsSystem.h>" "#include <Jolt/Physics/PhysicsSystem.h>
#include <physika/stack.h>
#include <physika/sweep.h>"
  # The manifold collector needs about 68 KiB of stack. Keep it in the
  # narrow phase so cached pairs don't probe every page of that frame.
  "if (!pair_handled)"
  "if (pair_handled) return;
    auto collide = [&]()"
  "\n\t}\n}\n\nvoid PhysicsSystem::JobFinalizeIslands"
  "\n    };
    collide();
}

void PhysicsSystem::JobFinalizeIslands"
  "if (mPhysicsSettings.mUseBodyPairContactCache &&"
  [=[bool sweeping = sphere_sweep_pair(*body1, *body2, mPhysicsSettings, mPreviousStepDeltaTime);
    if (!sweeping && mPhysicsSettings.mUseBodyPairContactCache &&]=]
  # A velocity-dependent manifold must not become a pose-only cache
  # entry if constraints slow the sphere without moving it.
  "// Create the query settings"
  "if (sweeping) mContactManager.InvalidatePairPose(body_pair_handle);
        // Create the query settings"
  "// Check if we can add it to an existing manifold"
  "${sweep_filter}
                    // Check if we can add it to an existing manifold"
  "// Determine contact points\n\t\t\t\t\tContactManifold manifold;"
  "${sweep_filter}
                    ContactManifold manifold;"
  # For a planar body permit zero travel past impact. Its completed-step
  # sweep also checks for crossings due to rotation or position correction.
  [=[JPH_ASSERT(inner_radius > 0.0f, "The shape has no inner radius, this makes the shape unsuitable for the linear cast motion quality as we cannot move it without risking tunneling.");]=]
  [=[JPH_ASSERT(inner_radius >= 0.0f);]=]
  # Even tangential drift qualifies a sheet for CCD. For a pair
  # involving a sheet, cast from the body contributing more travel
  # along the relative displacement. Its broad phase can reach the
  # other body even if the sheet never sweeps towards the projectile.
  "if (ccd_body2 != nullptr && mCCDBody.mBodyID1 > ccd_body2->mBodyID1)"
  [=[if (ccd_body2 != nullptr && skip_duplicate_cast(mBody1, body2, mCCDBody.mDeltaPosition, ccd_body2->mDeltaPosition))]=]
  # A pair of open surfaces has no interior for a volume cast. Preserve
  # the completed-step face crossing and slide along the static surface.
  "// Get relative movement of these two bodies"
  [=[if (body2.IsStatic() && body2.GetShape()->GetInnerRadius() == 0
                    && mBody1.GetShape()->GetInnerRadius() <= cDefaultCollisionTolerance
                    && mBody1.GetShape()->GetVolume() == 0)
                    return;
                // Get relative movement of these two bodies]=]
  # Constraints can slow a sphere after the speculative pass. Still
  # sweep any remaining displacement large enough to cross a deferred gap.
  "float linear_cast_threshold_sq = Square(mPhysicsSettings.mLinearCastThreshold * inner_radius);"
  [=[float linear_cast_threshold_sq = Square(mPhysicsSettings.mLinearCastThreshold * inner_radius);
                    if (body.ConsumeSweep())
                        linear_cast_threshold_sq = min(linear_cast_threshold_sq, Square(mPhysicsSettings.mPenetrationSlop));]=]
  "if (direction.LengthSq() < mCCDBody.mLinearCastThresholdSq)"
  "if (direction.IsNearZero(0) || direction.LengthSq() < mCCDBody.mLinearCastThresholdSq)"
  "CalculateSolverSteps steps_calculator(mPhysicsSettings);"
  [=[CalculateSolverSteps steps_calculator(mPhysicsSettings);
            BodyID *first, *last;
            mIslandBuilder.GetBodiesInIsland(island_idx, first, last);
            if (has_contacts && !has_constraints)
                steps_calculator.stack_budget = stack_steps(mBodyManager, first, last, mContactManager,
                    contacts_begin, contacts_end, mGravity, delta_time, mPhysicsSettings.mNumVelocitySteps,
                    steps_calculator.stack_minimum);
            if (has_contacts && !has_constraints && !steps_calculator.stack_budget)
                steps_calculator.quiet_sq = mGravity.LengthSq() * Square(0.001f * delta_time);]=]
  "steps_calculator.Finalize();"
  [=[steps_calculator.Finalize();
                if (has_contacts && has_constraints && !mGravity.IsNearZero())
                    settle_support(mBodyManager, first, last, mContactManager, contacts_begin, contacts_end,
                                   active_constraints, constraints_begin, constraints_end, mGravity, delta_time);]=]
  "if (last_iteration)\n\t\t\t\t\t\tmContactManager.StoreAppliedImpulses(contacts_begin, contacts_end);"
  [=[if (final_batch) join_split(split_island_index, false);]=]
  # The splitter worker can build the incidence graph as soon as
  # the velocity batches are published. Whichever finishes second
  # owns the graph and the island. Neither worker blocks the pool.
  "float warm_start_impulse_ratio = mPhysicsSettings.mConstraintWarmStart?"
  [=[auto join_split = [&](uint index, bool prepare) {
        auto &batch = mLargeIslandSplitter.GetBatchInfo(index);
        uint32 *cb, *ce, *jb, *je;
        mIslandBuilder.GetContactsInIsland(batch.mIslandIndex, cb, ce);
        mIslandBuilder.GetConstraintsInIsland(batch.mIslandIndex, jb, je);
        if (prepare) {
            batch.graph = new SqueezeGraph;
            batch.graph->prepare(active_constraints, jb, je, mContactManager, cb, ce);
        }
        if (!batch.arrived.exchange(true, memory_order_acq_rel)) return;
        if (batch.stack_budget)
            finish_stack(mBodyManager, mIslandBuilder, batch.mIslandIndex, mContactManager,
                         cb, ce, mGravity, delta_time, batch.mNumVelocitySteps,
                         batch.stack_minimum, batch.stack_budget);
        batch.graph->finish(active_constraints, jb, je, mContactManager, cb, ce, delta_time,
                            mPhysicsSettings, batch.mNumVelocitySteps);
        delete batch.graph;
    };
    float warm_start_impulse_ratio = mPhysicsSettings.mConstraintWarmStart?]=]
  "// Save back the lambdas in the contact cache for the warm start of the next physics update\n\t\t\t\tmContactManager.StoreAppliedImpulses(contacts_begin, contacts_end);\n\t\t\t}"
  [=[finish_stack(mBodyManager, mIslandBuilder, island_idx, mContactManager, contacts_begin, contacts_end,
                    mGravity, delta_time, steps_calculator.GetNumVelocitySteps(),
                    steps_calculator.stack_minimum, steps_calculator.stack_budget);
                SqueezeGraph graph;
                graph.prepare(active_constraints, constraints_begin, constraints_end, mContactManager, contacts_begin, contacts_end);
                graph.finish(active_constraints, constraints_begin, constraints_end, mContactManager, contacts_begin, contacts_end,
                             delta_time, mPhysicsSettings, steps_calculator.GetNumVelocitySteps());
            } else join_split(steps_calculator.split_index, true);]=]
  # Refinement needs exclusive island velocities, but cache writes are
  # independent. Stream the allocation-order offsets after all solves.
  # The existing pre-integrate dependency holds integration until every
  # writer has registered its own dependency.
  "mLargeIslandSplitter.PrepareForSolvePositions();"
  [=[mLargeIslandSplitter.PrepareForSolvePositions();
    uint count = mContactManager.GetNumConstraints();
    if (!count) return;
    const uint32 *offsets = mContactManager.ContactOffsets();
    uint jobs = min(uint(ioStep->mIntegrateVelocity.size()), 1 + (count - 1) / cIntegrateVelocityBatchSize);
    uint stride = (count + jobs - 1) / jobs;
    for (uint i = stride; i < count; i += stride) {
        for (const auto &job : ioStep->mIntegrateVelocity) job.AddDependency();
        auto writer = ioContext->mJobSystem->CreateJob("StoreImpulses", cColorSolveVelocityConstraints,
            [this, ioStep, first = offsets + i, last = offsets + min(count, i + stride)] {
                mContactManager.StoreAppliedImpulses(first, last);
                JobHandle::sRemoveDependencies(ioStep->mIntegrateVelocity);
            });
        ioContext->mBarrier->AddJob(writer);
    }
    mContactManager.StoreAppliedImpulses(offsets, offsets + stride);]=]
  "BodyAccess::Grant grant(BodyAccess::EAccess::None, BodyAccess::EAccess::ReadWrite);"
  "BodyAccess::Grant grant(BodyAccess::EAccess::Read, BodyAccess::EAccess::ReadWrite);"
  "all_can_sleep &= int(body.UpdateSleepStateInternal(ioContext->mStepDeltaTime, max_movement, time_before_sleep));"
  [=[if (body.UpdateSleepStateInternal(ioContext->mStepDeltaTime, max_movement, time_before_sleep) == ECanSleep::CannotSleep
            || !physika_balanced(GetContactListener(), body, mGravity, ioContext->mStepDeltaTime, mPhysicsSettings))
            all_can_sleep = 0;]=]
  # Structural edits made while rebuilding can invalidate contacts. Reset
  # before applying the saved invalidations at the checkpoint boundary.
  "if (!mBodyManager.RestoreState(inStream))" "mBodyManager.ValidateContactCacheForAllBodies();
    if (!mBodyManager.RestoreState(inStream))"
  "JPH_NAMESPACE_BEGIN" "JPH_NAMESPACE_BEGIN
extern thread_local const Body *physika_cast;
static thread_local Vec3 physika_ccd_impulse;
bool physika_balanced(ContactListener *, const Body &, Vec3, float, const PhysicsSettings &);
void physika_candidate(ContactListener *, const Body &, SubShapeID);
void physika_resolved(ContactListener *, const Body &, const Body &, SubShapeID, Vec3, Vec3, Vec3, Vec3, float, Vec3, Vec3, float);"
  "${candidate}" "{ physika_cast = &body;
    physika_candidate(GetContactListener(), body, manifold.mSubShapeID1);
    ${candidate} physika_cast = nullptr; }"
  "${sorted}" "float *advanced = static_cast<float *>(temp_allocator->Allocate(num_ccd_bodies * sizeof(float)));
    JPH_SCOPE_EXIT([temp_allocator, advanced, num_ccd_bodies]{ temp_allocator->Free(advanced, num_ccd_bodies * sizeof(float)); });
    for (uint k = 0; k < num_ccd_bodies; ++k) advanced[k] = 0;
    ${sorted}"
  "${move}" "${move}
    advanced[ccd_body - ioStep->mCCDBodies] = ccd_body->mFractionPlusSlop;"
  "${arm}" "${arm}
    if (ccd_body2 != nullptr)
      r2 -= (ccd_body->mFraction - advanced[ccd_body2 - ioStep->mCCDBodies]) * ccd_body2->mDeltaPosition;"
  "${normal_solve}" "${normal_solve}
    physika_ccd_impulse = -contact_constraint.GetTotalLambda() * inContactNormal;"
  "${slide_solve}" "${slide_solve}
    physika_ccd_impulse -= friction.GetTotalLambda() * friction_direction;"
  "${resolve}" "float approach = GetContactListener() ?
      (body1.GetPointVelocityCOM(r1_plus_u) - body2.GetPointVelocityCOM(r2)).Dot(ccd_body->mContactNormal) : 0;
    ${resolve}
    if (GetContactListener())
      physika_resolved(GetContactListener(), body1, body2, ccd_body->mSubShapeID2,
                       r1_plus_u, r2, physika_ccd_impulse, ccd_body->mContactNormal, approach,
                       ccd_body->mContactPointOn2, -relative_velocity, ccd_body->mFraction);")

# Read converged reactions (including resting contacts and friction) before
# the contact cache is recycled. The pre-solve callback only knows speeds.
set(store "table[(int)constraint.mBody1->GetMotionType()][(int)constraint.mBody2->GetMotionType()](constraint, *mWriteCache);")
patch_jolt(Jolt/Physics/Constraints/ContactConstraintManager.cpp
  a8f58e2e600781dbe63a97ddc2fdc0898d22b421230c19b6b9c137b10ad3220a
  "JPH_NAMESPACE_BEGIN" "JPH_NAMESPACE_BEGIN
bool physika_needs_manifold(ContactListener *);
bool physika_touch(ContactListener *, const Body &, SubShapeID, const Body &, SubShapeID, float, uint32 &, uint32 &, bool &);
bool physika_initial(ContactListener *, const Body &, const Body &);
void physika_onset(ContactListener *, const Body &, uint32, const Body &, uint32, Vec3, Vec3, Vec3, Vec3, bool, SubShapeID, SubShapeID, const Vec3 *, uint32);
void physika_reaction(ContactListener *, const Body &, SubShapeID, SubShapeID, Vec3, Vec3, Vec3, const Body &, Vec3, Vec3, float, Vec3, float, Vec3);"
  "const CachedBodyPair &input_cbp = kv->GetValue();"
  "const CachedBodyPair &input_cbp = kv->GetValue();
    if (input_cbp.mDeltaPosition.x == FLT_MAX) return;"
  # In body 1's frame a rotating offset support on body 2 can cross
  # the contact shell even in a cached miss without any manifold IDs.
  "// The cache is valid, return that we've handled this body pair"
  [=[Vec3 translation = delta_position - old_delta_position;
    bool rotated = delta_rotation.EnsureWPositive().GetXYZ() != old_delta_rotation.GetXYZ();
    if (rotated || translation != Vec3::sZero()) {
        float radius = FLT_MAX;
        for (auto *body : {body1, body2}) if (body->IsDynamic()) {
            float inner = body->GetShape()->GetInnerRadius();
            if (inner > 0) radius = min(radius, inner);
        }
        float travel = translation.Length();
        if (rotated) {
            auto arm = [](const Body *body) {
                AABox bounds = body->GetShape()->GetLocalBounds();
                return (bounds.GetCenter().Abs() + bounds.GetExtent()).Length();
            };
            float chord = 2 * (delta_rotation * old_delta_rotation.Conjugated()).GetXYZ().Length();
            // Either relative transform bounds the change in separation.
            // A small body turning on a floor does not sweep the far
            // corners of that floor through the contact patch.
            travel += chord * arm(body2);
            if (travel > mPhysicsSettings.mLinearCastMaxPenetration * radius) {
                Vec3 inverse_delta = delta_rotation.Conjugated() * delta_position -
                                     old_delta_rotation.Conjugated() * old_delta_position;
                // Subtraction of large rotated offsets can lose a small
                // change. Include the transform rounding error in the bound.
                float roundoff = 16 * FLT_EPSILON * (delta_position.Length() + old_delta_position.Length());
                travel = min(travel, inverse_delta.Length() + roundoff + chord * arm(body1));
            }
        }
        if (travel > mPhysicsSettings.mLinearCastMaxPenetration * radius) return;
    }
    // Curved contacts move off their support line under any rotation.
    if (rotated)
    {
        auto curved = [](const Body &body, SubShapeID id) {
            SubShapeID remainder;
            const Shape *leaf = body.GetShape()->GetLeafShape(id, remainder);
            if (!leaf) return true;
            auto type = leaf->GetSubType();
            return type == EShapeSubType::Cylinder || type == EShapeSubType::Capsule || type == EShapeSubType::Sphere;
        };
        for (uint32 h = input_cbp.mFirstCachedManifold; h != ManifoldMap::cInvalidHandle;)
        {
            const auto *entry = mReadCache->FromHandle(h);
            const auto &key = entry->GetKey();
            if (curved(*body1, key.GetSubShapeID1()) || curved(*body2, key.GetSubShapeID2()))
                return;
            h = entry->GetValue().mNextWithSameBodyPair;
        }
    }
    // The cache is valid, return that we've handled this body pair]=]
  # Plain rigid worlds need only solved impulses. Avoid reconstructing
  # cached manifolds for a listener with no pre-solve work.
  "if (mContactListener != nullptr)\n\t\t{\n\t\t\t// Convert constraint"
  "if (mContactListener && physika_needs_manifold(mContactListener))\n\t\t{\n\t\t\t// Convert constraint"
  # Glue never consumes OnContactRemoved. Episode expiry is based on
  # loaded or touching leaf pairs, independent of Jolt's manifold lifetime.
  "if (mContactListener != nullptr)\n\t\told_read_cache.ContactPointRemovedCallbacks(mContactListener);" ""
  "${store}" "${store}
    if (mContactListener) {
      auto *entry = mWriteCache->FromHandle(constraint.mCachedManifoldHandle);
      const auto &key = entry->GetKey();
      const auto &cache = entry->GetValue();
      Vec3 n = constraint.GetWorldSpaceNormal();
      float pressure = 0;
      for (uint32 i = 0; i < constraint.mNumContactPoints; ++i)
        pressure += cache.mContactPoints[i].mNonPenetrationLambda;
      auto friction_impulse = [&]() {
        Vec3 t1, t2;
        constraint.GetTangents(t1, t2);
        return t1 * cache.mFrictionLambda[0] + t2 * cache.mFrictionLambda[1];
      };
      // The closest corner decides separation even if the centroid has lifted.
      float gap = 0;
      bool loaded = pressure != 0 || friction_impulse() != Vec3::sZero();
      bool initial = physika_initial(mContactListener, *constraint.mBody1, *constraint.mBody2);
      if (initial || !loaded) {
        gap = FLT_MAX;
        const Body &a = *constraint.mBody1, &b = *constraint.mBody2;
        Vec3 delta = Vec3(b.GetCenterOfMassPosition() - a.GetCenterOfMassPosition());
        for (uint32 i = 0; i < constraint.mNumContactPoints; ++i) {
          const auto &p = cache.mContactPoints[i];
          Vec3 ra = a.GetRotation() * Vec3::sLoadFloat3Unsafe(p.mPosition1);
          Vec3 rb = b.GetRotation() * Vec3::sLoadFloat3Unsafe(p.mPosition2);
          float separation = (delta + (rb - ra)).Dot(n);
          // Roundoff from reconstructing two nominally coincident surfaces.
          if (initial && separation <= 4 * FLT_EPSILON * n.Abs().Dot(delta.Abs() + ra.Abs() + rb.Abs()))
            separation = 0;
          gap = min(gap, separation);
          if (gap <= 0) break;
        }
      }
      uint32 first, second;
      bool reactions;
      bool onset = physika_touch(mContactListener, *constraint.mBody1, key.GetSubShapeID1(),
                                 *constraint.mBody2, key.GetSubShapeID2(), loaded ? 0 : gap, first, second, reactions);
      if (!onset && !reactions) continue;
      float count = float(constraint.mNumContactPoints);
      Vec3 tangent = friction_impulse();
      // Friction acts at the full manifold centroid, including lifted corners.
      Vec3 center1 = Vec3::sZero(), center2 = Vec3::sZero();
      for (uint32 i = 0; i < constraint.mNumContactPoints; ++i) {
        const auto &p = cache.mContactPoints[i];
        center1 += Vec3::sLoadFloat3Unsafe(p.mPosition1);
        center2 += Vec3::sLoadFloat3Unsafe(p.mPosition2);
      }
      center1 /= count;
      center2 /= count;
      if (onset) {
        // Retain the reduced patch that actually carried the solved load.
        Vec3 corners[2 * MaxContactPoints];
        for (uint32 i = 0; i < constraint.mNumContactPoints; ++i) {
          corners[2*i] = Vec3::sLoadFloat3Unsafe(cache.mContactPoints[i].mPosition1);
          corners[2*i+1] = Vec3::sLoadFloat3Unsafe(cache.mContactPoints[i].mPosition2);
        }
        physika_onset(mContactListener, *constraint.mBody1, first, *constraint.mBody2, second,
                      center1, center2, n, n * pressure + tangent, initial && gap <= 0,
                      key.GetSubShapeID1(), key.GetSubShapeID2(), corners, constraint.mNumContactPoints);
      }
      if (!reactions) continue;
      // The reduced manifold has at most four points in arbitrary
      // order. Each diagonal of a convex quad triangulates it once.
      auto corner = [&](uint32 i) { return Vec3::sLoadFloat3Unsafe(cache.mContactPoints[i].mPosition1); };
      float area = 0;
      for (uint32 i = 0; i < constraint.mNumContactPoints; ++i)
        for (uint32 j = 0; j < i; ++j)
          for (uint32 k = 0; k < j; ++k)
            area += (corner(j) - corner(i)).Cross(corner(k) - corner(i)).Length();
      area /= (count == 4 ? 4 : 2) * count;
      Vec3 friction = tangent / count;
      for (uint32 i = 0; i < constraint.mNumContactPoints; ++i) {
        const auto &p = cache.mContactPoints[i];
        Vec3 f = n * p.mNonPenetrationLambda + friction;
        // For the support solve distribute the patch friction by normal
        // load. Keep the original centroid wrench in the base reaction.
        float share = pressure > 0 ? (p.mNonPenetrationLambda / pressure) * constraint.mNumContactPoints : 0;
        Vec3 support = n * p.mNonPenetrationLambda + share * friction;
        Vec3 spin = i == 0 ? n * cache.mAngularFrictionLambda : Vec3::sZero();
        Vec3 a = Vec3::sLoadFloat3Unsafe(p.mPosition1), b = Vec3::sLoadFloat3Unsafe(p.mPosition2);
        physika_reaction(mContactListener, *constraint.mBody1, key.GetSubShapeID1(), key.GetSubShapeID2(), a, -f, -spin,
                         *constraint.mBody2, b, -n, constraint.mCombinedFriction, -support, area, center1);
        physika_reaction(mContactListener, *constraint.mBody2, key.GetSubShapeID2(), key.GetSubShapeID1(), b, f, spin,
                         *constraint.mBody1, a, n, constraint.mCombinedFriction, support, area, center2);
      }
    }")

# Principal moments have units of mass times length squared. A fixed
# magnitude cutoff replaces valid small bodies with a unit sphere.
patch_jolt(Jolt/Physics/Body/MotionProperties.cpp
  9f16b5c16d74adcbb732b7d9829a37336ead0cda1399c2226890f01d80e0adb8
  "!diagonal.IsNearZero()" "diagonal.ReduceMin() > 0.0f")


if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

add_library(core STATIC)
target_sources(core PRIVATE tests/interfaces.cpp)
target_sources(core PRIVATE core/table.cpp core/grid.cpp core/frame.cpp core/asset.cpp core/clock.cpp core/ids.cpp)
add_executable(test_core tests/core.cpp)
target_link_libraries(test_core PRIVATE core)
enable_testing()
find_package(Python3 COMPONENTS Interpreter QUIET)
function(test_kernel name source entry)
  physika_kernel(cpu_test "${source}" "${entry}" cpp)
  physika_kernel(msl_test "${source}" "${entry}" metal)
  physika_kernel(spv_test "${source}" "${entry}" spirv)
  add_custom_target(${name}_kernels DEPENDS "${cpu_test}" "${msl_test}" "${spv_test}")
  add_executable(test_${name} tests/${name}.cpp)
  add_dependencies(test_${name} ${name}_kernels)
  target_include_directories(test_${name} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(test_${name} PRIVATE core)
  add_test(NAME ${name} COMMAND test_${name})
endfunction()
test_kernel(slang tests/increment.slang increment)
test_kernel(probe tests/probe.slang probe_test)
test_kernel(emitter kernels/smoke/samples.slang smoke_samples)
test_kernel(voxelize kernels/smoke/voxelize.slang smoke_voxelize)
add_executable(test_layout tests/layout.cpp)
target_link_libraries(test_layout PRIVATE core)
add_test(NAME layout COMMAND test_layout)
add_test(NAME core COMMAND test_core)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
add_subdirectory(gpu)
# Private JSON dependency. Only core sees its headers.
set(json_url "https://codeload.github.com/ibireme/yyjson/tar.gz/7871d321ff4cd8068c1f777c97975dc2fb640ab3")
if(DEFINED ENV{PHYSIKA_DEPS})
  set(json_url "$ENV{PHYSIKA_DEPS}/7871d321ff4cd8068c1f777c97975dc2fb640ab3.tar.gz")
endif()
FetchContent_Declare(yyjson URL "${json_url}"
  URL_HASH SHA256=a3bc9626ec0ba8bcc0644cc5355b3cf6eeda3188caf72bd7caa0c305acc78e79
  SOURCE_SUBDIR src)
FetchContent_MakeAvailable(yyjson)
add_subdirectory(core/vsim)

add_library(rigid STATIC solvers/rigid/checkpoint.cpp solvers/rigid/geometry.cpp solvers/dust/solids.cpp solvers/debris/chips.cpp solvers/fracture/glue.cpp solvers/rigid/fields.cpp solvers/rigid/solver.cpp solvers/rigid/bodies.cpp solvers/rigid/constraints.cpp)
target_link_libraries(rigid PUBLIC core Jolt manifold)

physika_kernel(program_cpp kernels/program.slang force_program cpp)
physika_embed(program_header kernels/program.slang force_program test_forces)
target_sources(rigid PRIVATE world/program.cpp "${program_header}" "${program_cpp}")
set_source_files_properties("${program_cpp}" PROPERTIES HEADER_FILE_ONLY TRUE)
physika_kernel(force_cpp kernels/forces.slang force_eval cpp)
physika_embed(force_header kernels/forces.slang force_eval physika_engine physika_cloth)
target_sources(rigid PRIVATE world/forces.cpp "${force_header}" "${force_cpp}")
set_source_files_properties("${force_cpp}" PROPERTIES HEADER_FILE_ONLY TRUE)
add_library(world STATIC world/storage.cpp world/poses.cpp world/runtime.cpp world/rigid.cpp)

target_include_directories(rigid PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(world PUBLIC rigid gpu)
add_executable(test_forces tests/forces.cpp "${program_header}")
target_include_directories(test_forces PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(test_forces PRIVATE world)
add_test(NAME forces COMMAND test_forces)
set_tests_properties(forces PROPERTIES SKIP_RETURN_CODE 77)
add_executable(test_poses tests/poses.cpp)
target_link_libraries(test_poses PRIVATE world)
add_test(NAME poses COMMAND test_poses WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/break.vsim")
add_executable(test_world tests/world.cpp)
target_link_libraries(test_world PRIVATE world)
add_test(NAME world COMMAND test_world WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/break.vsim")

add_executable(physika_engine physika_engine.cpp export/vdb.cpp third_party/lz4.c)
target_include_directories(physika_engine PRIVATE third_party)
target_link_libraries(physika_engine PRIVATE physika_capi world vsim_json)
if(WIN32)
  target_link_libraries(physika_engine PRIVATE psapi)
elseif(APPLE)
  target_link_libraries(physika_engine PRIVATE "-framework IOKit" "-framework CoreFoundation")
endif()

# Identify the engine even in an exported tree without Git metadata.
file(GLOB_RECURSE engine_inputs CONFIGURE_DEPENDS
  export/* capi/* core/* world/* gpu/* kernels/* cmake/* solvers/* third_party/*)
list(APPEND engine_inputs "${CMAKE_CURRENT_SOURCE_DIR}/physika_engine.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${engine_inputs})
set(build_key "${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}/${CMAKE_CXX_COMPILER_ID}/${CMAKE_CXX_COMPILER_VERSION}/${CMAKE_CXX_FLAGS}")
if(sanitizer)
  string(APPEND build_key "/${sanitizer}")
endif()
foreach(input IN LISTS engine_inputs)
  file(SHA256 "${input}" digest)
  string(APPEND build_key "${digest}")
endforeach()
foreach(config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  string(APPEND build_key "/${CMAKE_CXX_FLAGS_${config}}")
endforeach()
string(SHA256 build_hash "${build_key}/${CMAKE_OSX_ARCHITECTURES}/${CMAKE_GENERATOR_PLATFORM}")
target_compile_definitions(core PRIVATE PHYSIKA_BUILD="${build_hash}-$<CONFIG>")
target_compile_definitions(physika_engine PRIVATE PHYSIKA_BUILD="${build_hash}-$<CONFIG>")

set(MANIFOLD_TEST OFF CACHE BOOL "" FORCE)
set(MANIFOLD_CROSS_SECTION OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(manifold_url "https://codeload.github.com/elalish/manifold/tar.gz/32271a1a999ce721ffaf5ab10e9746ceeb696547")
if(DEFINED ENV{PHYSIKA_DEPS})
  set(manifold_url "$ENV{PHYSIKA_DEPS}/32271a1a999ce721ffaf5ab10e9746ceeb696547.tar.gz")
endif()
FetchContent_Declare(manifold
  URL "${manifold_url}"
  URL_HASH SHA256=742d68ebb4fa88fb8ba3dea8de2094829730b2d246c7f4f4ad7eac3314ac6c5f)
FetchContent_MakeAvailable(manifold)
target_sources(rigid PRIVATE solvers/fracture/cut.cpp solvers/fracture/surface.cpp solvers/rigid/impact.cpp)

add_library(physika_capi STATIC capi/physika.cpp)
target_link_libraries(physika_capi PRIVATE world)
target_include_directories(physika_capi PUBLIC capi)
add_executable(test_capi tests/capi.c tests/concurrent.cpp)
target_compile_features(test_capi PRIVATE c_std_11)
target_link_libraries(test_capi PRIVATE physika_capi)
add_test(NAME capi_concurrent COMMAND test_capi concurrent WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/break.vsim")
add_test(NAME capi_events COMMAND test_capi events WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/events.vsim")
add_test(NAME capi_joints COMMAND test_capi joints WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/joints.vsim")
add_test(NAME capi_loads COMMAND test_capi loads WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/loads.vsim")
add_test(NAME capi COMMAND test_capi WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/break.vsim")

if(Python3_Interpreter_FOUND)
  add_test(NAME cli COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_cli.py" $<TARGET_FILE:physika_engine>)
  set_tests_properties(cli PROPERTIES TIMEOUT 60)
endif()

# Keep multiply and add separate throughout scene processing and replay.
foreach(target core rigid world physika_engine physika_capi Jolt manifold)
  if(MSVC)
    target_compile_options(${target} PRIVATE /fp:strict)
  else()
    target_compile_options(${target} PRIVATE -ffp-contract=off)
  endif()
endforeach()

physika_embed(sparse_kernel kernels/sparse/build.slang sparse_build test_sparse)
target_sources(core PRIVATE core/sparse.cpp "${sparse_kernel}")
target_include_directories(core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
physika_embed(sparse_test tests/sparse.slang sparse_check test_sparse)
add_executable(test_sparse tests/sparse.cpp "${sparse_test}")
target_include_directories(test_sparse PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(test_sparse PRIVATE gpu)
add_test(NAME sparse COMMAND test_sparse)
set_tests_properties(sparse PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 90)

physika_embed(volume_code tests/volume.slang sample_volume test_device_world)
add_executable(test_device_world tests/device_world.cpp "${volume_code}")
target_include_directories(test_device_world PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(test_device_world PRIVATE physika_capi world)
add_test(NAME device_world COMMAND test_device_world WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/break.vsim")
set_tests_properties(device_world PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

physika_embed(collider_code kernels/colliders/service.slang collider_service physika_engine liquid_study physika_cloth test_colliders)
physika_embed(face_code kernels/colliders/service.slang collider_faces physika_engine liquid_study test_colliders)
target_sources(world PRIVATE world/colliders.cpp "${collider_code}" "${face_code}")
target_include_directories(world PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
add_executable(test_colliders tests/colliders.cpp)
target_link_libraries(test_colliders PRIVATE world gpu)
add_test(NAME colliders COMMAND test_colliders)
set_tests_properties(colliders PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

target_sources(world PRIVATE solvers/smoke/module.cpp)
# One lane per shared row on Apple GPUs. Keep Vulkan within its guaranteed
# workgroup limit. Both shader entry points share the same source.
if(APPLE)
  set(pressure_lanes 1024)
else()
  set(pressure_lanes 128)
endif()
set_source_files_properties(solvers/pressure/solve.cpp PROPERTIES COMPILE_DEFINITIONS "PRESSURE_LANES=${pressure_lanes}")
set_source_files_properties(kernels/pressure/cycle.slang PROPERTIES SLANG_OPTIONS "-DPRESSURE_LANES=${pressure_lanes}")
physika_embed(coarse_code kernels/pressure/cycle.slang pressure_coarse physika_engine liquid_study)
physika_embed(pressure_code kernels/pressure/cycle.slang pressure_cycle physika_engine liquid_study)
physika_embed(pressure_graph_code kernels/pressure/graph.slang pressure_graph physika_engine liquid_study)
physika_embed(pressure_faces_code kernels/pressure/faces.slang pressure_faces physika_engine liquid_study)
target_sources(world PRIVATE solvers/pressure/solve.cpp "${coarse_code}" "${pressure_graph_code}" "${pressure_code}" "${pressure_faces_code}")
foreach(pass centres samples voxelize boundary front shape color correct curl outlet_weights emit forces predict publish regrid)
  physika_embed(smoke_code kernels/smoke/${pass}.slang smoke_${pass} physika_engine)
  target_sources(world PRIVATE "${smoke_code}")
endforeach()
physika_kernel(transport_cpp kernels/smoke/correct.slang smoke_correct cpp)
foreach(pass predict forces flux)
  physika_kernel(${pass}_cpp kernels/smoke/${pass}.slang smoke_${pass} cpp)
endforeach()
set_source_files_properties("${transport_cpp}" "${predict_cpp}" "${forces_cpp}" "${flux_cpp}" PROPERTIES HEADER_FILE_ONLY TRUE)
add_executable(test_transport tests/transport.cpp "${transport_cpp}" "${predict_cpp}" "${forces_cpp}" "${flux_cpp}")
target_include_directories(test_transport PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${physika_slang_SOURCE_DIR}/include")
add_executable(test_predict tests/predict.cpp "${predict_cpp}")
target_include_directories(test_predict PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(test_predict PRIVATE core)
add_test(NAME predict COMMAND test_predict)
target_link_libraries(test_transport PRIVATE core)
add_test(NAME transport COMMAND test_transport)
foreach(pass combustion front shape emit)
  physika_kernel(kernel_cpp kernels/smoke/${pass}.slang smoke_${pass} cpp)
  set_source_files_properties("${kernel_cpp}" PROPERTIES HEADER_FILE_ONLY TRUE)
  add_executable(test_${pass} tests/${pass}.cpp "${kernel_cpp}")
  target_include_directories(test_${pass} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME ${pass} COMMAND test_${pass})
endforeach()
add_executable(test_smoke tests/smoke.cpp)
target_link_libraries(test_smoke PRIVATE world)
add_test(NAME smoke COMMAND test_smoke WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/break.vsim")
# The software Vulkan check slot runs all replay, retry and checkpoint bakes on four cores.
set_tests_properties(smoke PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

physika_embed(liquid_code kernels/liquid/solve.slang liquid_step physika_engine liquid_study)
target_sources(world PRIVATE solvers/liquid/module.cpp "${liquid_code}")
target_sources(world PRIVATE solvers/liquid/study.cpp)
add_executable(test_inlet tests/inlet.cpp)
target_link_libraries(test_inlet PRIVATE core)
add_test(NAME inlet COMMAND test_inlet)
add_executable(liquid_study solvers/liquid/main.cpp)
target_link_libraries(liquid_study PRIVATE world)
if(Python3_Interpreter_FOUND)
  add_test(NAME liquid COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/liquid.py" $<TARGET_FILE:liquid_study> $<TARGET_FILE:physika_engine>)
  # Include both 64-tick pours on the four-core software Vulkan runner.
  set_tests_properties(liquid PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)
endif()

physika_embed(cloth_code kernels/deformable/solve.slang cloth_solve physika_engine physika_cloth)
physika_kernel(cloth_cpp kernels/deformable/solve.slang cloth_solve cpp)
set_source_files_properties("${cloth_cpp}" PROPERTIES HEADER_FILE_ONLY TRUE)
add_library(cloth_solver STATIC solvers/cloth/solve.cpp solvers/deformable/chambers.cpp solvers/deformable/solve.cpp solvers/deformable/cpu.cpp "${cloth_code}" "${cloth_cpp}")
target_include_directories(cloth_solver PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(cloth_solver PUBLIC world)
add_executable(physika_cloth solvers/cloth/main.cpp)
target_link_libraries(physika_cloth PRIVATE cloth_solver)
target_link_libraries(physika_engine PRIVATE cloth_solver)
target_compile_definitions(cloth_solver PRIVATE PHYSIKA_BUILD="${build_hash}-$<CONFIG>")
if(Python3_Interpreter_FOUND)
  add_test(NAME cloth COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/cloth.py" $<TARGET_FILE:physika_cloth>)
  set_tests_properties(cloth PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 90)
endif()

add_executable(test_pressure tests/pressure.cpp)
target_link_libraries(test_pressure PRIVATE world)
add_test(NAME pressure COMMAND test_pressure)
add_test(NAME pressure_box COMMAND test_pressure --box)
set_tests_properties(pressure pressure_box PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

physika_checked_tests()
