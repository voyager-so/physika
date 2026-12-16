# Physika engine. SPDX-License-Identifier: MIT OR Apache-2.0
cmake_minimum_required(VERSION 3.20...3.24)
project(physika_engine C CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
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

# Generate an overlay from the pinned sources. Check the whole input on
# upgrades, including context outside the snippets we replace.
set(jolt_overlay "${CMAKE_CURRENT_BINARY_DIR}/jolt-overlay")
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
patch_jolt(Jolt/Physics/PhysicsSystem.cpp
  e3373f560e60cdd60ac0f237a4508cc78bf226789b07f0e8a7df11626cbece3d
  # Structural edits made while rebuilding can invalidate contacts. Reset
  # before applying the saved invalidations at the checkpoint boundary.
  "if (!mBodyManager.RestoreState(inStream))" "mBodyManager.ValidateContactCacheForAllBodies();
    if (!mBodyManager.RestoreState(inStream))"
  "JPH_NAMESPACE_BEGIN" "JPH_NAMESPACE_BEGIN
extern thread_local const Body *physika_cast;
static thread_local Vec3 physika_ccd_impulse;
void physika_candidate(ContactListener *, const Body &, SubShapeID);
void physika_resolved(ContactListener *, const Body &, const Body &, SubShapeID, Vec3, Vec3, Vec3, Vec3, float);"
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
                       r1_plus_u, r2, physika_ccd_impulse, ccd_body->mContactNormal, approach);")

# Read converged reactions (including resting contacts and friction) before
# the contact cache is recycled. The pre-solve callback only knows speeds.
set(store "table[(int)constraint.mBody1->GetMotionType()][(int)constraint.mBody2->GetMotionType()](constraint, *mWriteCache);")
patch_jolt(Jolt/Physics/Constraints/ContactConstraintManager.cpp
  a8f58e2e600781dbe63a97ddc2fdc0898d22b421230c19b6b9c137b10ad3220a
  "JPH_NAMESPACE_BEGIN" "JPH_NAMESPACE_BEGIN
void physika_reaction(ContactListener *, const Body &, SubShapeID, Vec3, Vec3, Vec3, const Body &, Vec3, Vec3, float, Vec3);"
  "${store}" "${store}
    if (mContactListener) {
      auto *entry = mWriteCache->FromHandle(constraint.mCachedManifoldHandle);
      const auto &key = entry->GetKey();
      const auto &cache = entry->GetValue();
      Vec3 n = constraint.GetWorldSpaceNormal(), t1, t2;
      constraint.GetTangents(t1, t2);
      Vec3 friction = (t1 * cache.mFrictionLambda[0] + t2 * cache.mFrictionLambda[1]) / float(constraint.mNumContactPoints);
      float pressure = 0;
      for (uint32 i = 0; i < constraint.mNumContactPoints; ++i)
        pressure += cache.mContactPoints[i].mNonPenetrationLambda;
      for (uint32 i = 0; i < constraint.mNumContactPoints; ++i) {
        const auto &p = cache.mContactPoints[i];
        Vec3 f = n * p.mNonPenetrationLambda + friction;
        // For the support solve distribute the patch friction by normal
        // load. Keep the original centroid wrench in the base reaction.
        float share = pressure > 0 ? (p.mNonPenetrationLambda / pressure) * constraint.mNumContactPoints : 0;
        Vec3 support = n * p.mNonPenetrationLambda + share * friction;
        Vec3 spin = i == 0 ? n * cache.mAngularFrictionLambda : Vec3::sZero();
        Vec3 a = Vec3::sLoadFloat3Unsafe(p.mPosition1), b = Vec3::sLoadFloat3Unsafe(p.mPosition2);
        physika_reaction(mContactListener, *constraint.mBody1, key.GetSubShapeID1(), a, -f, -spin,
                         *constraint.mBody2, b, -n, constraint.mCombinedFriction, -support);
        physika_reaction(mContactListener, *constraint.mBody2, key.GetSubShapeID2(), b, f, spin,
                         *constraint.mBody1, a, n, constraint.mCombinedFriction, support);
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
add_test(NAME core COMMAND test_core)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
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

add_library(world STATIC world/runtime.cpp world/rigid.cpp solvers/dust/cloud.cpp)
target_link_libraries(world PUBLIC rigid)
add_executable(test_world tests/world.cpp)
target_link_libraries(test_world PRIVATE world)
add_test(NAME world COMMAND test_world WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/break.vsim")

add_executable(physika_engine physika_engine.cpp)
target_link_libraries(physika_engine PRIVATE physika_capi world vsim_json)
if(WIN32)
  target_link_libraries(physika_engine PRIVATE psapi)
endif()

# Identify the engine even in an exported tree without Git metadata.
file(GLOB_RECURSE engine_inputs CONFIGURE_DEPENDS
  capi/* core/* world/* solvers/* third_party/*)
list(APPEND engine_inputs "${CMAKE_CURRENT_SOURCE_DIR}/physika_engine.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${engine_inputs})
set(build_key "${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}/${CMAKE_CXX_COMPILER_ID}/${CMAKE_CXX_COMPILER_VERSION}/${CMAKE_CXX_FLAGS}")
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
target_sources(rigid PRIVATE solvers/fracture/cut.cpp solvers/rigid/impact.cpp)

add_library(physika_capi STATIC capi/physika.cpp)
target_link_libraries(physika_capi PRIVATE world)
target_include_directories(physika_capi PUBLIC capi)
add_executable(test_capi tests/capi.c)
target_compile_features(test_capi PRIVATE c_std_11)
target_link_libraries(test_capi PRIVATE physika_capi)
add_test(NAME capi COMMAND test_capi WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/break.vsim")

find_package(Python3 COMPONENTS Interpreter QUIET)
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
