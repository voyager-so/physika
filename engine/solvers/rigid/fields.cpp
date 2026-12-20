// SPDX-License-Identifier: MIT OR Apache-2.0
#include "state.h"
#include "world/field_record.h"
#include <cfenv>
#include <Jolt/Geometry/RayAABox.h>
#include <Jolt/Physics/Collision/CollidePointResult.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>

namespace physika::rigid {
// Gather once before applying any program. Every target reads the same
// substep snapshot. Programs accumulate in manifest order without atomics.
void Solver::State::apply_programs(float time, float dt) {
  std::vector<float> snapshot(8*ids.size()), loads(6*ids.size());
  for (size_t i=0; i<ids.size(); ++i) {
    Vec3 p;
    auto v = glue->sample(i, p);
    for (int j=0; j<3; ++j) {
      snapshot[8*i+j] = p[j];
      snapshot[8*i+4+j] = v[j];
    }
    if (glue->receiver(i)) snapshot[8*i+3] = 1 / bodies[i].mass;
  }
  for (auto &program : programs) {
    size_t n = program.targets.size();
    parallel_ranges("Force program", n, std::min<size_t>(n,jobs.GetMaxConcurrency()),
                    [&](size_t begin, size_t end) {
      world::evaluate(program,snapshot.data(),ids.size(),time,dt,begin,end,loads.data());
    });
  }
  for (size_t i=0; i<ids.size(); ++i) {
    if (!snapshot[8*i+3]) continue;
    auto f = loads.data()+6*i;
    Vec3 force(f[0],f[1],f[2]), torque(f[3],f[4],f[5]);
    if (!std::isfinite(force.LengthSq()) || !std::isfinite(torque.LengthSq()))
      throw core::Error("rigid.program", "Non-finite force or torque", "Check input scales and division by zero.");
    if (force!=Vec3::sZero() || torque!=Vec3::sZero())
      glue->apply(i, force, torque);
  }
}
dust::XYZ Solver::local_center(size_t piece) const {
  auto com = state->glue->local_center(unsigned(piece));
  auto& b = state->bodies.at(piece);
  dust::XYZ local{com.GetX(),com.GetY(),com.GetZ()};
  // The collider pose interpolates scale. Compound children are already
  // expressed in metres and have a unit parent scale.
  if (b.shape->kind != "COMPOUND")
    for (int a=0;a<3;++a) if (b.xf.s[a]!=0) local[a]/=b.xf.s[a];
  return local;
}

size_t Solver::blast_count() const { return state->ids.size(); }

// Snapshot individual compound leaves so the outlet alone is transparent.
std::vector<Solver::Pose> Solver::blast_poses() const {
  std::vector<Pose> poses(state->ids.size());
  for (size_t i=0;i<poses.size();++i) {
    auto id=state->ids[i];
    if (id.IsInvalid()) continue;
    auto body=state->sys.GetBodyLockInterfaceNoLock().TryGetBody(id);
    if (!body || !body->IsInBroadPhase()) continue;
    auto p=body->GetPosition();
    auto q=body->GetRotation();
    (void)state->glue->pose(i,*body,p,q);
    Vec3 center;
    (void)state->glue->sample(i,center);
    poses[i]={{center[0],center[1],center[2]},{q.GetX(),q.GetY(),q.GetZ(),q.GetW()}};
  }
  return poses;
}

// A cube face partitions solid angle without a pole. Split only beams
// overlapping the swept bounds, retaining all unspent children for later
// shells. A shield cannot give back intercepted energy by moving away.
bool Solver::blast(Front& wave,const std::vector<Pose>& before,double begin,double end,
                   const Hit& hit,float samples,uint64_t budget,uint64_t first_hit_bytes) const {
  if (end<=begin) return true;
  auto vec=[](dust::XYZ p) { return Vec3(p[0],p[1],p[2]); };
  auto rot=[](Pose p) { auto q=p.rotation; return Quat(q[0],q[1],q[2],q[3]); };
  Vec3 origin=vec(wave.origin);
  float inner=float(std::max(0.,begin-wave.start)*wave.speed);
  float outer=float((end-wave.start)*wave.speed);
  float start=float(std::max(0.,(wave.start-begin)/(end-begin)));
  struct Target {
    size_t i;
    const Shape* shape;
    Vec3 a,b;
    Quat qa,qb;
    AABox box;
    float width,reach,lo,hi;
  };
  // Include both pose arrays, candidate lists along the recursion stack
  // and transient vector growth while replacing the old frontier.
  auto admit=[&](uint64_t bytes) {
    if (bytes>budget) throw core::Error("world.memory","Blast front exceeds the host budget",
                                        "Increase the host memory budget.");
  };
  uint64_t poses=(before.size()+state->ids.size())*sizeof(Pose);
  if (wave.open.empty()) {
    if (wave.open.capacity()<6) {
      admit(6*sizeof(Beam));
      wave.open.reserve(6);
      budget-=6*sizeof(Beam);
    }
    for (int f=0;f<6;++f) wave.open.push_back({f,0,0,1});
  }
  admit(poses);
  std::vector<Target> targets;
  bool further=false;
  auto after=blast_poses();
  for (size_t i=0;i<after.size();++i) {
    if (i==wave.outlet || after[i].rotation==Pose{}.rotation) continue;
    auto body=state->sys.GetBodyLockInterfaceNoLock().TryGetBody(state->ids[i]);
    auto shape=state->glue->collider(i,*body);
    auto old=i<before.size() && before[i].rotation!=Pose{}.rotation ? before[i] : after[i];
    Vec3 b=vec(after[i].center)-origin;
    Vec3 a=(1-start)*(vec(old.center)-origin)+start*b;
    auto qb=rot(after[i]),qa=rot(old).SLERP(qb,start);
    auto box=shape->GetWorldSpaceBounds(Mat44::sRotationTranslation(qa,a),Vec3::sOne());
    box.Encapsulate(shape->GetWorldSpaceBounds(Mat44::sRotationTranslation(qb,b),Vec3::sOne()));
    auto local=shape->GetLocalBounds();
    auto extent=local.GetExtent();
    // A rotating corner can leave the union of the endpoint boxes.
    float radius=(local.GetCenter().Abs()+extent).Length();
    box.ExpandBy(Vec3::sReplicate(radius*std::max(0.f,1-std::abs(qa.Dot(qb)))));
    float far=(box.GetCenter().Abs()+box.GetExtent()).Length();
    further |= far>outer;
    if (far<inner || box.GetSqDistanceTo(Vec3::sZero())>outer*outer) continue;
    // Resolve the smaller transverse dimension of flat plates and rods.
    float dimensions[]={extent[0],extent[1],extent[2]};
    std::sort(dimensions,dimensions+3);
    if (!(dimensions[1]>0)) continue;
    if (inner==0 && box.Contains(Vec3::sZero())) {
      // Test solid leaves even in wrappers and authored compounds.
      // A triangle sheet only blocks rays at a surface intersection.
      struct Enclosed final : AnyHitCollisionCollector<CollidePointCollector> {
        const Shape* root;
        explicit Enclosed(const Shape* shape) : root(shape) {}
        void AddHit(const CollidePointResult& result) override {
          SubShapeID rest;
          if (root->GetLeafShape(result.mSubShapeID2,rest)->GetType()==EShapeType::Convex)
            AnyHitCollisionCollector::AddHit(result);
        }
      } inside(shape);
      shape->CollidePoint(qa.Conjugated()*(-a),{},inside);
      if (inside.HadHit()) return false;
    }
    // A rigid rotation makes the local ray curved. Over normalized time
    // its second derivative is bounded by theta² |r| + 2 theta |dr|.
    // Subdivide until the chord error fits the angular quadrature scale.
    float theta=2*std::acos(std::min(1.f,std::abs(qa.Dot(qb))));
    float curvature=theta*(theta*(outer+std::max(a.Length(),b.Length()))+
                           2*(outer-inner+(b-a).Length()));
    float tolerance=dimensions[1]/samples;
    double segments=std::max(1.,std::ceil(std::sqrt(double(curvature)/(8*tolerance))));
    if (!(segments<=UINT32_MAX)) throw core::Error("world.memory","Blast sweep exceeds addressable storage","Reduce spin per substep.");
    admit(poses+3*(targets.size()+uint64_t(segments))*sizeof(Target));
    for (uint64_t k=0;k<uint64_t(segments);++k) {
      float lo=float(k/segments), hi=float((k+1)/segments);
      auto p=(1-lo)*a+lo*b,q=(1-hi)*a+hi*b;
      auto from=qa.SLERP(qb,lo),to=qa.SLERP(qb,hi);
      float reach=std::min(far,inner+hi*(outer-inner));
      float step=std::min(1.f,2*dimensions[1]/reach)/samples;
      targets.push_back({i,shape,p,q,from,to,box,step,reach,lo,hi});
    }
  }
  if (targets.empty()) return further;
  uint64_t scratch=poses+targets.capacity()*sizeof(Target)+targets.size()*sizeof(Target*);
  std::vector<Beam> open;
  auto keep=[&](Beam beam,uint64_t active) {
    if (open.size()==open.capacity()) admit(active+3*(open.size()+1)*sizeof(Beam));
    open.push_back(beam);
  };
  RayCastSettings settings;
  settings.mBackFaceModeTriangles=EBackFaceMode::CollideWithBackFaces;
  auto trace=[&](auto&& self,Beam beam,const std::vector<const Target*>& possible,uint64_t active)->void {
    int face=beam.face;
    float u=beam.u,v=beam.v,h=beam.half;
    int z=face/2,x=(z+1)%3,y=(z+2)%3;
    float sign=face%2 ? -1.f : 1.f;
    Vec3 dir=Vec3::sZero();
    dir.SetComponent(z,sign); dir.SetComponent(x,u); dir.SetComponent(y,v);
    dir=dir.Normalized();
    auto localRay=[&](const Target& t) {
      Vec3 a=t.qa.Conjugated()*((inner+t.lo*(outer-inner))*dir-t.a);
      Vec3 b=t.qb.Conjugated()*((inner+t.hi*(outer-inner))*dir-t.b);
      return RayCast(a,b-a);
    };
    std::vector<const Target*> overlap;
    float step=2;
    for (auto t:possible) {
      auto lo=t->box.mMin,hi=t->box.mMax;
      float l=std::max(0.f,sign>0 ? lo[z] : -hi[z]), r=sign>0 ? hi[z] : -lo[z];
      auto outside=[&](int axis,float c) {
        return lo[axis]>(c+h)*((c+h)>0 ? r : l) || hi[axis]<(c-h)*((c-h)>0 ? l : r);
      };
      if (r<=0 || outside(x,u) || outside(y,v)) continue;
      // Cull long, oblique bounds in the same local frame as the cast.
      // Normalizing the cube direction cannot enlarge its angular chord.
      auto local=t->shape->GetLocalBounds();
      auto pad=Vec3::sReplicate(1.414214f*h*t->reach);
      auto ray=localRay(*t);
      if (RayAABox(ray.mOrigin,RayInvDirection(ray.mDirection),local.mMin-pad,local.mMax+pad)>1) continue;
      if (overlap.size()==overlap.capacity())
        admit(active+open.capacity()*sizeof(Beam)+3*(overlap.size()+1)*sizeof(Target*));
      overlap.push_back(t);
      step=std::min(step,t->width);
    }
    if (overlap.empty()) { keep(beam,active); return; }
    active+=overlap.capacity()*sizeof(Target*);
    if (2*h>step && h>std::numeric_limits<float>::epsilon()) {
      auto firstChild=open.size();
      for (float du:{-.5f,.5f}) for (float dv:{-.5f,.5f})
        self(self,{face,u+du*h,v+dv*h,h*.5f},overlap,active);
      // Recombine untouched directions. Only interception boundaries
      // need persistent refinement when the shell advances.
      if (open.size()==firstChild+4 && open[firstChild].half==h*.5f &&
          open[firstChild+1].half==h*.5f && open[firstChild+2].half==h*.5f &&
          open[firstChild+3].half==h*.5f) {
        open.resize(firstChild);
        open.push_back(beam);
      }
      return;
    }
    const Target* first=nullptr;
    float fraction=2,localTime=0;
    Vec3 normal=Vec3::sZero();
    for (auto t:overlap) {
      // Transform both endpoints into the moving receiver's frame.
      if (t->lo>=fraction) continue;
      auto ray=localRay(*t);
      ClosestHitCollisionCollector<CastRayCollector> closest;
      t->shape->CastRay(ray,settings,{},closest);
      if (!closest.HadHit()) continue;
      float time=t->lo+closest.mHit.mFraction*(t->hi-t->lo);
      if (time>=fraction) continue;
      first=t;
      fraction=time;
      localTime=closest.mHit.mFraction;
      if (localTime>0)
        normal=t->shape->GetSurfaceNormal(closest.mHit.mSubShapeID2,ray.GetPointOnRay(localTime));
    }
    if (!first) { keep(beam,active); return; }
    if (localTime<=0) return;
    auto n=first->qa.SLERP(first->qb,localTime)*normal;
    float d=inner+fraction*(outer-inner);
    // Exact rectangle solid angle. The authored falloff has a 1 m soft radius.
    auto area=[](double x,double y) { return std::atan2(x*y,std::sqrt(1+x*x+y*y)); };
    double omega=area(u+h,v+h)-area(u+h,v-h)-area(u-h,v+h)+area(u-h,v-h);
    float weight=float(wave.strength*omega/(4*JPH_PI))*(d*d/(1+d*d))*std::max(0.f,-dir.Dot(n));
    if (!weight) return;
    Vec3 j=-weight*n;
    Vec3 m=(d*dir-((1-localTime)*first->a+localTime*first->b)).Cross(j);
    if (first_hit_bytes) {
      // The receiver buffer first overlaps trace scratch at this callback.
      admit(first_hit_bytes);
      budget-=first_hit_bytes;
      first_hit_bytes=0;
      admit(active+open.capacity()*sizeof(Beam));
    }
    hit(first->i,d,{j[0],j[1],j[2]},{m[0],m[1],m[2]});
  };
  std::vector<const Target*> all;
  admit(scratch);
  all.reserve(targets.size());
  for (auto& t:targets) all.push_back(&t);
  for (auto beam:wave.open) trace(trace,beam,all,scratch);
  wave.open.swap(open);
  return further && !wave.open.empty();
}

void Solver::pressure(size_t piece, std::array<float,3> impulse, std::array<float,3> moment, double closing, double magnitude,
                      dust::XYZ blast, dust::XYZ spin_load) {
  state->glue->pressure(unsigned(piece), Vec3(impulse[0],impulse[1],impulse[2]),
                        Vec3(moment[0],moment[1],moment[2]), closing, magnitude,
                        Vec3(blast[0],blast[1],blast[2]), Vec3(spin_load[0],spin_load[1],spin_load[2]));
}

void Solver::State::apply_fields(int frame, const HostSampler &sample_host) {
  std::vector<size_t> targets;
  std::vector<uint64_t> receiver;
  std::vector<float> positions, velocities;
  auto append = [](auto &column, Vec3 v) {
    column.insert(column.end(), {v.GetX(), v.GetY(), v.GetZ()});
  };
  for (size_t i = 0; i < ids.size(); ++i) {
    if (!glue->receiver(i)) continue;
    if (std::any_of(fields.begin(), fields.end(), [&](const auto &entry) {
          auto owner = entry.second.owner;
          return owner < bodies.size() && bodies[owner].id == bodies[i].id;
        })) continue;
    targets.push_back(i);
    receiver.push_back(bodies[i].id);
    Vec3 p;
    append(velocities, glue->sample(i, p));
    append(positions, p);
  }
  if (targets.empty()) return;
  std::vector<float> force(3 * targets.size());
  size_t jobs_count = std::min<size_t>(jobs.GetMaxConcurrency(), targets.size());
  for (auto &entry : fields) {
    const auto &f = entry.second;
    if (f.type == "NONE") continue;
    world::Forces packed{};
    auto payload = world::bind_field(packed, f, frame);
    auto sources = uint32_t(f.points() ? f.geometry.size()/2 : 1);
    std::vector<float> samples;
    auto run = [&](world::BatchMode mode, std::vector<float> &output) {
      parallel_ranges("Fields", targets.size(), jobs_count, [&](size_t begin, size_t end) {
        size_t offset = 4ull * sources * begin;
        world::ForceInputs<const void *> input{receiver.data()+begin,positions.data()+3*begin,
                                               velocities.data()+3*begin,
                                               samples.empty() ? nullptr : samples.data()+offset};
        auto base = mode == world::BatchMode::query ? offset : 3*begin;
        world::evaluate_batch(packed,payload,input,uint32_t(end-begin),output.data()+base,mode,sources);
      });
    };
    if (f.type != "TEXTURE" && f.type != "FLUID_FLOW") {
      run(world::BatchMode::accumulate, force);
      continue;
    }
    if (sources && targets.size() > UINT32_MAX / 4 / sources)
      throw std::runtime_error("field sample count exceeds shader range");
    std::vector<float> queries(4ull * sources * targets.size());
    run(world::BatchMode::query, queries);
    std::vector<std::array<float, 3>> points;
    for (size_t j=0; j<queries.size(); j+=4)
      if (queries[j+3]) points.push_back({queries[j],queries[j+1],queries[j+2]});
    if (points.empty()) continue;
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
    samples.resize(queries.size());
    size_t cursor = 0;
    for (size_t j=0; j<queries.size(); j+=4)
      if (queries[j+3]) std::copy_n(values.at(cursor++).data(),4,samples.data()+j);
    run(world::BatchMode::sampled, force);
  }
  for (size_t i=0; i<targets.size(); ++i) {
    Vec3 value(force[3*i],force[3*i+1],force[3*i+2]);
    if (!std::isfinite(value.LengthSq())) throw std::runtime_error("non-finite field force");
    if (value != Vec3::sZero()) glue->apply(targets[i], value, Vec3::sZero());
  }
}
} // namespace physika::rigid
