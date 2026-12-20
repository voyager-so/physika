// SPDX-License-Identifier: MIT OR Apache-2.0
#include "field_record.h"
#include "forces.h"
#include "force_eval.h"
#include "force_eval.cpp"

namespace physika::world {
using namespace core;
static const std::array<const char *, 14> types{"NONE",     "FORCE",   "WIND",      "VORTEX",     "MAGNET",
                                                  "HARMONIC", "CHARGE",  "LENNARDJ",  "TURBULENCE", "DRAG",
                                                  "GUIDE",    "TEXTURE", "FLUID_FLOW", "GRID"};
static const std::array<const char *, 11> shapes{
      "POINT",          "LINE",    "PLANE", "POINTS", "PARTICLE_POINT", "PARTICLE_LINE",
      "PARTICLE_PLANE", "SURFACE", "CURVE", "EDGES",  "CURVE_EDGES"};
static const std::array<const char *, 3> falloffs{"SPHERE", "TUBE", "CONE"};
Field decode_field(const Table &t, const Assets &assets, uint32_t r) {
    Field f{};
    auto check = [](bool ok, const char *path) {
      if (!ok) throw Error("rigid.invalid", "Invalid field", "Check field inputs", path);
    };
    auto copy3 = [](float *dst, const float *src){ std::copy_n(src,3,dst); };
    check(t.get<uint32_t>("type")[r] < types.size() && t.get<uint32_t>("shape")[r] < shapes.size() &&
              t.get<uint32_t>("falloff")[r] < falloffs.size(),
          "field type");
    f.type = types.at(t.get<uint32_t>("type")[r]);
    f.shape = shapes.at(t.get<uint32_t>("shape")[r]);
    f.falloff = falloffs.at(t.get<uint32_t>("falloff")[r]);
    f.side = t.get<int32_t>("side")[r];
    f.inverse_square = t.get<uint8_t>("inverse_square")[r];
    f.global = t.get<uint8_t>("global")[r];
    f.project = t.get<uint8_t>("project")[r];
    f.seed = t.get<uint32_t>("seed")[r];
    auto value = [&](auto name) { return t.get<float>(name)[r]; };
    f.fps = value("fps");
    f.weight = value("weight");
    f.strength = value("strength");
    f.damping = value("damping");
    f.flow = value("flow");
    f.size = value("size");
    f.noise = value("noise");
    copy3(f.origin, t.get<float>("origin", 3) + 3 * r);
    copy3(f.axis, t.get<float>("axis", 3) + 3 * r);
    auto range = [&](auto name) {
      auto v = t.get<float>(name, 3) + 3 * r;
      return Field::Range{v[0], v[1], v[2]};
    };
    f.distance = range("distance");
    f.radial = range("radial");
    Hash h;
    std::memcpy(h.data(), t.get<uint32_t>("payload",4)+4ull*r,16);
    check(f.side >= -1 && f.side <= 1 && f.global <= 1 && f.inverse_square <= 1 &&
              t.get<uint8_t>("project")[r] <= 1 && ((f.type != "TURBULENCE" && f.type != "GRID") || h != Hash{}),
          "invalid field shape or payload");
    if (h != Hash{}) {
      auto bytes = assets.at(h);
      auto p = static_cast<const std::byte *>(bytes.data);
      if (f.type == "TURBULENCE") {
        check(bytes.size >= 256, "permutation");
        std::memcpy(f.permutation.data(), p, 256);
        p += 256;
        bytes.size -= 256;
      }
      if (f.type == "GRID") {
        check(f.shape == "POINT" && f.size > 0 && bytes.size >= 12 && bytes.size <= UINT32_MAX, "grid header");
        float dims[3];
        std::memcpy(dims,p,12);
        uint64_t cells = 1;
        for (auto n : dims) {
          check(n >= 1 && n <= 16777216 && n == std::floor(n), "grid dimension");
          cells *= uint64_t(n);
          check(cells <= UINT32_MAX/12, "grid extent");
        }
        check(bytes.size == 12*(1+cells), "grid payload");
      } else check(!bytes.size || (f.stride() && bytes.size % (12 * f.stride()) == 0), "field geometry");
      f.geometry = {p, bytes.size / 12};
      for (size_t i = 0; i < f.geometry.size(); ++i)
        for (float x : f.geometry[i])
          check(std::isfinite(x), "field vertex");
    }
    if (!f.contributes())
      f.type = "NONE";
    check(f.type == "NONE" || f.fps >= 1, "field rate");
    return f;
}

namespace {
void require(bool ok) {
  if (!ok) throw Error("world.fields", "Invalid field buffer or extent",
                       "Check field records, host samples and binding limits");
}
void append(Bytes &bytes, const void *data, size_t size) {
  if (!size) return;
  require(size <= UINT32_MAX - bytes.size());
  auto p = static_cast<const std::byte *>(data);
  bytes.insert(bytes.end(),p,p+size);
}
template<size_t N> uint32_t tag(const std::array<const char *,N> &names, const std::string &value) {
  auto found = std::find(names.begin(),names.end(),value);
  require(found != names.end());
  return uint32_t(found - names.begin());
}
}
static void record(Forces &out, const Field &f, Id id, int32_t frame) {
    uint32_t r[32]{tag(types,f.type),tag(shapes,f.shape),tag(falloffs,f.falloff),
                   uint32_t(id),uint32_t(id>>32),uint32_t(f.side),
                   uint32_t(f.inverse_square | (f.global<<1) | (f.project<<2)),
                   f.seed+uint32_t(std::abs(int64_t(frame)))};
    float values[]{f.fps,f.weight,f.strength,f.damping,f.flow,f.size,f.noise,
                   f.origin[0],f.origin[1],f.origin[2],f.axis[0],f.axis[1],f.axis[2],
                   f.distance.minimum,f.distance.maximum,f.distance.power,
                   f.radial.minimum,f.radial.maximum,f.radial.power};
    std::memcpy(r+8,values,sizeof(values));
    r[27] = uint32_t(out.payload.size()/4);
    if (f.type == "TURBULENCE") append(out.payload,f.permutation.data(),256);
    r[28] = uint32_t(out.payload.size()/4);
    r[29] = uint32_t(f.geometry.size());
    append(out.records,r,sizeof(r));
    ++out.count;
}
void append_field(Forces &out, const Field &f, Id id, int32_t frame) {
  record(out,f,id,frame);
  append(out.payload,f.geometry.data,f.geometry.size()*12);
}
// A single rigid field can bind its immutable geometry directly. In particular,
// do not repack an entire volume for every substep.
ByteView bind_field(Forces &out, const Field &f, int32_t frame) {
  record(out,f,0,frame);
  if (out.payload.empty()) return {f.geometry.data,f.geometry.size()*12};
  append(out.payload,f.geometry.data,f.geometry.size()*12);
  return {out.payload.data(),out.payload.size()};
}
FluidFieldCapacity fluid_field_capacity(const std::vector<Track> &tracks) {
  FluidFieldCapacity result;
  for (const auto &track:tracks)
    if (track.table=="fluid.field") result.rows=std::max(result.rows,track.count);
  return result;
}
FluidFields fluid_fields(const Tables &inputs, const Assets &assets, int64_t tick) {
  FluidFields out{};
  auto found=inputs.find("fluid.field");
  if (found==inputs.end() || !found->second.count()) return out;
  const auto &t=found->second;
  // Match the admitted snapshot size without transient vector growth.
  out.records.reserve(128ull*t.count());
  out.payload.reserve(fluidPayloadLimit);
  auto origin=t.get<float>("grid_origin",3);
  float scale=*t.get<float>("velocity_scale"), rate=*t.get<float>("impulse_rate");
  require(scale>0 && rate>0 && rate<=10000);
  float header[]{origin[0],origin[1],origin[2],scale,rate};
  append(out.payload,header,sizeof(header));
  for (uint32_t row=0;row<t.count();++row) {
    auto f=decode_field(t,assets,row);
    if (f.type=="NONE") continue;
    require(!f.host_sampled() && !t.get<Id>("owner")[row]);
    if (f.type=="GUIDE" && f.shape=="SURFACE") {
      require(f.geometry.size()%6==0 && f.size>f.strength && f.strength>=0);
      for (size_t i=3;i<f.geometry.size();i+=6)
        for (size_t j=i;j<i+3;++j)
          for (auto component:f.geometry[j])
            out.maxGuideSpeed=std::max(out.maxGuideSpeed,std::abs(component));
    } else if (f.type=="GRID") {
      for (size_t j=1;j<f.geometry.size();++j)
        for (auto component:f.geometry[j])
          out.maxGuideSpeed=std::max(out.maxGuideSpeed,std::abs(component));
    } else {
      // Bound the sum before Blender's component clamp. Positive Flow
      // is limited to stopping the cell in the field evaluator.
      // Singular and unbounded fields still have the component clamp.
      float cap=rate*rate;
      float weight=f.weight*(f.points() ? f.geometry.size()/2 : 1);
      float magnitude=(std::abs(f.strength)+std::abs(f.noise))/f.fps;
      if (f.type=="WIND") {
        float axis=std::max({1.f,std::abs(f.axis[0]),std::abs(f.axis[1]),std::abs(f.axis[2])});
        if (f.points()) for (size_t i=1;i<f.geometry.size();i+=2)
          for (float x:f.geometry[i]) axis=std::max(axis,std::abs(x));
        magnitude*=axis;
      } else if (f.type=="TURBULENCE") magnitude*=2;
      else if (f.type=="CHARGE" || f.type=="LENNARDJ") magnitude=0;
      else if (f.type!="FORCE" || f.inverse_square) magnitude=INFINITY;
      if (f.flow<0 || f.distance.power<0 || f.radial.power<0 || !std::isfinite(magnitude))
        out.maxAcceleration=cap;
      else {
        out.maxAcceleration=std::min(cap,out.maxAcceleration+.2f*cap*weight*magnitude);
      }
    }
    require(out.payload.size()+12ull*f.geometry.size()+256<=fluidPayloadLimit);
    append_field(out,f,0,int32_t(tick));
  }
  return out;
}
Forces forces(const Table &t, const Assets &assets, int32_t frame) {
  Forces out{};
  std::map<uint32_t,uint32_t> rows;
  for (uint32_t i=0;i<t.count();++i) require(rows.emplace(t.get<uint32_t>("index")[i],i).second);
  for (auto [index,i] : rows) {
    auto f = decode_field(t,assets,i);
    auto id = t.get<Id>("owner")[i];
    append_field(out,f,id,frame);
  }
  if (out.payload.empty()) out.payload.resize(4);
  return out;
}
void evaluate_batch(const Forces &f, ByteView payload, const ForceInputs<const void *> &in, uint32_t n, float *out,
                    BatchMode mode, uint32_t sources) {
  if (!n) return;
  require(f.records.size()==128ull*f.count && n<=UINT32_MAX/3 && in.id && in.P && in.v && out);
  uint32_t params[]{n,f.count,0,uint32_t(mode)};
  auto sample_count = uint64_t(n)*sources;
  auto output_size = mode==BatchMode::query ? 4*sample_count : 3ull*n;
  auto words = [](const void *p){return static_cast<uint32_t *>(const_cast<void *>(p));};
  auto floats = [](const void *p){return static_cast<float *>(const_cast<void *>(p));};
  for (size_t i=0;i<f.count;++i) {
    auto type = words(f.records.data())[32*i];
    if (type==11 || type==12) require((mode==BatchMode::query || in.samples) && sample_count<=UINT32_MAX/4);
  }
  GlobalParams_0 globals{{params,4},{words(f.records.data()),f.records.size()/4},
                         {words(payload.data),payload.size/4},{words(in.id),2ull*n},
                         {floats(in.P),3ull*n},{floats(in.v),3ull*n},
                         {floats(in.samples),4*sample_count},{out,output_size}};
  ComputeVaryingInput range{};
  range.endGroupID = {(n+63)/64,1,1};
  force_eval(&range,nullptr,&globals);
  for (size_t i=0;i<output_size;++i)
    if (!std::isfinite(out[i]))
      throw Error("world.fields", mode == BatchMode::query ? "non-finite field query" : "non-finite field force",
                  "Reduce field strength or check field samples.");
}
void evaluate(const Forces &f, const ForceInputs<const void *> &in, uint32_t n, float *out) {
  evaluate_batch(f,{f.payload.data(),f.payload.size()},in,n,out,BatchMode::all,f.count);
}
void warm_forces(gpu::Device &device) {
  device.warm({"force_eval",gpu::embedded::force_eval,{64,1,1},8});
}
void evaluate(gpu::Step &step, const gpu::View &records, const gpu::View &payload,
              uint32_t fields, const ForceInputs<gpu::View> &in, uint32_t n,
              const gpu::View &out) {
  if (!n) return;
  auto &params = step.next.at("forces/params");
  auto one = [](const gpu::View &v, uint64_t bytes) {
    require(v.pages.size()==1 && v.pages[0].bytes>=bytes);
    return v.pages[0];
  };
  require(n<=UINT32_MAX/3 && uint64_t(n)*fields<=UINT32_MAX/4);
  gpu::Pages bindings{one(params,16),one(records,128ull*fields),one(payload,4),
                      one(in.id,8ull*n),one(in.P,12ull*n),one(in.v,12ull*n),
                      one(in.samples,16ull*n*fields),one(out,12ull*n)};
  for (uint32_t base=0;base<n;) {
    auto count = std::min(n-base,65536u);
    uint32_t data[]{n,fields,base,0};
    step.upload(params,{data,sizeof(data)});
    step.chunks.push_back({"forces",count,{gpu::Dispatch{"force_eval",{(count+63)/64,1,1},bindings},
                                           gpu::Barrier{}}});
    base+=count;
  }
}
} // namespace physika::world
