// SPDX-License-Identifier: MIT OR Apache-2.0
#include "poses.h"
#include <set>
#include <cmath>
#include <cstring>

namespace physika::world {
using namespace core;
namespace {
[[noreturn]] void invalid(std::string message) {
  throw Error("world.poses", message, "Rebake the upstream motion at the consumer resolution.");
}
using Schema = std::vector<TableDecl>;
Schema schema(PoseDemand d) {
  Schema result;
  auto table = [&](const char *name, uint32_t count, std::initializer_list<std::string_view> names) {
    auto &t = result.emplace_back(TableDecl{name, {}, count});
    for (auto n : names) {
      if (n == "jump") t.columns.push_back({"jump", Type::u32});
      else if (n == "link") t.columns.push_back({"link", Type::u64});
      else if (n.substr(0,6) == "rigid.") t.columns.push_back({std::string(n), Type::f32});
      else t.columns.push_back(column(n, SCRATCH));
    }
  };
  table("pieces", d.pieces, {"id","P","orient","v","w","scale","proto","flags","jump"});
  table("knots", d.knots, {"id","frac","P","orient","v","w"});
  if (!d.events && !d.sites) return result;
  table("events", d.events, {"kind","tick","frac","P","N","v","impulse","a","b","material",
                            "site_first","site_count","link","rigid.speed","rigid.yield","rigid.closing"});
  table("event_sites", d.sites, {"P","area"});
  return result;
}
std::string path(uint32_t slot, const std::string &table, const std::string &column) {
  return "ring/" + std::to_string(slot) + "/" + table + "/" + column;
}
std::byte *row(const gpu::View &view, uint32_t i) {
  return static_cast<std::byte *>(view.mapped.at(i / view.per_page)) +
         uint64_t(i % view.per_page) * view.stride;
}
double angle(const float *a, const float *b) {
  double dot = 0, aa = 0, bb = 0;
  for (int j = 0; j < 4; ++j) {
    dot += double(a[j])*b[j];
    aa += double(a[j])*a[j];
    bb += double(b[j])*b[j];
  }
  if (!(aa > 0 && bb > 0 && std::isfinite(aa*bb))) invalid("Invalid rotation");
  return 2 * std::acos(std::min(1., std::abs(dot)/std::sqrt(aa*bb)));
}
struct Ring final : PoseRing {
  struct Slot { int64_t tick = -1; bool live = false; gpu::Value fence = 0; uint32_t pieces = 0; };
  PoseDemand demand;
  gpu::Device &device;
  gpu::Views views;
  Schema tables;
  std::vector<Slot> slots;
  Ring(PoseDemand d, uint32_t depth, gpu::Device &dev, const gpu::Views &all)
      : demand(d), device(dev), tables(schema(d)), slots(depth) {
    for (auto &a : pose_plan(d, depth, dev.limits())) views.emplace(a.name, all.at(a.name));
  }
  const gpu::View &source(const std::string &key) const {
    return views.at(device.limits().unified ? key : key + "/upload");
  }
  void retire(int64_t tick, gpu::Value reader) override {
    if (tick < 0) invalid("Negative tick");
    auto &slot = slots[tick % slots.size()];
    if (!slot.live || slot.tick != tick) invalid("Unknown ring slot");
    slot.live = false;
    slot.fence = std::max(slot.fence, reader);
  }
  std::optional<Poses> publish(const Generation &g, gpu::Executor &executor,
                               const std::function<bool(gpu::Progress)> &progress, gpu::Chunks *pending) override {
    return pack_generation(g, executor, progress, false, pending);
  }
  Poses seed(const Generation &g, gpu::Executor &executor) override {
    return pack_generation(g, executor, [](auto) { return true; }, true).value();
  }
  std::optional<Poses> pack_generation(const Generation &g, gpu::Executor &executor,
                                       const std::function<bool(gpu::Progress)> &progress, bool seed, gpu::Chunks *pending = nullptr) {
    auto k = g.tick.k;
    if (k < 0 || (!seed && k && (!g.knot_h || !(*g.knot_h >= 0 && *g.knot_h <= demand.h))))
      invalid("Missing or insufficient knot resolution");
    uint32_t index = k % slots.size();
    auto &slot = slots[index];
    if (slot.live) invalid("Retire previous readers before overwriting a ring slot");
    if (device.completed() < slot.fence) device.wait(slot.fence);
    for (auto &t : tables)
      if (!g.tables.count(t.name)) invalid("Missing " + t.name);
    auto &original=g.tables.at("pieces");
    std::optional<Table> augmented;
    auto it=g.tables.find("impact.poses");
    if (it!=g.tables.end() && it->second.count()) {
      auto &poses=it->second;
      uint32_t base=original.count();
      if (uint64_t(base)+poses.count()>demand.pieces) invalid("Shard pose capacity exceeded");
      auto schema=tables.front();
      schema.capacity=base+poses.count();
      augmented.emplace(schema);
      auto &all=*augmented;
      all.resize(schema.capacity);
      for (auto &c:schema.columns) {
        auto dst=static_cast<std::byte*>(all.data(all.index(c.name)));
        std::memset(dst,0,c.stride()*all.count());
        if (c.name!="jump" || std::any_of(original.schema().columns.begin(),original.schema().columns.end(),
                 [](auto &v){return v.name=="jump";}))
          std::memcpy(dst,original.data(original.index(c.name)),base*c.stride());
        if (c.name=="id" || c.name=="P" || c.name=="orient" ||
            ((c.name=="v" || c.name=="w") && poses.has(c.name)))
          std::memcpy(dst+base*c.stride(),poses.data(poses.index(c.name)),poses.count()*c.stride());
      }
      std::fill_n(all.get<float>("scale",3)+3ull*base,3ull*poses.count(),1.f);
      std::fill_n(all.get<uint32_t>("flags")+base,poses.count(),alive);
    }
    const Table &pieces=augmented?*augmented:original;
    auto &knots=g.tables.at("knots");
    auto &events = g.tables.at("events"), &sites = g.tables.at("event_sites");
    auto first = events.get<uint32_t>("site_first"), count = events.get<uint32_t>("site_count");
    uint32_t cursor = 0;
    for (uint32_t i = 0; i < events.count(); ++i) {
      if (first[i] != cursor || count[i] > sites.count() - cursor) invalid("Invalid event range");
      cursor += count[i];
    }
    if (cursor != sites.count()) invalid("Unreferenced event sites");
    if ((demand.events || demand.sites) && (events.count() > demand.events || sites.count() > demand.sites))
      invalid("Pose capacity exceeded");
    auto ids = pieces.get<Id>("id"), kid = knots.get<Id>("id");
    auto p = pieces.get<float>("P",3), q = pieces.get<float>("orient",4);
    auto kp = knots.get<float>("P",3), kq = knots.get<float>("orient",4), f = knots.get<float>("frac");
    auto flags = pieces.get<uint32_t>("flags");
    std::vector<uint32_t> order, keep;
    std::vector<Id> inactive;
    order.reserve(demand.pieces);
    keep.reserve(demand.knots);
    for (uint32_t r = 0; r < pieces.count(); ++r) {
      if (!(flags[r] & alive)) {
        inactive.push_back(ids[r]);
        continue;
      }
      if (order.size() == demand.pieces) invalid("Piece capacity exceeded");
      order.push_back(r);
    }
    std::sort(inactive.begin(),inactive.end());
    std::sort(order.begin(), order.end(), [&](auto a, auto b) { return ids[a] < ids[b]; });
    uint32_t prev = (index + slots.size() - 1) % slots.size();
    if (!seed && k && slots[prev].tick != k-1)
      invalid("Missing start poses");
    // Rigid keeps retired rows in the ledger and can still publish their substeps.
    uint32_t j = 0, previous = 0;
    auto skip_inactive = [&] {
      while (j < knots.count() && std::binary_search(inactive.begin(),inactive.end(),kid[j])) ++j;
    };
    std::vector<uint32_t> births;
    for (uint32_t a=1; a<knots.count(); ++a)
      if (kid[a]<kid[a-1]) invalid("Unordered knots");
    for (uint32_t i = 0; i < order.size(); ++i) {
      auto r = order[i];
      if (!ids[r] || (i && ids[order[i-1]] == ids[r])) invalid("Invalid piece id");
      for (size_t a = 0; a < 3; ++a)
        if (!std::isfinite(p[3ull*r+a])) invalid("Invalid position");
      if (seed || !k) {
        angle(q+4ull*r, q+4ull*r);
        continue;
      }
      skip_inactive();
      auto old = [&](const char *name) { return row(source(path(prev, "pieces", name)), previous); };
      Id id = ids[r];
      while (previous < slots[prev].pieces) {
        Id prior;
        std::memcpy(&prior, old("id"), sizeof(prior));
        if (prior >= id) {
          if (prior != id) births.push_back(i);
          break;
        }
        ++previous;
      }
      if (previous == slots[prev].pieces) births.push_back(i);
      if (!births.empty() && births.back() == i) {
        angle(q+4ull*r,q+4ull*r);
        while (j < knots.count() && kid[j] == id) ++j;
        continue;
      }
      float start[3], rotation[4];
      std::memcpy(start, old("P"), sizeof(start));
      std::memcpy(rotation, old("orient"), sizeof(rotation));
      const float *last = rotation;
      double turn = 0;
      bool bent = false;
      auto begin = j;
      for (; j < knots.count() && kid[j] == id; ++j) {
        if (!(f[j] > (j == begin ? 0 : f[j-1]) && f[j] < 1)) invalid("Invalid knot fraction");
        double error = 0;
        for (size_t a = 0; a < 3; ++a) {
          double d = kp[3ull*j+a] - (start[a] + double(f[j])*(double(p[3ull*r+a])-start[a]));
          error += d*d;
        }
        if (!std::isfinite(error)) invalid("Invalid knot position");
        bent |= error > double(demand.h)*demand.h/16;
        turn += angle(last, kq+4ull*j);
        last = kq+4ull*j;
      }
      turn += angle(last, q+4ull*r);
      if (bent || turn > 0.2617993877991494) {
        if (j-begin > demand.knots - keep.size()) invalid("Knot capacity exceeded");
        for (auto a = begin; a < j; ++a) keep.push_back(a);
      }
    }
    skip_inactive();
    if (j != knots.count()) invalid("Unmatched or unordered knots");
    std::optional<Table> trajectories;
    if (auto it=g.tables.find("impact.motion"); !seed && it!=g.tables.end() && it->second.count()) {
      auto &motion=it->second;
      std::set<Id> moving;
      auto mids=motion.get<Id>("id");
      for (uint32_t i=0;i<motion.count();++i) moving.insert(mids[i]);
      keep.erase(std::remove_if(keep.begin(),keep.end(),[&](auto i){return moving.count(kid[i]);}),keep.end());
      if (motion.count()>demand.knots-keep.size()) invalid("Shard knot capacity exceeded");
      auto decl=tables[1];
      decl.capacity=uint32_t(keep.size())+motion.count();
      trajectories.emplace(decl);
      auto &all=*trajectories;
      all.resize(decl.capacity);
      for (auto &c:decl.columns) {
        auto dst=static_cast<std::byte*>(all.data(all.index(c.name)));
        auto src=static_cast<const std::byte*>(knots.data(knots.index(c.name)));
        for (auto i:keep) {
          std::memcpy(dst,src+c.stride()*i,c.stride());
          dst+=c.stride();
        }
        auto bytes=c.stride()*motion.count();
        if ((c.name=="v" || c.name=="w") && !motion.has(c.name)) std::memset(dst,0,bytes);
        else std::memcpy(dst,motion.data(motion.index(c.name)),bytes);
      }
      auto id=all.get<Id>("id");
      auto time=all.get<float>("frac");
      keep.resize(decl.capacity);
      for (uint32_t i=0;i<keep.size();++i) {
        if (!id[i] || !(time[i]>=0 && time[i]<=1)) invalid("Invalid shard path");
        keep[i]=i;
      }
      std::sort(keep.begin(),keep.end(),[&](auto a,auto b) {
        return std::tie(id[a],time[a])<std::tie(id[b],time[b]);
      });
      for (size_t i=1;i<keep.size();++i) {
        auto a=keep[i-1],b=keep[i];
        if (id[a]==id[b] && time[a]==time[b]) invalid("Repeated shard sample");
      }
    }
    gpu::Chunks chunks;
    auto pack = [&](const TableDecl &t, const std::vector<uint32_t> *rows) {
      auto &input = t.name=="pieces"?pieces:t.name=="knots" && trajectories?*trajectories:g.tables.at(t.name);
      Batch out{rows ? uint32_t(rows->size()) : input.count(), {}};
      for (auto &c : t.columns) {
        auto key = path(index,t.name,c.name);
        auto &src = source(key); const auto &dst = views.at(key);
        auto stride = c.stride();
        const std::byte *data = nullptr;
        if (c.name != "jump" || std::any_of(input.schema().columns.begin(),input.schema().columns.end(),
                                           [](auto &d){return d.name=="jump";})) {
          auto col = input.index(c.name);
          auto &decl = input.schema().columns[col];
          if (decl.type != c.type || decl.lanes != c.lanes) invalid("Invalid " + key);
          data = static_cast<const std::byte *>(input.data(col));
        }
        for (uint32_t i = 0; i < out.count; ++i) {
          if (c.name=="jump" && std::binary_search(births.begin(),births.end(),i)) {
            uint32_t jump = 1;
            std::memcpy(row(src,i), &jump, stride);
          } else if (data) std::memcpy(row(src,i),data + stride*(rows ? rows->at(i) : i),stride);
          else {
            uint32_t jump = k && g.tick.dt.str() == "0";
            std::memcpy(row(src,i), &jump, stride);
          }
        }
        if (!device.limits().unified) {
          uint64_t left = stride*out.count;
          for (size_t page = 0; left; ++page) {
            auto a = src.pages.at(page), b = dst.pages.at(page);
            uint64_t bytes = std::min(left,a.bytes);
            left -= bytes;
            while (bytes) {
              auto n = uint32_t(std::min<uint64_t>(bytes, 4u<<20));
              a.bytes = b.bytes = n;
              chunks.push_back({"ring.copy", n, {gpu::Copy{a,b}}});
              a.offset += n;
              b.offset += n;
              bytes -= n;
            }
          }
        }
        out.columns.emplace(c.name,dst);
      }
      return out;
    };
    Poses out{k,pack(tables[0],&order),pack(tables[1],&keep),{},{},0};
    if (demand.events || demand.sites) {
      out.events = pack(tables[2],nullptr);
      out.event_sites = pack(tables[3],nullptr);
    }
    if (!chunks.empty()) {
      chunks.back().commands.push_back(gpu::Barrier{});
      if (pending) *pending = std::move(chunks);
      else {
        auto receipt = executor.run(chunks,0,0,progress);
        slot.fence = receipt.signal;
        if (receipt.cancelled) return std::nullopt;
        out.ready = receipt.signal;
      }
    }
    slot = {k,true,out.ready,out.pieces.count};
    return out;
  }
};
}
std::vector<core::TableDecl> pose_schema(PoseDemand d) { return schema(d); }
gpu::Plan pose_plan(PoseDemand d, uint32_t depth, const gpu::Limits &limits) {
  if (!(d.h > 0 && std::isfinite(d.h)) || depth < 2) invalid("Invalid pose spacing or depth");
  gpu::Plan plan;
  auto tables = schema(d);
  for (uint32_t slot = 0; slot < depth; ++slot)
    for (auto &t : tables)
      for (auto &c : t.columns) {
        gpu::Array a{path(slot,t.name,c.name),t.capacity,uint32_t(c.stride())};
        layout(a,limits,0);
        if (!limits.unified) {
          plan.push_back(a);
          a.name += "/upload";
        }
        a.memory = gpu::Memory::upload;
        plan.push_back(a);
      }
  return plan;
}
std::unique_ptr<PoseRing> pose_ring(PoseDemand d, uint32_t depth, gpu::Device &device, const gpu::Views &v) {
  return std::make_unique<Ring>(d,depth,device,v);
}
} // namespace physika::world
