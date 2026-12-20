// SPDX-License-Identifier: MIT OR Apache-2.0
#include "backend.h"
#include "frame_storage.h"
#include <atomic>
#include <future>
#include <chrono>
#include <thread>
namespace physika::gpu {
uint64_t Backend::padded(Allocation a) const {
  if (!a.bytes || a.bytes > caps.binding_bytes ||
      (a.usage & ~(VS_STORAGE | VS_VERTEX | VS_INDEX | VS_TRANSFER_SRC)) ||
      (a.memory != Memory::device && a.memory != Memory::readback && a.memory != Memory::upload))
    fail("Invalid buffer allocation", "gpu.buffer");
  return (a.bytes + 3) & ~3ull;
}
void Backend::warm_group(const std::vector<Kernel>& kernels) {
  // Validate the complete declaration before launching any driver work.
  // Artifacts are borrowed until every worker has joined, even on error.
  std::map<std::string, Layout> pending;
  std::vector<const Kernel*> jobs;
  for (auto& k : kernels) {
    if (k.entry.empty() || k.entry.find('\0') != std::string::npos || !k.code.data || !k.code.size ||
        k.bindings > caps.bindings || std::find(k.threads.begin(), k.threads.end(), 0) != k.threads.end())
      fail("Invalid kernel", k.entry);
    Layout l{k.threads, k.bindings, core::hash(k.code)};
    auto it = layouts.find(k.entry);
    if (it == layouts.end()) {
      auto [pos, added] = pending.emplace(k.entry, l);
      if (added) {
        jobs.push_back(&k);
        continue;
      }
      it = pos;
    }
    auto& old = it->second;
    if (old.threads != l.threads || old.count != l.count || old.hash != l.hash)
      fail("Conflicting kernel", k.entry);
  }
  if (jobs.empty()) return;
  // Start large programs first. Bound simultaneous driver scratch usage.
  std::sort(jobs.begin(), jobs.end(), [](auto a, auto b) { return a->code.size > b->code.size; });
  std::atomic<size_t> next{0};
  auto work = [&] {
    for (size_t i; (i = next++) < jobs.size();) {
      auto& k = *jobs[i];
      auto layout = pending.at(k.entry);
      compile(k, layout.hash);
      std::lock_guard lock(pipeline_mutex);
      layouts.emplace(k.entry, layout);
    }
  };
  std::vector<std::future<void>> workers;
  auto count = std::min<size_t>({jobs.size(), 4, std::thread::hardware_concurrency()});
  // Permit deferred execution when the runtime cannot start another thread.
  for (size_t i = 1; i < count; ++i) workers.push_back(std::async(work));
  work();
  for (auto& task : workers) task.get();
}
void Backend::validate(const Chunk& chunk) const {
  if (chunk.kind.empty() || !chunk.units || chunk.commands.empty() ||
      chunk.commands.size() > command_limit)
    fail("Expected a bounded chunk", chunk.kind);
  auto check = [&](Page p, bool copy) {
    auto it = sizes.find(p.buffer);
    if (it == sizes.end() || !p.bytes || p.offset % (copy ? 4 : caps.alignment) ||
        p.offset >= it->second || p.bytes > (copy ? ((it->second + 3) & ~3ull) : it->second) - p.offset)
      fail("Invalid buffer range", chunk.kind);
  };
  // A chunk has one u32 work domain. Check products and sums before
  // multiplying, even when every axis separately fits the hardware.
  uint64_t invocations = 0, transfers = 0;
  for (auto& c : chunk.commands) {
    if (auto d = std::get_if<Dispatch>(&c)) {
      auto it = layouts.find(d->entry);
      if (it == layouts.end() || it->second.count != d->bindings.size())
        fail("Unknown entry or wrong binding count", d->entry);
      uint64_t work = 1;
      for (int i = 0; i < 3; i++) {
        auto extent = uint64_t(d->groups[i]) * it->second.threads[i];
        if (!extent || d->groups[i] > caps.groups[i] || extent > (UINT32_MAX - invocations) / work)
          fail("Invalid dispatch extent; split the chunk", d->entry);
        work *= extent;
      }
      invocations += work;
      for (auto p : d->bindings) check(p, false);
    } else if (auto x = std::get_if<Copy>(&c)) {
      auto a = x->src, b = x->dst;
      check(a, true);
      check(b, true);
      transfers += a.bytes;
      if (transfers > UINT32_MAX || a.bytes != b.bytes || a.bytes % 4 ||
          (a.buffer == b.buffer && a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes))
        fail("Invalid transfer", chunk.kind);
    }
  }
}
void Backend::wait(Value v) {
  if (v > last) fail("Unsubmitted timeline value");
  retire(v);
}
void Backend::retire(Value through) try {
  while (retired < through) {
    auto signal = retired + 1;
    sync(signal);
    auto count = counts[signal % in_flight];
    for (size_t i = 0; i < count; i++) {
      auto& s = samples[samples.size() - pending + i];
      s.nanoseconds = elapsed(i);
      auto& estimate = estimates[s.kind];
      double rate = double(s.nanoseconds) / s.units;
      // Empty spatial ranges can outnumber occupied ones by hundreds.
      // Age a peak by GPU time spent on this kind, not by sample count,
      // so a cheap tail cannot erase it before the next dense region.
      double weight = std::min(.125, s.nanoseconds / budget_ns);
      estimate = std::max(rate, estimate + weight * (rate - estimate));
    }
    pending -= count;
    retired = signal;
  }
} catch (...) {
  // A timing failure in the oldest slot must not expose live buffers
  // when the caller unwinds without receiving the newest receipt.
  drain();
  throw;
}
std::vector<Timing> Backend::collect() {
  if (pending) retire(std::min(last, completed()));
  std::vector<Timing> result;
  if (!pending)
    result.swap(samples);
  else {
    auto end = samples.end() - pending;
    result.assign(samples.begin(), end);
    samples.erase(samples.begin(), end);
  }
  return result;
}
double Backend::predicted_ns(const Chunk& chunk) const {
  auto it = estimates.find(chunk.kind);
  return it == estimates.end() ? -1 : it->second * chunk.units;
}
Receipt Backend::run(const Chunks& chunks, Value ready, Value host,
                     const std::function<bool(Progress)>& progress) {
  if (ready > last || (host && !host_event) || chunks.size() > UINT64_MAX - last)
    fail("Invalid timeline dependency");
  for (auto& c : chunks) validate(c);
  Receipt r{ready, 0, false};
  while (r.submitted < chunks.size()) {
    // Encode while the preceding submission executes. Drain the oldest
    // slot before resetting its command pool, descriptors or timestamps.
    if (last - retired == in_flight) retire(retired + 1);
    auto start = r.submitted;
    double ns = 0;
    size_t commands = 0;
    while (r.submitted < chunks.size() && r.submitted - start < batch_limit) {
      auto& c = chunks[r.submitted];
      double cost = predicted_ns(c);
      bool cold = cost < 0;
      // Barriers require no descriptor set. Keep a separate bound on
      // the number of chunks (and therefore timestamp pairs).
      commands += std::count_if(c.commands.begin(), c.commands.end(), [](const Command& cmd) {
        return !std::holds_alternative<Barrier>(cmd);
      });
      if (r.submitted > start && (cold || ns + cost > budget_ns * budget_scale || commands > command_limit)) break;
      ns += cost;
      ++r.submitted;
      if (cold) break;
    }
    size_t count = r.submitted - start;
    auto old = samples.size();
    try {
      for (size_t i = start; i < r.submitted; i++)
        samples.push_back({chunks[i].kind, chunks[i].units, 0});
      submit(&chunks[start], count, std::max(ready, last), start ? 0 : host, last + 1);
    } catch (...) {
      samples.resize(old);
      retire(last);
      throw;
    }
    pending += count;
    counts[(last + 1) % in_flight] = count;
    r.signal = ++last;
    try {
      r.cancelled = progress && !progress({r.submitted, chunks.size(), last});
    } catch (...) {
      retire(last);
      throw;
    }
    if (r.cancelled) {
      retire(last);
      break;
    }
  }
  return r;
}

bool BusyRetry::wait(std::string_view code) {
  if (code != "gpu.busy" || attempts >= 2) return false;
  std::this_thread::sleep_for(std::chrono::milliseconds(50 << attempts++));
  return true;
}

void Session::join() {
  if (!preparing.valid()) return;
  try {
    native = preparing.get();
  } catch (...) {
    // Probe and compile failures are advisory. Let a real request
    // diagnose its own module with a fresh device.
  }
}

std::shared_ptr<Device> acquire(Session *session) {
  if (!session) return open();
  if (!session->pool) {
    session->join();
    if (!session->native) session->native = open();
    auto &d = *session->native;
    static_cast<Backend &>(d).budget_scale = session->budget_scale;
    session->pool = std::make_shared<FrameStorage>(d, std::min<uint64_t>(128ull << 20, d.limits().budget / 16));
  }
  return session->pool;
}

void Session::finish() {
  budget_scale = 1;
  if (!pool) return;
  static_cast<Backend &>(*native).budget_scale = 1;
  // All world owners are gone. Retire the last submission before recycling
  // any pages, keeping the device timeline monotonic across requests.
  native->wait(static_cast<Backend &>(*native).last);
  native->executor().collect();
  pool->begin_frame();
}
}  // namespace physika::gpu
