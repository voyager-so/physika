// SPDX-License-Identifier: MIT OR Apache-2.0
#include "backend.h"
#import <Metal/Metal.h>
#include <gethostuuid.h>
#include <sys/sysctl.h>

namespace physika::gpu {
namespace {
struct MetalBuffer : Storage {
  id<MTLBuffer> buffer;
  MetalBuffer(Backend& b, id<MTLBuffer> buf, uint64_t bytes) : Storage(b), buffer(buf) {
    if (!buf) fail("Metal allocation failed", "gpu.buffer", "gpu.budget");
    publish((uint64_t)(__bridge void*)buf, bytes);
  }
  void* mapped() override {
    return buffer.storageMode == MTLStorageModeShared ? buffer.contents : nullptr;
  }
};
MTLSize size(Extent e) { return MTLSizeMake(e[0], e[1], e[2]); }
id<MTLBuffer> native(Page p) { return (__bridge id<MTLBuffer>)(void*)p.buffer; }
struct Metal : Backend {
  id<MTLDevice> dev;
  id<MTLCommandQueue> queue;
  id<MTLSharedEvent> event, host;
  struct Batch {
    id<MTLCounterSampleBuffer> counters;
    id<MTLCommandBuffer> active;
    MTLTimestamp cpu, gpu;
    size_t count;
    double prefix_seconds;
  };
  std::array<Batch, in_flight> batches{};
  std::array<Value, in_flight> finished{};
  struct Pipeline {
    id<MTLComputePipelineState> state;
    MTLSize threads;
  };
  std::map<std::string, Pipeline> pipelines;
  std::array<uint64_t, batch_limit> times{};

  explicit Metal(const vs_device* h) {
    if (h &&
        (h->api != 2 || !h->device || h->get_proc_addr || h->queue || h->instance || h->physical_device))
      fail("Invalid Metal host");
    dev = h ? (__bridge id<MTLDevice>)h->device : MTLCreateSystemDefaultDevice();
    if (!dev) fail("No Metal device", "gpu.device", "gpu.absent");
    if (h && ![dev conformsToProtocol:@protocol(MTLDevice)]) fail("Invalid Metal device");
    if (h && h->host_timeline) {
      host = (__bridge id<MTLSharedEvent>)h->host_timeline;
      if (![host conformsToProtocol:@protocol(MTLSharedEvent)]) fail("Foreign host event");
      host_event = true;
    }
    // Target two 60 Hz display intervals. Smaller slices can serialize
    // independent groups without reducing the longest GPU interval.
    budget_ns = 33000000;
    queue = [dev newCommandQueue];
    event = [dev newSharedEvent];
    auto desc = [MTLCounterSampleBufferDescriptor new];
    for (id<MTLCounterSet> set in dev.counterSets)
      if ([set.name isEqual:MTLCommonCounterSetTimestamp]) desc.counterSet = set;
    desc.storageMode = MTLStorageModeShared;
    desc.sampleCount = batch_limit * 2;
    if (!desc.counterSet || ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
      fail("Metal stage timestamps required");
    for (auto& batch : batches) {
      batch.counters = [dev newCounterSampleBufferWithDescriptor:desc error:nil];
      if (!queue || !event || !batch.counters) fail("Metal queue or counters unavailable");
    }
    // Supported Macs have one integrated Apple GPU. Its I/O registry entry
    // can change on reboot. Use the host and the non-localized OS build.
    uuid_t host_id;
    const timespec timeout{1,0};
    char build[128]{};
    size_t length = sizeof build;
    if (gethostuuid(host_id, &timeout) || sysctlbyname("kern.osversion", build, &length, nullptr, 0))
      fail("Cannot identify the Metal checkpoint environment");
    caps = {std::min<uint64_t>(UINT32_MAX, dev.maxBufferLength),
            256,
            dev.recommendedMaxWorkingSetSize,
            31,
            {UINT32_MAX, UINT32_MAX, UINT32_MAX},
            bool(dev.hasUnifiedMemory),
            dev.name.UTF8String,
            build,
            "metal/" + core::hex(core::hash({host_id, sizeof host_id}))};
  }
  void drain() noexcept override {
    for (auto& batch : batches) [batch.active waitUntilCompleted];
  }
  ~Metal() { drain(); }
  vs_device borrow() const override {
    return {2, nullptr, nullptr, (__bridge void*)dev, nullptr, nullptr, 0, timeline()};
  }
  void* timeline() const override { return (__bridge void*)event; }
  static void check(id<MTLCommandBuffer> cb) {
    if (cb.status != MTLCommandBufferStatusError) return;
    NSError* error = cb.error;
    NSString* message = error.localizedDescription;
    // The driver's callback code is embedded in the description. It is
    // not an MTLCommandBufferError enum value.
    if ([message containsString:@"kIOGPUCommandBufferCallbackErrorImpactingInteractivity"] ||
        [message containsString:@"Impacting Interactivity"])
      throw core::Error("gpu.busy", "The GPU is busy with other work.",
                        "Close other GPU apps or pause rendering, then retry the bake.", "gpu.submit");
    fail(message.UTF8String ?: "Metal command failed", "gpu.submit", "gpu.driver");
  }
  Value completed() const override {
    for (auto& batch : batches) check(batch.active);
    return event.signaledValue;
  }
  void wait_host(Value v) override {
    if (v && !host) fail("Missing host timeline");
    while (v && ![host waitUntilSignaledValue:v timeoutMS:1000]) {
    }
  }
  void sync(Value v) override {
    auto& [counters, active, cpu, gpu, count, prefix_seconds] = batches[v % in_flight];
    if (active) {
      [active waitUntilCompleted];
      if (completed() < v) fail("Missing Metal signal");
      // A split chunk owns the whole submission. Its first and last
      // counters span CPU waits and other queues, so sum GPU intervals.
      if (prefix_seconds > 0) {
        times[0] = uint64_t((prefix_seconds + (active.GPUEndTime - active.GPUStartTime)) * 1e9);
        active = nil;
        return;
      }
      MTLTimestamp c, g;
      [dev sampleTimestamps:&c gpuTimestamp:&g];
      // Metal returns the CPU sample in nanoseconds on Apple silicon.
      // Applying the mach_absolute_time scale again inflates all estimates.
      if (g <= gpu || c <= cpu) fail("Invalid timestamp calibration");
      double ns = double(c - cpu) / (g - gpu);
      @autoreleasepool {
        NSData* data = [counters resolveCounterRange:NSMakeRange(0, count * 2)];
        if (data.length != count * 2 * sizeof(MTLCounterResultTimestamp)) fail("Missing Metal counters");
        auto t = (const MTLCounterResultTimestamp*)data.bytes;
        for (size_t i = 0; i < count; i++) {
          auto a = t[2 * i].timestamp, b = t[2 * i + 1].timestamp;
          if (b < a || b == MTLCounterErrorValue) fail("Invalid Metal timestamp");
          times[i] = uint64_t((b - a) * ns);
        }
      }
      active = nil;
    }
  }
  uint64_t elapsed(size_t i) override { return times[i]; }
  Cost cost(Allocation a) const override {
    auto bytes = (padded(a) + 16383) & ~16383ull;
    return {a.memory == Memory::device ? 0 : bytes, bytes};
  }
  std::unique_ptr<Buffer> allocate(Allocation a) override {
    return std::make_unique<MetalBuffer>(
        *this,
        [dev newBufferWithLength:padded(a)
                         options:a.memory == Memory::device ? MTLResourceStorageModePrivate
                                                            : MTLResourceStorageModeShared],
        a.bytes);
  }
  void compile(const Kernel& k, core::Hash) override {
    @autoreleasepool {
      auto data = dispatch_data_create(k.code.data, k.code.size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
      NSError* err = nil;
      auto lib = [dev newLibraryWithData:data error:&err];
      if (!lib) fail(err.localizedDescription.UTF8String, k.entry);
      auto fn = [lib newFunctionWithName:[NSString stringWithUTF8String:k.entry.c_str()]];
      if (!fn) fail("Missing Metal entry", k.entry);
      auto p = [dev newComputePipelineStateWithFunction:fn error:&err];
      if (!p) fail(err.localizedDescription.UTF8String, k.entry);
      auto t = size(k.threads), m = dev.maxThreadsPerThreadgroup;
      if (t.width > m.width || t.height > m.height || t.depth > m.depth ||
          t.width * t.height * t.depth > p.maxTotalThreadsPerThreadgroup)
        fail("Invalid threadgroup", k.entry);
      std::lock_guard lock(pipeline_mutex);
      pipelines.emplace(k.entry, Pipeline{p, t});
    }
  }
  void submit(const Chunk* chunks, size_t n, Value, Value host_wait, Value signal) override {
    @autoreleasepool {
      auto& batch = batches[signal % in_flight];
      auto cb = [queue commandBuffer];
      if (!cb) fail("Metal command allocation failed");
      // All engine signals originate on this serial, tracked queue. A
      // self-wait could strand the successor if its predecessor fails.
      // Only the external host can be a different producer.
      if (host_wait) [cb encodeWaitForEvent:host value:host_wait];
      batch.prefix_seconds = 0;
      [dev sampleTimestamps:&batch.cpu gpuTimestamp:&batch.gpu];
      for (size_t i = 0; i < n; i++) {
        auto& commands = chunks[i].commands;
        // Serial compute dispatches see prior writes. Only transfers and
        // chunk timestamp boundaries require a new encoder.
        size_t first = 0, end = commands.size();
        while (first + 1 < end && std::holds_alternative<Barrier>(commands[first])) first++;
        while (end > first + 1 && std::holds_alternative<Barrier>(commands[end - 1])) end--;
        // An oversized chunk is submitted alone by the executor. Preserve
        // one timing pair and receipt across its serial dispatches. Wait
        // for each prefix so a failed write cannot signal the final fence.
        size_t limit = end;
        double fraction = 1;
        if (n == 1) {
          double ns = predicted_ns(chunks[i]) / budget_scale;
          size_t work = std::count_if(commands.begin(), commands.end(), [](const Command& c) {
            return !std::holds_alternative<Barrier>(c);
          });
          if (ns < 0) {
            fraction = budget_scale;
            limit = fraction < 1 ? 1 : 64;
          } else if (work && ns > budget_ns) {
            double fit = work * budget_ns / ns;
            limit = std::max<size_t>(1, fit);
            fraction = std::min(1., fit);
          }
        }
        size_t left = limit, base = 0;
        for (size_t j = first; j < end;) {
          if (end > first + 1 && std::holds_alternative<Barrier>(commands[j])) {
            ++j;
            continue;
          }
          if (!left) {
            [cb commit];
            [cb waitUntilCompleted];
            check(cb);
            batch.prefix_seconds += cb.GPUEndTime - cb.GPUStartTime;
            cb = [queue commandBuffer];
            if (!cb) fail("Metal command allocation failed");
            left = limit;
          }
          --left;
          auto start = j;
          auto attach = [&](auto a) {
            if (start == first || j + 1 == end) {
              a.sampleBuffer = batch.counters;
              a.startOfEncoderSampleIndex = start == first ? 2 * i : MTLCounterDontSample;
              a.endOfEncoderSampleIndex = j + 1 == end ? 2 * i + 1 : MTLCounterDontSample;
            }
          };
          if (std::holds_alternative<Dispatch>(commands[j])) {
            while (j + 1 < end && !std::holds_alternative<Copy>(commands[j + 1])) {
              if (std::holds_alternative<Dispatch>(commands[j + 1])) {
                if (!left) break;
                --left;
              }
              ++j;
            }
            auto desc = [MTLComputePassDescriptor computePassDescriptor];
            desc.dispatchType = MTLDispatchTypeSerial;
            attach(desc.sampleBufferAttachments[0]);
            auto enc = [cb computeCommandEncoderWithDescriptor:desc];
            if (!enc) fail("Metal compute encoder unavailable");
            const Dispatch* previous = nullptr;
            for (size_t k = start; k <= j; ++k) {
              auto d = std::get_if<Dispatch>(&commands[k]);
              if (!d) continue;
              auto& p = pipelines.at(d->entry);
              if (!previous || previous->entry != d->entry) [enc setComputePipelineState:p.state];
              for (size_t index = 0; index < d->bindings.size(); ++index) {
                auto b = d->bindings[index];
                if (previous && index < previous->bindings.size() &&
                    previous->bindings[index].buffer == b.buffer) {
                  if (previous->bindings[index].offset != b.offset)
                    [enc setBufferOffset:b.offset atIndex:index];
                } else {
                  [enc setBuffer:native(b) offset:b.offset atIndex:index];
                }
              }
              // Below one dispatch per budget the encoder holds just
              // this command. Continue at the next whole threadgroup.
              auto groups = d->groups;
              if (fraction < 1) {
                auto axis = std::max_element(groups.begin(), groups.end()) - groups.begin();
                size_t total = groups[axis];
                groups[axis] = std::min(total - base, std::max<size_t>(1, total * fraction));
                Extent origin{};
                origin[axis] = uint32_t(base);
                [enc setStageInRegion:MTLRegionMake3D(
                    origin[0] * p.threads.width, origin[1] * p.threads.height, origin[2] * p.threads.depth,
                    groups[0] * p.threads.width, groups[1] * p.threads.height, groups[2] * p.threads.depth)];
                base += groups[axis];
                if (base == total) base = 0;
              }
              [enc dispatchThreadgroups:size(groups) threadsPerThreadgroup:p.threads];
              previous = d;
            }
            [enc endEncoding];
          } else if (auto x = std::get_if<Copy>(&commands[j]); x || end == first + 1) {
            auto desc = [MTLBlitPassDescriptor blitPassDescriptor];
            attach(desc.sampleBufferAttachments[0]);
            auto enc = [cb blitCommandEncoderWithDescriptor:desc];
            if (!enc) fail("Metal blit encoder unavailable");
            if (x)
              [enc copyFromBuffer:native(x->src)
                       sourceOffset:x->src.offset
                           toBuffer:native(x->dst)
                  destinationOffset:x->dst.offset
                               size:x->src.bytes];
            [enc endEncoding];
          }
          j = base ? start : j + 1;
        }
      }
      // A failed predecessor must leave a permanent gap in the public
      // timeline. Completion handlers may arrive out of order. The slot
      // stays alive until waitUntilCompleted has drained its handler.
      [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted) return;
        @synchronized (event) {
          finished[signal % in_flight] = signal;
          auto value = event.signaledValue;
          while (value != UINT64_MAX && finished[(value + 1) % in_flight] == value + 1)
            ++value;
          if (value > event.signaledValue) event.signaledValue = value;
        }
      }];
      batch.count = n;
      batch.active = cb;
      [cb commit];
    }
  }
};
}  // namespace
std::unique_ptr<Device> open(const vs_device* host) {
  @autoreleasepool {
    return std::make_unique<Metal>(host);
  }
}
}  // namespace physika::gpu
