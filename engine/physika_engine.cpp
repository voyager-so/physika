// SPDX-License-Identifier: MIT OR Apache-2.0
#include "capi/cli.h"
#include "solvers/cloth/solve.h"
#include "solvers/liquid/module.h"
#ifdef __APPLE__
#include <IOKit/ps/IOPowerSources.h>
#include <IOKit/ps/IOPSKeys.h>
#include <dlfcn.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#undef nil
#endif
#include "export/sequence.h"
#include "core/vsim/blocks.h"
#include <algorithm>
#include <atomic>
#include <bitset>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <csignal>
#include <condition_variable>
#include <future>
#include <mutex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <thread>
#ifdef _WIN32
#include "capi/windows_output.h"
#include <psapi.h>
#include <io.h>
#include <fcntl.h>
#else
#include <poll.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/resource.h>
#endif
#ifdef __linux__
#include <cerrno>
#include <sched.h>
#endif

namespace physika::fracture { int cut(); int surface(); }
namespace fs = std::filesystem;
using Path = fs::path;
using namespace physika;
using namespace physika::core;
using namespace physika::cli;
using Timer = std::chrono::steady_clock;
static_assert(std::atomic<bool>::is_always_lock_free);
static std::ostream *diagnostic_stream = &std::cerr;
static std::atomic<bool> cancelled{false};

#ifndef _WIN32
// Poll at each buffer refill, including in the middle of a float. A bounded
// wait also observes signals delivered to another thread before poll starts.
// This is the sole reader of the host pipe, including the live export path.
class HostBuffer : public std::streambuf {
  char bytes[8192];
  int timeout;
 public:
  explicit HostBuffer(bool worker) : timeout(worker ? -1 : 50) {}
 private:
  int_type underflow() override {
    pollfd input{STDIN_FILENO, POLLIN, 0};
    while (!cancelled) {
      int ready = poll(&input, 1, timeout);
      if (!ready) continue;
      if (ready < 0 || cancelled) break;
      auto count = ::read(input.fd, bytes, sizeof bytes);
      if (count <= 0) break;
      setg(bytes, bytes, bytes + count);
      return traits_type::to_int_type(*gptr());
    }
    return traits_type::eof();
  }
};
#endif

static uint64_t peak_bytes() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS memory{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof memory)) return memory.PeakWorkingSetSize;
#else
  rusage usage{};
  if (!getrusage(RUSAGE_SELF, &usage)) {
#ifdef __APPLE__
    return usage.ru_maxrss;
#else
    return uint64_t(usage.ru_maxrss) * 1024;
#endif
  }
#endif
  return 0;
}

static std::string read_text(const Path &path) {
  if (!fs::is_regular_file(path)) throw Error("vsim.io", "Missing input", "Provide a complete scene", path.u8string());
  std::ifstream f(path, std::ios::binary);
  f.exceptions(std::ios::failbit | std::ios::badbit);
  std::string text(fs::file_size(path), '\0');
  f.read(text.data(), text.size());
  return text;
}

static void publish_text(const Path &path, const std::string &text) {
  auto tmp = path;
  tmp += ".tmp";
  std::ofstream f(tmp, std::ios::binary);
  f.exceptions(std::ios::failbit | std::ios::badbit);
  f.write(text.data(), text.size());
  f.close();
  fs::rename(tmp, path);
}

static Block block(const vs_ref &ref) {
  Block b{{}, ref.pack, ref.offset, ref.bytes};
  std::copy_n(ref.hash, b.hash.size(), b.hash.begin());
  return b;
}

// One publication in flight. The next solver step can proceed while the
// filesystem commits the preceding pack and index. The producer joins
// before reusing the output, so failures cannot leave holes in the take.
class Publisher {
  std::mutex mutex;
  std::condition_variable ready;
  std::packaged_task<void()> next;
  bool stopping = false;
  std::thread worker;

  void run() {
    for (;;) {
      std::unique_lock lock(mutex);
      ready.wait(lock, [&] { return stopping || next.valid(); });
      if (!next.valid()) return;
      auto task = std::move(next);
      lock.unlock();
      task();
    }
  }
public:
  std::future<void> submit(std::packaged_task<void()> task) {
    if (!worker.joinable()) worker = std::thread([this] { run(); });
    auto result = task.get_future();
    {
      std::lock_guard lock(mutex);
      next = std::move(task);
    }
    ready.notify_one();
    return result;
  }
  ~Publisher() {
    if (!worker.joinable()) return;
    {
      std::lock_guard lock(mutex);
      stopping = true;
    }
    ready.notify_one();
    worker.join();
  }
};

struct Bake {
  std::istream &host;
  Path source;
  int64_t every = 0, resume = -1;
  vsim::Directory output;
  vdb::Sequence volumes;
  struct PendingTick {
    int64_t tick;
    std::string index;
    uint64_t bytes;
  };
  std::optional<PendingTick> pending;
  std::vector<std::byte> prefix;
  std::future<void> committed;
  Publisher publisher;

  int64_t last = -1, end = -1;
  std::vector<std::string> warnings;
  std::exception_ptr failure;
  bool interrupted_field = false;

  Bake(std::istream &input, Path source, Path target) : host(input), source(source), output{target} {}

  void flush_prefix(const std::string &name) {
    if (prefix.empty()) return;
    output.write(Block{{}, name, 0, prefix.size()}, prefix.data());
    prefix.clear();
  }

  // A failed Directory::publish must not look like a sample cancellation.
  template<class F> int attempt(F fn) noexcept {
    try {
      fn();
      return 0;
    } catch (...) {
      failure = std::current_exception();
      return 1;
    }
  }

  static int read(void *ctx, const vs_ref *ref, void *dst) {
    auto &b = *static_cast<Bake *>(ctx);
    return b.attempt([&] {
      auto data = block(*ref);
      if (data.pack == "scene") b.output.read(data, dst);
      else vsim::Directory{b.source}.read(data, dst);
    });
  }

  static int read_output(void *ctx, const vs_ref *ref, void *dst) {
    auto &b = *static_cast<Bake *>(ctx);
    return b.attempt([&] { b.output.read(block(*ref), dst); });
  }

  static int write(void *ctx, const vs_ref *ref, const void *src) {
    auto &b = *static_cast<Bake *>(ctx);
    return b.attempt([&] {
      // The preceding VDB owns the remaining disk allowance during the
      // solver step. Settle it before the next pack starts consuming bytes.
      if (b.pending) {
        b.drain();
        if (ref->bytes > disk_left(*b.volumes.world))
          throw Error("world.disk", "Take exceeds disk budget", "Increase disk budget or reduce tick count");
      }
      // Coalesce the small column writes in the first block. Keep
      // streaming large packs and checkpoints with bounded memory.
      if (b.volumes.grids.empty() && ref->offset == b.prefix.size()
          && ref->bytes < block_size - b.prefix.size()
          && std::string_view(ref->pack).find("checkpoint-") != 0) {
        auto data = static_cast<const std::byte *>(src);
        b.prefix.insert(b.prefix.end(), data, data + ref->bytes);
      } else {
        b.flush_prefix(ref->pack);
        b.output.write(block(*ref), src);
      }
    });
  }

  static int field(void *ctx, const char *request, const float *xyz, size_t n, float *out) {
    auto &b = *static_cast<Bake *>(ctx);
    return b.attempt([&] {
      vsim::Json json(request);
      std::cout << "SAMPLE " << json.root()["tick"].tick() << ' ' << json.root()["index"].count()
                << std::setprecision(9);
      for (size_t i = 0; i < 3*n; ++i) std::cout << ' ' << xyz[i];
      if (!(std::cout << std::endl)) throw Error("cli.pipe", "Cannot send SAMPLE", "Check host connection");
      // A cancelled refill looks like EOF, which can complete a numeric prefix.
      for (size_t i = 0; i < 4*n; ++i)
        if (cancelled || !(b.host >> out[i]) || cancelled || !std::isfinite(out[i])) {
          b.interrupted_field = cancelled;
          throw Error("cli.field", "Invalid host response", "Return four finite values per position");
        }
    });
  }

  void progress(int64_t tick) {
    volumes.unpublished.clear();
    last = tick;
    std::cout << "PROGRESS " << uint64_t(last)+1 << ' ' << uint64_t(end)+1 << std::endl;
  }

  // A visible tick must have all its sidecars. Keep its pack staged while
  // the solver advances, then publish before accepting another snapshot.
  void drain() {
    if (!pending) return;
    auto frame = std::move(*pending);
    pending.reset();
    if (committed.valid()) {
      committed.get();
    } else {
      volumes.finish();
      output.publish(frame.tick, frame.index, frame.bytes);
    }
    progress(frame.tick);
  }

  static int sample(void *ctx, const vs_sample *s) {
    auto &b = *static_cast<Bake *>(ctx);
    return b.attempt([&] {
      b.drain();
      if (b.volumes.grids.empty()) {
        PendingTick frame{s->tick, s->index_json, s->pack_bytes};
        b.committed = b.publisher.submit(std::packaged_task<void()>([&b, frame = std::move(frame)] {
          b.flush_prefix(vsim::pack_name(frame.tick));
          b.output.publish(frame.tick, frame.index, frame.bytes);
        }));
        b.pending = PendingTick{s->tick, {}, 0};
      } else {
        b.volumes.submit(*s);
        b.pending = PendingTick{s->tick, s->index_json, s->pack_bytes};
      }
      for (size_t i = 0; i < s->warning_count; ++i) {
        *diagnostic_stream << "WARNING " << s->warnings[i] << '\n';
        b.warnings.emplace_back(s->warnings[i]);
      }
    });
  }

  void admit(vs_world *w, std::string &manifest, std::string &scene) {
    if (!fs::create_directory(output.path))
      throw Error("cli.exists", "Output already exists", "Choose a fresh take path", output.path.u8string());
    try {
      fs::create_directory(output.path / "packs");
      fs::create_directory(output.path / "ticks");
      // Verify the retained pack, then stream lazy tracks from those same bytes.
      fs::copy_file(source / "packs/scene.pack", output.path / "packs/scene.pack");
      // Live export and the retained scene pack can both consume space
      // on this volume. Measure after both are complete, before admission.
      std::error_code ec;
      auto available = fs::space(output.path, ec).available;
      if (!ec && available != uintmax_t(-1)) {
        if (!available) throw Error("world.disk", "No output space available", "Free space on the target volume");
        budget_output(*w, available);
      }
      vs_error error{};
      // Hash the exact schema that resume will read, including derived grids.
      manifest = vsim::resolved_manifest(manifest, PHYSIKA_BUILD);
      if (vs_load(w, manifest.data(), manifest.size(), scene.data(), scene.size(),
                  nullptr, 0, read, this, &error) != VS_OK) {
        if (failure) std::rethrow_exception(failure);
        throw std::string(error.json);
      }
      end = last_tick(*w);
      charge_output(*w, scene.size());
      publish_text(output.path / "scene.json", scene);
      std::string().swap(scene);
      charge_output(*w, manifest.size());
      publish_text(output.path / "manifest.json", manifest);
    } catch (...) {
      // Only remove our own setup files. Never recursively erase a shared path.
      std::error_code ignored;
      for (auto name : {"manifest.json.tmp", "scene.json.tmp", "scene.json", "packs/scene.pack", "ticks", "packs"})
        fs::remove(output.path / name, ignored);
      fs::remove(output.path, ignored);
      throw;
    }
  }

  int run(uint32_t threads, bool live, gpu::Session *session = nullptr) {
    const auto start = Timer::now();
    gpu::Session recovery;
    vs_open_info info{};
    info.abi = VS_ABI;
    info.threads = threads;
    vs_error error{};
    std::unique_ptr<vs_world, decltype(&vs_close)> w(vs_open(&info, nullptr, &error), vs_close);
    if (!w) throw std::string(error.json);
    use_session(*w, session);
    // A live exporter names the module up front, then publishes the
    // directory on stdin after closing its scene files.
    if (live) {
      prepare_export(*w, source.string());
      std::string path;
      if (!std::getline(host, path, '\0') || host.eof() || path.empty())
        throw Error("cli.export", "Incomplete scene export", "Check exporter connection");
      source = fs::u8path(path);
    }
    auto manifest = read_text(source / "manifest.json");
    auto scene = read_text(source / "scene.json");
    auto parsed = Timer::now();
    admit(w.get(), manifest, scene);
    volumes.open(*w, output.path, manifest, threads);
    std::string().swap(manifest);
    auto built = Timer::now();
    vs_callbacks cb{this, sample, [](void *, const char *) -> int { return cancelled; }, field, read, write};
    int status = VS_OK;
    int64_t checkpointed = -1;
    gpu::BusyRetry retries;
    auto recover = [&] {
      int result = VS_ERROR;
      while (result == VS_ERROR && !failure && !cancelled && error.json &&
             retries.wait(vsim::Json(error.json).root()["code"].str())) {
        auto replay = cb;
        std::string index;
        if (checkpointed >= 0 || resume >= 0) {
          if (checkpointed >= 0) replay.read = read_output;
          auto root = checkpointed >= 0 ? output.path : source;
          auto tick = checkpointed >= 0 ? checkpointed : resume;
          index = read_text(root / "checkpoints" / (vsim::pack_name(tick) + ".json"));
        }
        result = cli::replay(*w, threads, session ? session : &recovery,
                             read_text(output.path / "manifest.json"),
                             read_text(output.path / "scene.json"), index, std::max(last, resume),
                             replay, &error);
      }
      return result;
    };
    if (resume >= 0) {
      auto text = read_text(source / "checkpoints" / (vsim::pack_name(resume) + ".json"));
      if (vsim::Json(text).root()["tick"].tick() != resume)
        throw Error("cli.resume", "Wrong checkpoint tick", "Select a saved tick");
      status = vs_restore(w.get(), text.data(), text.size(), read, this, &error);
      if (status == VS_ERROR) status = recover();
      if (status == VS_ERROR) throw std::string(error.json);
      if (status != VS_OK) return status;
      volumes.resume(source, resume);
      copy_prefix(*w, source, output.path, resume);
      // Restore does not sample tick zero again. Keep its admission warnings.
      vsim::Json first(read_text(source / "ticks" / "000000.json"));
      first.root()["warnings"].each([&](vsim::Value warning) {
        warnings.push_back(warning.str());
        *diagnostic_stream << "WARNING " << warnings.back() << '\n';
      });
      last = resume;
    }
    auto dir = output.path / "checkpoints";
    // A host can interrupt a SAMPLE read in the middle of a solver step.
    // Keep the last committed boundary on disk until that step completes.
    bool initial = true;
    do {
      auto target = every ? std::min(end, (last / every + 1) * every) : end;
      if (initial) target = std::max<int64_t>(0, last);
      else if (host_sampled(*w)) target = last + 1;
      bool replay_cancelled = false;
      do {
        status = vs_advance(w.get(), target, &cb, &error);
        attempt([&] { drain(); });
        if (status != VS_ERROR) break;
        status = recover();
        // Replay can stop before reaching the published boundary. Only
        // ordinary advance cancellation has a checkpointable current tick.
        replay_cancelled = status == VS_CANCELLED;
      } while (status == VS_OK);
      if (replay_cancelled || status == VS_ERROR || failure || last == checkpointed) break;
      bool starting = initial;
      initial = false;
      if (starting && last < end && status == VS_OK && !host_sampled(*w)) continue;
      fs::create_directories(dir);
      const char *index = nullptr;
      while (vs_save(w.get(), write, this, &index, &error) != VS_OK) {
        auto result = recover();
        if (result != VS_OK) {
          status = result;
          break;
        }
      }
      if (status == VS_ERROR || !index) break;
      auto name = vsim::pack_name(last);
      auto pack = output.path / "packs" / ("checkpoint-" + name + ".pack");
      fs::rename(Path(pack).concat(".tmp"), pack);
      publish_text(dir / (name + ".json"), index);
      if (checkpointed >= 0 && host_sampled(*w) && (!every || !checkpointed || checkpointed % every)) {
        auto prior = vsim::pack_name(checkpointed);
        auto old_pack = output.path / "packs" / ("checkpoint-" + prior + ".pack");
        auto bytes = fs::file_size(old_pack);
        fs::remove(dir / (prior + ".json"));
        fs::remove(old_pack);
        retire_checkpoint(*w, bytes);
      }
      checkpointed = last;
    } while (status == VS_OK && last < end);
    auto done = Timer::now();
    if (failure) status = interrupted_field ? VS_CANCELLED : VS_ERROR;
    std::string failure_json;
    if (status == VS_ERROR) {
      try {
        if (failure) std::rethrow_exception(failure);
        failure_json = error.json;
      } catch (const Error &e) {
        failure_json = vsim::error_json(e);
      } catch (const std::exception &e) {
        failure_json = vsim::error_json(Error("cli.io", e.what(), "Check take storage and host connection"));
      }
    }

    vsim::Json stats(diagnostics(*w));
    vsim::Output out;
    auto report = out.val(stats.root());
    for (auto& [key,value] : physika::cli::metrics(*w)) out.put(report,key,value);
    if (!failure_json.empty()) out.put(report, "error", vsim::Json(failure_json).root());
    out.put(report, "ok", status == VS_OK);
    out.put(report, "cancelled", status == VS_CANCELLED);
    out.put(report, "last_tick", last);
    out.put(report, "resumable", checkpointed >= 0);
    out.put(report, "threads", threads);
    out.put(report, "frames", uint64_t(end)+1);
    out.put(report, "peak_bytes", peak_bytes());
    auto timings = out.put(report, "timings", out.obj());
    auto seconds = [&](const char *name, auto duration) {
      double t = std::chrono::duration<double>(duration).count();
      out.put(report, name, t);
      out.put(timings, name, t);
    };
    seconds("parse_seconds", parsed-start);
    seconds("build_seconds", built-parsed);
    seconds("sim_seconds", done-built);
    auto messages = out.put(report, "warnings", out.arr());
    for (const auto &message : warnings) out.append(messages, message);
    auto path = output.path.u8string();
    out.put(report, "take", path);
    out.append(out.put(report, "outputs", out.arr()), path);
    out.put(out.put(report, "modules", out.obj()), "rigid", stats.root());
    auto text = out.dump(report);
    try {
      publish_text(output.path / "report.json", text);
    } catch (...) {
      if (failure_json.empty()) throw;
    }
    if (!failure_json.empty()) throw failure_json;
    std::cout << "DONE " << text << std::endl;
    return status;
  }
};

// The default worker count: the CPUs this process may run on, not every CPU in
// the machine, so taskset, containers and CI quotas don't oversubscribe them.
static int available_cpus() {
#ifdef __linux__
  int count = 0;
  for (int cpus = CPU_SETSIZE; cpus <= (1 << 20); cpus *= 2) {
    cpu_set_t *set = CPU_ALLOC(cpus);
    if (!set) break;
    const size_t bytes = CPU_ALLOC_SIZE(cpus);
    const bool read = sched_getaffinity(0, bytes, set) == 0;
    const int error = errno;
    if (read) count = CPU_COUNT_S(bytes, set);
    CPU_FREE(set);
    if (read || error != EINVAL) break;
  }
  // cgroup v2 CPU bandwidth: the tightest cpu.max from this cgroup up to the root.
  std::ifstream membership("/proc/self/cgroup");
  for (std::string line; std::getline(membership, line);) {
    if (line.rfind("0::/", 0) != 0) continue;
    for (auto dir = line.substr(3);; dir.resize(dir.rfind('/'))) {
      std::ifstream limit("/sys/fs/cgroup" + dir + "/cpu.max");
      std::string quota;
      double period = 0;
      if (limit >> quota >> period && quota != "max" && period > 0) {
        char *end = nullptr;
        const double share = std::strtod(quota.c_str(), &end);
        if (*end == '\0' && share > 0) count = int(std::min<double>(count, std::ceil(share / period)));
      }
      if (dir.empty()) break;
    }
  }
  return std::max(1, count);
#else
#ifdef _WIN32
  // A process confined to part of its processor group reports that subset. An
  // unconfined process reports its whole group, or zero once it spans groups.
  DWORD_PTR process = 0, system = 0;
  if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process && process != system)
    return int(std::bitset<sizeof process * 8>(process).count());
#endif
  // macOS has no affinity masks.
  return int(std::max(1u, std::thread::hardware_concurrency()));
#endif
}

// Speculative work runs only in the child, and submits no GPU commands.
static bool can_warm() {
#ifdef _WIN32
  SYSTEM_POWER_STATUS power{};
  MEMORYSTATUSEX memory{};
  memory.dwLength = sizeof memory;
  if (GetSystemPowerStatus(&power) && power.ACLineStatus == 0) return false;
  if (GlobalMemoryStatusEx(&memory) && (memory.dwMemoryLoad >= 90 || memory.ullAvailPhys < (2ull << 30))) return false;
#elif defined(__APPLE__)
  if (auto info = IOPSCopyPowerSourcesInfo()) {
    auto type = IOPSGetProvidingPowerSourceType(info);
    bool battery = type && CFEqual(type, CFSTR(kIOPSBatteryPowerValue));
    CFRelease(info);
    if (battery) return false;
  }
  int level = 0;
  size_t size = sizeof level;
  if (!sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nullptr, 0) && level > 1) return false;
#elif defined(__linux__)
  std::error_code ec;
  for (auto &entry : fs::directory_iterator("/sys/class/power_supply", ec)) {
    std::string status;
    if (std::ifstream(entry.path() / "status") >> status && status == "Discharging") return false;
  }
  std::ifstream mem("/proc/meminfo");
  std::string key, unit;
  uint64_t kb, total = 0;
  while (mem >> key >> kb >> unit) {
    if (key == "MemTotal:") total = kb;
    if (key == "MemAvailable:") return kb >= std::max<uint64_t>(total / 10, 2u << 20);
  }
#endif
  return true;
}

static std::unique_ptr<gpu::Device> warm(const std::atomic<bool> &requested) {
#ifdef _WIN32
  if (!SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN)) return {};
  struct RestorePriority {
    ~RestorePriority() { SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END); }
  } restore;
#elif defined(__APPLE__)
  if (pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0)) return {};
#elif defined(__linux__)
  sched_param params{};
  int policy = sched_getscheduler(0);
  if (policy != SCHED_OTHER || sched_setscheduler(0, SCHED_BATCH, &params)) return {};
#endif
  if (requested || !can_warm()) return {};
#ifdef __APPLE__
  // First mapping of a freshly installed native codec can spend hundreds
  // of milliseconds in macOS validation. Pay it here, off Blender's UI
  // thread. Resolve only the sibling of the loaded engine image.
  Dl_info image{};
  if (dladdr(reinterpret_cast<const void *>(&warm), &image) && image.dli_fname) {
    auto codec = Path(image.dli_fname).parent_path() / "physika_vsim_native.bin";
    if (codec.is_absolute()) {
      if (auto lib = dlopen(codec.c_str(), RTLD_LOCAL | RTLD_LAZY)) dlclose(lib);
    }
  }
#endif
  if (requested) return {};
  auto device = gpu::open();
  auto &caps = device->limits();
  if (!requested && !caps.software) {
    if (gpu::supports_smoke(caps.bindings, caps.binding_bytes)) smoke::warm_kernels(*device, true);
    if (!requested && can_warm()) liquid::warm_liquid(*device);
    if (!requested && can_warm()) cloth::warm(*device);
  }
  return device;
}

// The writer owns the restart lock even if Blender dies mid-solve. Keep
// it through playback installation and retirement by the parent.
struct ClothLock {
  Path path;
#ifdef _WIN32
  HANDLE handle;
  ~ClothLock() { CloseHandle(handle); }
#else
  int fd;
  ~ClothLock() { ::close(fd); }
#endif
  explicit ClothLock(Path folder) : path(folder.concat(".lock")) {
#ifdef _WIN32
    handle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE | DELETE, 0, nullptr,
                         OPEN_ALWAYS, FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (handle != INVALID_HANDLE_VALUE) return;
#else
    fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0600);
    if (fd >= 0) {
      struct stat file{}, link{};
      if (!flock(fd, LOCK_EX | LOCK_NB) && !fstat(fd, &file) && !lstat(path.c_str(), &link) &&
          file.st_dev == link.st_dev && file.st_ino == link.st_ino) return;
      ::close(fd);
    }
#endif
    throw Error("cloth.lock", "Cannot lock cloth restart", "Check for another writer");
  }
};

static int worker(std::istream &host) {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
#endif
  // Keep driver stderr out of the protocol, including while the host
  // has no outstanding request and is not draining the reply pipe.
  diagnostic_stream = &std::cout;
  gpu::Session session;
  auto argument = [&] {
    std::string value;
    if (!std::getline(host, value, '\0') || host.eof() || value.empty())
      throw Error("cli.pipe", "Truncated worker request", "Restart the bake");
    return value;
  };
  // The last SAMPLE reply may leave its trailing newline in the host
  // buffer. Only command names skip whitespace. Paths are opaque bytes.
  while (host >> std::ws && !host.eof()) {
    auto command = argument();
    if (command == "warm") {
      if (!session.native && !session.preparing.valid()) {
        session.requested = false;
        try {
          session.preparing = std::async(std::launch::async, [&] { return warm(session.requested); });
        } catch (const std::exception &) {
          // No thread or memory for speculative work. Stay available for a bake.
        }
      }
      continue;
    }
    if (command == "build") {
      std::cout << "BUILD " << PHYSIKA_BUILD << "\nEND" << std::endl;
      continue;
    }
    if (command == "ready") {
      session.join();
      std::cout << "READY" << std::endl;
      continue;
    }
    session.requested = true;
    auto source = fs::u8path(argument());
    auto target = fs::u8path(argument());
    if (command == "study") {
      liquid::study(source, target, &session);
    } else if (command == "cloth") {
      auto folder = fs::u8path(argument());
      auto tick = std::stoul(argument());
      auto threads = std::stoul(argument());
      ClothLock lock(folder);
      if (fs::is_symlink(folder)) throw Error("cloth.link", "Linked restart folder", "Remove the link");
      fs::create_directory(folder);
      cloth::solve(source, target, folder, tick, threads, &session);
      std::cout << "CLOTH" << std::endl;
      if (argument() != "release") return 1;
#ifndef _WIN32
      fs::remove(lock.path);
#endif
    } else {
      bool live = command == "export";
      if ((!live && command != "bake") ||
          (live && source != "gas" && source != "flows" && source != "liquid"))
        throw Error("cli.pipe", "Invalid worker request", "Check the extension version");
      Bake bake(host, source, target);
      if (auto status = bake.run(std::clamp(available_cpus(), 1, 256), live, &session)) return status;
    }
    // DONE is the report. END commits the complete request only after
    // world teardown and device retirement. Any exception ends the pipe.
    session.finish();
    if (!(std::cout << "END" << std::endl)) return 1;
  }
  return 0;
}

static int run(int argc, Path::value_type **argv) {
  const bool serve = argc == 2 && Path(argv[1]) == "--worker-v1";
#ifdef _WIN32
  auto &host = std::cin;
#else
  HostBuffer buffer(serve);
  std::istream host(&buffer);
#endif
  if (serve) return worker(host);
#ifdef _WIN32
  if (argc == 3 && Path(argv[1]) == "--check-replacement") {
    check_replacement(argv[2]);
    return 0;
  }
  if (argc == 4 && Path(argv[1]) == "--publish") {
    publish_file(argv[2], argv[3]);
    return 0;
  }
#endif
  if (argc == 2 && Path(argv[1]) == "--fracture") return fracture::cut();
  if (argc == 2 && Path(argv[1]) == "--surface") return fracture::surface();
  if (argc == 4 && Path(argv[1]) == "inspect" && Path(argv[3]) == "--json") {
    std::cout << vsim::inspect(argv[2]) << std::endl;
    return 0;
  }
  const bool live = argc >= 4 && argc % 2 == 0 && Path(argv[1]) == "export" &&
                    (Path(argv[2]) == "gas" || Path(argv[2]) == "flows" || Path(argv[2]) == "liquid");
  if (live) {
    ++argv;
    --argc;
  }
  if (argc < 3 || argc % 2 == 0)
    throw Error("cli.arguments", "Invalid arguments", "Use INPUT OUTPUT [--threads N] [--checkpoint-every N] [--resume TICK]");
  Bake bake(host, argv[1], argv[2]);
  uint32_t threads = std::clamp(available_cpus(), 1, 256);
  for (int i = 3; i < argc; i += 2) {
    auto option = Path(argv[i]);
    auto count = Path(argv[i+1]).u8string();
    auto end = count.data() + count.size();
    uint32_t n = 0;
    auto r = std::from_chars(count.data(), end, n);
    if (r.ec != std::errc() || r.ptr != end || (!n && option != "--resume") || (option == "--threads" && n > 256))
      throw Error("cli.arguments", "Invalid value", "Use 1 to 256 threads, a positive interval or a saved tick");
    if (option == "--threads") threads = n;
    else if (option == "--checkpoint-every") bake.every = n;
    else if (!live && option == "--resume") bake.resume = n;
    else throw Error("cli.arguments", "Invalid option", "Check command line options");
  }
  for (int signal : {SIGINT, SIGTERM}) {
#ifdef _WIN32
    std::signal(signal, [](int) { cancelled = 1; });
#else
    // Do not restart a blocking host-field read on cancellation.
    struct sigaction action{};
    action.sa_handler = [](int) { cancelled = 1; };
    sigemptyset(&action.sa_mask);
    sigaction(signal, &action, nullptr);
#endif
  }
  return bake.run(threads, live);
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
  std::signal(SIGXFSZ, SIG_IGN);
#endif
  try {
    return run(argc, argv);
  } catch (const std::string &json) {
    *diagnostic_stream << "ERROR " << json << '\n';
  } catch (const Error &e) {
    *diagnostic_stream << "ERROR " << vsim::error_json(e) << '\n';
  } catch (const std::bad_alloc &) {
    *diagnostic_stream << "ERROR budget bake.memory 0 Out of memory. Reduce scene size.\n";
  } catch (const std::exception &e) {
    *diagnostic_stream << "ERROR " << vsim::error_json(Error("cli.io", e.what(), "Check input and output paths and disk space")) << '\n';
  }
  return 1;
}
