// SPDX-License-Identifier: MIT OR Apache-2.0
#include "capi/cli.h"
#include "core/vsim/blocks.h"
#include <algorithm>
#include <bitset>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>
#ifdef _WIN32
#include "capi/windows_output.h"
#include <psapi.h>
#else
#include <sys/resource.h>
#endif
#ifdef __linux__
#include <cerrno>
#include <sched.h>
#endif

namespace physika::fracture { int cut(); }
namespace fs = std::filesystem;
using Path = fs::path;
using namespace physika;
using namespace physika::core;
using namespace physika::cli;
using Timer = std::chrono::steady_clock;
static volatile std::sig_atomic_t cancelled = 0;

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

struct Bake {
  Path source;
  int64_t every = 0, resume = -1;
  vsim::Directory output;
  int64_t last = -1, end = -1;
  std::vector<std::string> warnings;
  std::exception_ptr failure;
  bool interrupted_field = false;

  Bake(Path source, Path target) : source(source), output{target} {}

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

  static int write(void *ctx, const vs_ref *ref, const void *src) {
    auto &b = *static_cast<Bake *>(ctx);
    return b.attempt([&] { b.output.write(block(*ref), src); });
  }

  static int field(void *ctx, const char *request, const float *xyz, size_t n, float *out) {
    auto &b = *static_cast<Bake *>(ctx);
    return b.attempt([&] {
      vsim::Json json(request);
      std::cout << "SAMPLE " << json.root()["tick"].tick() << ' ' << json.root()["index"].count()
                << std::setprecision(9);
      for (size_t i = 0; i < 3*n; ++i) std::cout << ' ' << xyz[i];
      if (!(std::cout << std::endl)) throw Error("cli.pipe", "Cannot send SAMPLE", "Check host connection");
      for (size_t i = 0; i < 4*n; ++i)
        if (cancelled || !(std::cin >> out[i]) || !std::isfinite(out[i])) {
          b.interrupted_field = cancelled;
          throw Error("cli.field", "Invalid host response", "Return four finite values per position");
        }
    });
  }

  static int sample(void *ctx, const vs_sample *s) {
    auto &b = *static_cast<Bake *>(ctx);
    return b.attempt([&] {
      b.output.publish(s->tick, s->index_json, s->pack_bytes);
      b.last = s->tick;
      for (size_t i = 0; i < s->warning_count; ++i) {
        std::cerr << "WARNING " << s->warnings[i] << '\n';
        b.warnings.emplace_back(s->warnings[i]);
      }
      std::cout << "PROGRESS " << uint64_t(b.last)+1 << ' ' << uint64_t(b.end)+1 << std::endl;
    });
  }

  void admit(vs_world *w, const std::string &manifest, std::string &scene) {
    if (!fs::create_directory(output.path))
      throw Error("cli.exists", "Output already exists", "Choose a fresh take path", output.path.u8string());
    try {
      fs::create_directory(output.path / "packs");
      fs::create_directory(output.path / "ticks");
      // Verify the retained pack, then stream lazy tracks from those same bytes.
      fs::copy_file(source / "packs/scene.pack", output.path / "packs/scene.pack");
      vs_error error{};
      if (vs_load(w, manifest.data(), manifest.size(), scene.data(), scene.size(),
                  nullptr, 0, read, this, &error) != VS_OK) {
        if (failure) std::rethrow_exception(failure);
        throw std::string(error.json);
      }
      end = last_tick(*w);
      publish_text(output.path / "scene.json", scene);
      std::string().swap(scene);
      publish_text(output.path / "manifest.json", vsim::resolved_manifest(manifest, PHYSIKA_BUILD));
    } catch (...) {
      // Only remove our own setup files. Never recursively erase a shared path.
      std::error_code ignored;
      for (auto name : {"manifest.json.tmp", "scene.json.tmp", "scene.json", "packs/scene.pack", "ticks", "packs"})
        fs::remove(output.path / name, ignored);
      fs::remove(output.path, ignored);
      throw;
    }
  }

  int run(uint32_t threads) {
    const auto start = Timer::now();
    vs_open_info info{};
    info.abi = VS_ABI;
    info.threads = threads;
    vs_error error{};
    std::unique_ptr<vs_world, decltype(&vs_close)> w(vs_open(&info, nullptr, &error), vs_close);
    if (!w) throw std::string(error.json);
    auto manifest = read_text(source / "manifest.json");
    auto scene = read_text(source / "scene.json");
    auto parsed = Timer::now();
    admit(w.get(), manifest, scene);
    std::string().swap(manifest);
    auto built = Timer::now();
    vs_callbacks cb{this, sample, [](void *, const char *) -> int { return cancelled; }, field, read, write};
    if (resume >= 0) {
      auto text = read_text(source / "checkpoints" / (vsim::pack_name(resume) + ".json"));
      if (vsim::Json(text).root()["tick"].tick() != resume)
        throw Error("cli.resume", "Wrong checkpoint tick", "Select a saved tick");
      if (vs_restore(w.get(), text.data(), text.size(), read, this, &error) != VS_OK)
        throw std::string(error.json);
      copy_prefix(*w, source, output.path, resume);
      last = resume;
    }
    int status = VS_OK;
    int64_t checkpointed = -1;
    auto dir = output.path / "checkpoints";
    // A host can interrupt a SAMPLE read in the middle of a solver step.
    // Keep the last committed boundary on disk until that step completes.
    bool initial = true;
    do {
      auto target = every ? std::min(end, (last / every + 1) * every) : end;
      if (initial) target = std::max<int64_t>(0, last);
      else if (host_sampled(*w)) target = last + 1;
      status = vs_advance(w.get(), target, &cb, &error);
      if (status == VS_ERROR || failure || last == checkpointed) break;
      bool starting = initial;
      initial = false;
      if (starting && last < end && status == VS_OK && !host_sampled(*w)) continue;
      fs::create_directories(dir);
      const char *index = nullptr;
      if (vs_save(w.get(), write, this, &index, &error) != VS_OK) {
        status = VS_ERROR;
        break;
      }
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

static int run(int argc, Path::value_type **argv) {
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
  if (argc == 4 && Path(argv[1]) == "inspect" && Path(argv[3]) == "--json") {
    std::cout << vsim::inspect(argv[2]) << std::endl;
    return 0;
  }
  if (argc < 3 || argc % 2 == 0)
    throw Error("cli.arguments", "Invalid arguments", "Use INPUT OUTPUT [--threads N] [--checkpoint-every N] [--resume TICK]");
  Bake bake(argv[1], argv[2]);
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
    else if (option == "--resume") bake.resume = n;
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
  return bake.run(threads);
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
    std::cerr << "ERROR " << json << '\n';
  } catch (const Error &e) {
    std::cerr << "ERROR " << vsim::error_json(e) << '\n';
  } catch (const std::bad_alloc &) {
    std::cerr << "ERROR budget bake.memory 0 Out of memory. Reduce scene size.\n";
  } catch (const std::exception &e) {
    std::cerr << "ERROR " << vsim::error_json(Error("cli.io", e.what(), "Check input and output paths and disk space")) << '\n';
  }
  return 1;
}
