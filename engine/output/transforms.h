// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/scene.h"
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <utility>

namespace physika {
inline constexpr uint64_t MiB = 1 << 20;
uint64_t whole_mib(uint64_t bytes);
#ifdef _WIN32
void check_replacement(const std::filesystem::path &target);
#endif
void publish_file(const std::filesystem::path &source, const std::filesystem::path &target, uint64_t bytes);
void check_output_space(const std::filesystem::path &path, uint64_t bytes, uint64_t largest_file);

class OutputStage {
  std::filesystem::path dir;
  std::filesystem::path target;
  const char *entry;

 public:
  OutputStage(const std::filesystem::path &path, uint64_t bytes, const char *name = nullptr);
  ~OutputStage();
  OutputStage(const OutputStage &) = delete;
  std::filesystem::path file(const char *name) const { return dir / name; }
  void publish(uint64_t bytes);
  void discard_file(const std::filesystem::path &file) noexcept;
};

class OutputFile {
  std::FILE *stream = nullptr;
  uint64_t bytes = 0;

 public:
  OutputFile() = default;
  OutputFile(const OutputFile &) = delete;
  OutputFile(OutputFile &&other) noexcept
      : stream(std::exchange(other.stream, nullptr)), bytes(other.bytes) {}
  ~OutputFile();
  void open(const std::filesystem::path &path, uint64_t expected_bytes,
            std::filesystem::perms mode = std::filesystem::perms::unknown);
  void write(const void *data, size_t size);
  void finish();
  void discard() noexcept;
};

class TransformWriter {
  OutputFile output;
  std::vector<size_t> order;
  std::vector<float> buffer;

 public:
  explicit TransformWriter(const Scene &scene);
  size_t count() const { return order.size(); }
  uint64_t size(int frames) const { return 8 + uint64_t(frames) * count() * 7 * sizeof(float); }
  void open(const std::filesystem::path &path, int frame_count,
            std::filesystem::perms mode = std::filesystem::perms::unknown);
  void write(const Frame &frame);
  void finish() { output.finish(); }
  void discard() noexcept { output.discard(); }
};
}
