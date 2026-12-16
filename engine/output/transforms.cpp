// SPDX-License-Identifier: MIT OR Apache-2.0
#include "transforms.h"
#include <cerrno>
#include <new>
#include <random>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <memory>
#include <cstring>
#include <direct.h>
#include <io.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <sys/acl.h>
#endif

namespace physika {
using Path = std::filesystem::path;

uint64_t whole_mib(uint64_t bytes) { return bytes / MiB + (bytes % MiB != 0); }

static std::string amount(uint64_t bytes) {
  return bytes < MiB ? std::to_string(bytes) + " bytes" : std::to_string(whole_mib(bytes)) + " MiB";
}

static Path directory(const Path &path) {
  auto parent = path.parent_path();
  return parent.empty() ? Path(".") : parent;
}

static bool disk_full(std::error_code error) {
#ifdef EDQUOT
  if (error == std::error_code(EDQUOT, std::generic_category())) return true;
#endif
  return error == std::errc::no_space_on_device;
}

[[noreturn]] static void output_error(const char *operation, std::error_code error, uint64_t bytes) {
#ifdef _WIN32
  if (error == std::error_code(ERROR_SHARING_VIOLATION, std::system_category()))
    throw std::runtime_error("Bake output is in use. Close programs holding the destination open and try again.");
#endif
  if (error == std::errc::not_enough_memory) throw std::bad_alloc();
  if (disk_full(error))
    throw BudgetError("bake.disk", bytes, "Out of disk space or disk quota for bake output (about " +
                             amount(bytes) + "). Free disk space or use fewer frames or bodies.");
  if (error == std::errc::file_too_large)
    throw BudgetError("bake.disk", bytes, "Bake output hit the file size limit (about " +
                             amount(bytes) + " needed). Raise the limit or use fewer frames or bodies.");
  throw std::system_error(error, operation);
}

void check_output_space(const Path &path, uint64_t bytes, uint64_t largest_file) {
#ifndef _WIN32
  rlimit limit;
  if (getrlimit(RLIMIT_FSIZE, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY && largest_file > limit.rlim_cur)
    output_error("file size limit", std::make_error_code(std::errc::file_too_large), largest_file);
#else
  (void)largest_file;
#endif
  auto free = std::filesystem::space(directory(path)).available;
  if (bytes > free)
    throw BudgetError("bake.disk", bytes, "Insufficient disk space for bake output. Need about " + amount(bytes) +
                             " free, have " + amount(free) + ". Free disk space or use fewer frames or bodies.");
}

#ifndef _WIN32
static std::error_code private_stage(const Path &path) {
  if (mkdir(path.c_str(), 0700) != 0) return {errno, std::generic_category()};
#ifdef __APPLE__
  // Inherited ACL grants are separate from the mode bits on macOS.
  auto acl = acl_init(0);
  int result = acl ? acl_set_file(path.c_str(), ACL_TYPE_EXTENDED, acl) : -1;
  int error = errno;
  if (acl) acl_free(acl);
  if (result != 0 && error != EOPNOTSUPP) {
    rmdir(path.c_str());
    return {error, std::generic_category()};
  }
#endif
  return {};
}
#endif

static std::error_code create_stage(const Path &path, const char *entry) {
#ifndef _WIN32
  if (entry) return private_stage(path);
#else
  (void)entry;
#endif
  std::error_code error;
  if (std::filesystem::create_directory(path, error)) return {};
  return error ? error : std::make_error_code(std::errc::file_exists);
}

#ifdef _WIN32
static Path extended(const Path &path) {
  auto name = std::filesystem::absolute(path).lexically_normal().native();
  if (name.compare(0, 4, L"\\\\?\\") == 0) return name;
  if (name.compare(0, 2, L"\\\\") == 0) return L"\\\\?\\UNC\\" + name.substr(2);
  return L"\\\\?\\" + name;
}

void check_replacement(const Path &target) {
  // Even POSIX replacement must respect a handle denying delete sharing.
  // Probe before simulation, without blocking new readers during the bake.
  HANDLE handle = CreateFileW(extended(target).c_str(), DELETE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, 0, nullptr);
  if (handle != INVALID_HANDLE_VALUE) {
    CloseHandle(handle);
    return;
  }
  DWORD error = GetLastError();
  if (error != ERROR_FILE_NOT_FOUND)
    output_error("cannot replace existing bake output", {int(error), std::system_category()}, 0);
}

// Replace the directory entry atomically while existing readers that
// share delete access retain their handles to the old generation.
static std::error_code rename_output(const Path &source, const Path &target, bool replace) {
  auto dest = extended(target);
  DWORD bytes = DWORD(dest.native().size() * sizeof(wchar_t));
  auto buffer = std::make_unique<unsigned char[]>(sizeof(FILE_RENAME_INFO) + bytes);
  auto info = reinterpret_cast<FILE_RENAME_INFO *>(buffer.get());
  info->Flags = replace ? FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS : 0;
  info->FileNameLength = bytes;
  std::memcpy(info->FileName, dest.c_str(), bytes);
  HANDLE handle = CreateFileW(source.c_str(), DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
  if (handle == INVALID_HANDLE_VALUE) return {int(GetLastError()), std::system_category()};
  std::error_code error;
  if (!SetFileInformationByHandle(handle, FileRenameInfoEx, info, DWORD(sizeof(FILE_RENAME_INFO)) + bytes))
    error = {int(GetLastError()), std::system_category()};
  CloseHandle(handle);
  return error;
}
#else
static std::error_code rename_output(const Path &source, const Path &target, bool) {
  std::error_code error;
  std::filesystem::rename(source, target, error);
  return error;
}
#endif

void publish_file(const Path &source, const Path &target, uint64_t bytes) {
  if (auto error = rename_output(source, target, true))
    output_error("cannot publish bake output", error, bytes);
}

OutputStage::OutputStage(const Path &path, uint64_t bytes, const char *name)
    : target(path), entry(name) {
  std::random_device random;
  auto parent = directory(path);
#ifdef _WIN32
  parent = extended(parent);
#endif
  do {
    dir = parent / (".physika-partial-" + std::to_string(random()));
    auto error = create_stage(dir, entry);
    if (!error) return;
    if (error != std::errc::file_exists)
      output_error("cannot create bake staging directory", error, bytes);
  } while (true);
}

OutputStage::~OutputStage() {
  std::error_code ignored;
  if (!dir.empty()) std::filesystem::remove_all(dir, ignored);
}

void OutputStage::publish(uint64_t bytes) {
  if (entry) return publish_file(file(entry), target, bytes);
  if (auto error = rename_output(dir, target, false))
    output_error("cannot publish dust output", error, bytes);
  dir.clear();
}

// Allocation failure cleanup uses precomputed paths. Removing the directory
// succeeds after the last staged file is gone.
void OutputStage::discard_file(const Path &file) noexcept {
#ifdef _WIN32
  _wunlink(file.c_str());
  _wrmdir(dir.c_str());
#else
  unlink(file.c_str());
  rmdir(dir.c_str());
#endif
}

static void check_write(bool ok, const char *operation, uint64_t bytes) {
  if (!ok) output_error(operation, std::error_code(errno ? errno : EIO, std::generic_category()), bytes);
}

OutputFile::~OutputFile() { discard(); }

void OutputFile::discard() noexcept {
  if (auto *file = std::exchange(stream, nullptr)) std::fclose(file);
}

void OutputFile::open(const Path &path, uint64_t expected_bytes, std::filesystem::perms mode) {
  bytes = expected_bytes;
  errno = 0;
#ifdef _WIN32
  (void)mode;
  stream = _wfopen(path.c_str(), L"wb");
  check_write(stream != nullptr, "cannot open bake output", bytes);
#else
  const bool existing = mode != std::filesystem::perms::unknown;
  const mode_t access = existing ? static_cast<mode_t>(mode & std::filesystem::perms::all) : 0666;
  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, access);
  check_write(fd >= 0, "cannot open bake output", bytes);
  stream = fdopen(fd, "wb");
  if (!stream) {
    auto error = std::error_code(errno, std::generic_category());
    close(fd);
    output_error("cannot open bake output stream", error, bytes);
  }
  // Creation respects umask, including for a private existing destination.
  // Restore its ordinary mode bits before placing any data in the file.
  if (existing) check_write(fchmod(fd, access) == 0, "cannot preserve bake output permissions", bytes);
#endif
}

void OutputFile::write(const void *data, size_t size) {
  errno = 0;
  check_write(std::fwrite(data, 1, size, stream) == size, "cannot write bake output", bytes);
}

void OutputFile::finish() {
  auto *file = stream;
  stream = nullptr;
  errno = 0;
  check_write(std::fclose(file) == 0, "cannot finish writing bake output", bytes);
}

TransformWriter::TransformWriter(const Scene &scene) {
  for (size_t i = 0; i < scene.bodies.size(); ++i)
    if (scene.bodies[i].recorded()) order.push_back(i);
  buffer.reserve(order.size() * 7);
}

void TransformWriter::open(const Path &path, int frame_count, std::filesystem::perms mode) {
  output.open(path, size(frame_count), mode);
  int32_t hdr[] = {frame_count, int32_t(order.size())};
  output.write(hdr, sizeof(hdr));
}

void TransformWriter::write(const Frame &frame) {
  if (frame.size() != order.size()) throw std::runtime_error("transform count changed");
  buffer.clear();
  for (size_t i = 0; i < order.size(); ++i) {
    if (frame[i].body != order[i]) throw std::runtime_error("transform order changed");
    auto &v = frame[i].transform;
    buffer.insert(buffer.end(), v.begin(), v.end());
  }
  output.write(buffer.data(), buffer.size() * sizeof(float));
}
}
