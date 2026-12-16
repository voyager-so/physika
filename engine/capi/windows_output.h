// SPDX-License-Identifier: MIT OR Apache-2.0
// Windows .blend replacement for python/physika_cli/bridge.py.
#pragma once
#define NOMINMAX
#include <windows.h>
#include <cstring>
#include <filesystem>
#include <memory>
#include <system_error>

namespace physika::cli {
using Path = std::filesystem::path;

[[noreturn]] static void output_error(const char *operation, std::error_code error) {
  if (error == std::error_code(ERROR_SHARING_VIOLATION, std::system_category()))
    throw std::runtime_error("Bake output is in use. Close programs holding the destination open and try again.");
  throw std::system_error(error, operation);
}

static Path extended(const Path &path) {
  auto name = std::filesystem::absolute(path).lexically_normal().native();
  if (name.compare(0, 4, L"\\\\?\\") == 0) return name;
  if (name.compare(0, 2, L"\\\\") == 0) return L"\\\\?\\UNC\\" + name.substr(2);
  return L"\\\\?\\" + name;
}

static void check_replacement(const Path &target) {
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
    output_error("cannot replace existing bake output", {int(error), std::system_category()});
}

// Replace the directory entry atomically while existing readers that
// share delete access retain their handles to the old generation.
static std::error_code rename_output(const Path &source, const Path &target) {
  auto dest = extended(target);
  DWORD bytes = DWORD(dest.native().size() * sizeof(wchar_t));
  auto buffer = std::make_unique<unsigned char[]>(sizeof(FILE_RENAME_INFO) + bytes);
  auto info = reinterpret_cast<FILE_RENAME_INFO *>(buffer.get());
  info->Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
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

static void publish_file(const Path &source, const Path &target) {
  if (auto error = rename_output(source, target)) output_error("cannot publish bake output", error);
}
} // namespace physika::cli
