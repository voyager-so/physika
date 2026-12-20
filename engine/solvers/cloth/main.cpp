// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solve.h"
#include "core/intent.h"
#include <iostream>
#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
  try {
    if (argc != 3 && argc != 6) return 1;
    physika::cloth::solve(argv[1], argv[2], argc == 6 ? argv[3] : std::filesystem::path{},
                          argc == 6 ? std::stoul(argv[4]) : UINT32_MAX,
                          argc == 6 ? std::stoul(argv[5]) : 1, nullptr);
  } catch (const physika::core::Error &e) {
    std::cerr << e.what() << " " << e.fix << " " << e.path << "\n";
    return e.code == "gpu.absent" ? 77 : 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
