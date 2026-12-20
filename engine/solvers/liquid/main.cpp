// SPDX-License-Identifier: MIT OR Apache-2.0
#include "module.h"
#include <iostream>

using namespace physika;
int main(int argc,char **argv) try {
  if (argc!=3) throw std::runtime_error("usage: liquid_study input.bin output.bin");
  liquid::study(argv[1], argv[2], nullptr);
} catch (const core::Error &e) {
  std::cerr<<e.code<<" "<<e.what()<<" "<<e.path<<std::endl;
  return e.code=="gpu.absent" ? 77:1;
} catch (const std::exception &e) {
  std::cerr<<e.what()<<std::endl;
  return 1;
}
