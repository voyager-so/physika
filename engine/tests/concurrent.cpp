// SPDX-License-Identifier: MIT OR Apache-2.0
#include <thread>

// Keep the ABI host in C, using portable C++17 threads for the driver.
extern "C" void concurrent(void (*run)(void)) {
  std::thread hosts[4];
  for (auto &host : hosts) host = std::thread(run);
  for (auto &host : hosts) host.join();
}
