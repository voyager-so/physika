// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace physika::core {
// Canonical decimal integer or reduced numerator/positive denominator.
// Keep compiler-specific wide arithmetic out of the interface (including MSVC).
class Rational {
 public:
  Rational() = default;
  explicit Rational(std::string_view);
  const std::string &str() const noexcept { return text_; }
  float seconds(uint32_t subdivisions = 1) const;
 private:
  std::string text_ = "0";
};
struct Span { int64_t ticks; Rational dt; };
struct Tick {
  int64_t k;
  Rational time, dt;
  // Scene-relative time at substep boundary 0 through steps, rounded once.
  double boundary(const Rational &origin, uint32_t step, uint32_t steps) const;
};
class Clock {
 public:
  Clock(Rational t0, std::vector<Span>);
  int64_t last() const noexcept { return last_; }
  Tick at(int64_t k) const;
  const Rational &start() const noexcept { return t0_; }
  const std::vector<Span> &spans() const noexcept { return spans_; }
 private:
  Rational t0_;
  std::vector<Span> spans_;
  std::vector<Tick> ends_;
  int64_t last_ = 0;
};
} // namespace physika::core
