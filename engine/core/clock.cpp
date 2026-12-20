// SPDX-License-Identifier: MIT OR Apache-2.0
#include "intent.h"
#include "third_party/intx.hpp"
#include <cstring>
#include <cmath>

namespace physika::core {
namespace {
// Reduced values fit signed 128 bits. A prefix before cancellation needs
// at most 128+127+63+1 bits, including multiplication by the span length.
using Wide = intx::uint<320>;
constexpr Wide sign = Wide{1} << 127;
struct Fraction { Wide n, d; bool negative; };

[[noreturn]] void invalid() {
  throw Error("core.clock", "Invalid or overflowing rational time",
              "Use reduced signed 128-bit fractions with a positive denominator");
}

Wide gcd(Wide a, Wide b) {
  while (b) {
    Wide r = a % b;
    a = b;
    b = r;
  }
  return a;
}

Wide decimal(std::string_view s) {
  if (s.empty() || s.size() > 39 || (s.size() > 1 && s.front() == '0')) invalid();
  Wide v{};
  for (char c : s) {
    if (c < '0' || c > '9') invalid();
    v = v * 10 + unsigned(c-'0');
  }
  return v;
}

Fraction parse(std::string_view s) {
  bool negative = !s.empty() && s.front() == '-';
  if (negative) s.remove_prefix(1);
  auto slash = s.find('/');
  Wide n = decimal(s.substr(0, slash)), d = 1;
  if (negative ? (!n || n > sign) : n >= sign) invalid();
  if (slash != s.npos) {
    d = decimal(s.substr(slash+1));
    if (d < 2 || d >= sign || gcd(n,d) != 1) invalid();
  }
  return {n,d,negative};
}

// Reduced endpoints can hide an overflowing interior prefix. The
// numerator on the least common denominator is linear. Bound only the
// interior here, since both endpoints are checked in reduced form.
void check_interior(const Rational &start, const Span &s) {
  if (s.ticks <= 1) return;
  auto a = parse(start.str()), b = parse(s.dt.str());
  Wide common = gcd(a.d,b.d);
  if (a.d*(b.d/common) >= sign) invalid();
  Wide x = a.n*(b.d/common), step = b.n*(a.d/common);
  auto check = [&](Wide delta) {
    if (a.negative && delta < x) {
      if (x-delta > sign) invalid();
    } else if ((a.negative ? delta-x : delta+x) >= sign) invalid();
  };
  check(step);
  check(step*uint64_t(s.ticks-1));
}

Rational advance(const Rational &start, const Rational &dt, int64_t ticks) {
  auto a = parse(start.str()), b = parse(dt.str());
  Wide x = a.n * b.d, y = b.n * a.d * uint64_t(ticks);
  bool negative = a.negative && x > y;
  Wide n = !a.negative ? x+y : negative ? x-y : y-x;
  Wide d = a.d * b.d;
  Wide g = gcd(n,d);
  n /= g;
  d /= g;
  if (n > sign || d >= sign) invalid();
  std::string text = negative ? "-" : "";
  text += intx::to_string(n);
  if (d != 1) text += "/" + intx::to_string(d);
  return Rational(text);
}
}

Rational::Rational(std::string_view s) {
  parse(s);
  text_ = s;
}

float Rational::seconds(uint32_t subdivisions) const {
  if (!subdivisions) invalid();
  auto [n,d,negative] = parse(text_);
  if (!n) return 0;
  d *= subdivisions;
  // Select the binary32 ulp, including the fixed spacing for subnormals.
  int e = int(intx::clz(d)) - int(intx::clz(n));
  if ((e >= 0 ? n < (d << e) : (n << -e) < d)) --e;
  e = std::max(-126,e);
  if (e < 23) n <<= 23-e;
  else d <<= e-23;
  auto qr = intx::udivrem(n,d);
  uint32_t m = uint32_t(qr.quot);
  if (2*qr.rem > d || (2*qr.rem == d && (m&1))) ++m;
  // Include the implicit bit in the addition so carries promote naturally.
  uint32_t bits = (uint32_t(negative)<<31) | (uint32_t(e+126)*0x800000u + m);
  float result;
  std::memcpy(&result, &bits, sizeof bits);
  return result;
}

double Tick::boundary(const Rational &origin, uint32_t step, uint32_t steps) const {
  if (!steps || step>steps) invalid();
  // (time - origin) - dt * (steps - step) / steps. Keep both
  // subtractions exact even if the absolute times round to one float.
  // Three 128-bit factors, a 32-bit count and binary64 rounding fit.
  using Exact = intx::uint<512>;
  auto a=parse(time.str()), b=parse(origin.str()), h=parse(dt.str());
  Exact x=a.n*b.d, y=b.n*a.d, d=a.d*b.d;
  Exact positive=(a.negative ? Exact{} : x)+(b.negative ? y : Exact{});
  Exact negative=(a.negative ? x : Exact{})+(b.negative ? Exact{} : y);
  Exact scale=Exact(h.d)*steps;
  positive*=scale;
  negative=negative*scale+d*Exact(h.n)*(steps-step);
  if (positive==negative) return 0;
  auto n=positive>negative ? positive-negative : negative-positive;
  d*=scale;
  // The smallest nonzero ratio is normal in binary64. Round its
  // significand to nearest, ties to even, before applying the exponent.
  int e=int(intx::clz(d))-int(intx::clz(n));
  if ((e>=0 ? n < (d<<e) : (n<<-e) < d)) --e;
  if (e<52) n<<=52-e;
  else d<<=e-52;
  auto qr=intx::udivrem(n,d);
  uint64_t m=uint64_t(qr.quot);
  if (2*qr.rem>d || (2*qr.rem==d && (m&1))) ++m;
  return std::ldexp(positive>negative ? double(m) : -double(m),e-52);
}

Clock::Clock(Rational start, std::vector<Span> spans) : t0_(std::move(start)) {
  for (auto &s : spans) {
    if (s.ticks <= 0 || s.ticks > INT64_MAX-last_ || s.dt.str().front() == '-')
      throw Error("core.span", "Invalid time span", "Use positive tick counts and nonnegative durations");
    last_ += s.ticks;
    if (!spans_.empty() && spans_.back().dt.str() == s.dt.str()) spans_.back().ticks += s.ticks;
    else spans_.push_back(std::move(s));
  }
  ends_.push_back({0,t0_,{}});
  for (auto &s : spans_) {
    auto &p = ends_.back();
    check_interior(p.time,s);
    ends_.push_back({p.k+s.ticks, advance(p.time,s.dt,s.ticks),s.dt});
  }
}

Tick Clock::at(int64_t k) const {
  if (k < 0 || k > last_) throw Error("core.tick", "Tick outside clock", "Check the span range");
  auto end = std::lower_bound(ends_.begin(), ends_.end(), k,
                              [](const Tick &t, int64_t i){ return t.k < i; });
  if (end->k == k) return *end;
  auto &p = *(end-1);
  return {k,advance(p.time,end->dt,k-p.k),end->dt};
}
} // namespace physika::core
