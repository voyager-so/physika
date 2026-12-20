// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>

namespace physika::fracture {
// q = J²/m + L·I^-1 L is twice the kinetic energy of the velocity
// increment. For a common impulse fraction s the residual closing work
// along the wrench is W - s*q. Use the projected (already recoiled) gas
// velocity. With a finite gas inverse mass contribution G >= 0, returning
// the unused impulse would only increase this residual by (1-s)*G.
//
// Opposing patches may nearly cancel. Don't let their gross work drive
// an arbitrarily small resultant: the mass-weighted RMS velocity change
// s*sqrt(q/m) must fit the mean closing speed W / sum |j|.
inline double pressure_fraction(double mass, double q, double closing_work, double magnitude) {
  if (!(closing_work > 0) || !(magnitude > 0)) return 0;
  double cost = std::max(q, magnitude * std::sqrt(q / mass));
  return cost > closing_work ? closing_work / cost : 1;
}
}  // namespace physika::fracture
