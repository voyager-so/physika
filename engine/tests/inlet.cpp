// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solvers/liquid/ports.h"
#include <stdexcept>

using namespace physika::liquid;

int main() {
  // The shared patch can be narrower than the combined uncertainty of
  // two reconstructed endpoints and still have positive represented area.
  for(float speed : {-1.f,1.f}) {
    std::vector<Source> tiles;
    for(float x : {-.5f,.5f})
      tiles.push_back({{x,65536,0},{1,.015625f,1},{speed,0,0},"REFILL"});
    double area=0;
    ports(tiles,[&](const Source &b,int axis,Section section) {
      if(axis!=0 || section.center[0]!=-speed)
        throw std::runtime_error("Wrong upstream patch");
      area+=b.size[1]*b.size[2];
    });
    if(area!=.015625) throw std::runtime_error("Shared face changed inlet flux");
    tiles[speed>0 ? 1 : 0].size[1]=.03125f;
    area=0;
    ports(tiles,[&](const Source &b,int,Section) { area+=b.size[1]*b.size[2]; });
    if(area!=.03125) throw std::runtime_error("Missing exposed strips");
  }
  // A tall, narrow, nearly horizontal inlet can contract uphill.
  // Check both edges against the head prescribed at the inlet.
  for(float z : {-.47f,.47f}) {
    Marker m={0,0,z,1,.234f,0,-.0235f,0};
    double initial=m[4]*m[4]+m[6]*m[6];
    flight(m,{0,0,z},{{},.056f},{0,0,-9.81f},.03125f);
    double end=m[4]*m[4]+m[6]*m[6]+2*9.81*(m[2]-z);
    if(!(std::abs(initial-end)<1.e-6)) throw std::runtime_error("Inlet head changed");
  }
}
