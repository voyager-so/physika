// SPDX-License-Identifier: MIT OR Apache-2.0
#include "cloud.h"
#include "dispersion.h"
#include "core/philox.h"
#include "core/intent.h"
#include "core/effects.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <future>

namespace physika::dust {
// Avoid platform libm rounding differences accumulating over a long replay.
// Reduce to [-pi/2, pi/2] before evaluating the sine series.
static float wave(double x) {
  constexpr double pi = 3.141592653589793;
  x = std::remainder(x, 2*pi);
  if (x > pi/2) x = pi-x;
  if (x < -pi/2) x = -pi-x;
  double t = -x*x;
  return float(x*(1+t/6*(1+t/20*(1+t/42*(1+t/72*(1+t/110*(1+t/156)))))));
}

// exp(-x)-1 by repeated doubling, retaining precision for tiny steps.
static double decay_delta(double x) {
  if (x >= 40) return -1;
  double t = -x / 65536;
  double y = t*(1+t*(.5+t*(1./6+t/24)));
  for (int i = 0; i < 16; ++i) y *= 2+y;
  return y;
}

// A compact quartic kernel softens individual samples without growing
// the two-voxel footprint. Normalize each axis to conserve optical area.
static void splat(Tree &tree, Tiles &grid, XYZ p, float h, float density) {
  int start[3];
  float w[3][4];
  for (int i = 0; i < 3; ++i) {
    float x = p[i] / h;
    if (!(std::abs(x) < 1e9f)) throw core::Error("smoke.coordinates","Dust outside grid coordinate range.","Move emitters within one billion voxel widths of the origin.");
    start[i] = int(std::floor(x)) - 1;
    float t = x - std::floor(x), sum = 0;
    for (int j = 0; j < 4; ++j) {
      float r = .5f * (j-1-t);
      float u = 1-r*r;
      sum += w[i][j] = u*u;
    }
    for (auto &value : w[i]) value /= sum;
  }
  // Split the footprint at leaf boundaries. Look up each tile only once.
  for (int i = 0, ie; i < 4; i = ie) {
    int x = (start[0]+i) & ~7;
    ie = std::min(4, x+8-start[0]);
    for (int j = 0, je; j < 4; j = je) {
      int y = (start[1]+j) & ~7;
      je = std::min(4, y+8-start[1]);
      for (int k = 0, ke; k < 4; k = ke) {
        int z = (start[2]+k) & ~7;
        ke = std::min(4, z+8-start[2]);
        Origin key{x,y,z};
        auto it = grid.lower_bound(key);
        if (it == grid.end() || it->first != key) {
          tree.leaf(key);
          it = grid.try_emplace(it, key);
        }
        auto &tile = it->second;
        for (int a = i; a < ie; ++a)
          for (int b = j; b < je; ++b) {
            int row = (start[0]+a-x)*64 + (start[1]+b-y)*8;
            float weight = density*w[0][a]*w[1][b];
            for (int c = k; c < ke; ++c)
              tile[row+(start[2]+c-z)] += weight*w[2][c];
          }
      }
    }
  }
}

Tiles Cloud::frame(const Settings &s, const Dust &d, std::vector<Event> events, const Solids &solids, int threads, uint32_t tick, Tree &tree) {

  const auto &m = effects::smoke_profiles[effects::smoke_material(d.material)];
  float dt = s.time_scale;
  if (d.amount == 0) return {};
  Dispersion basis(s.gravity);
  time += dt;
  particles.erase(std::remove_if(particles.begin(), particles.end(), [&](Particle &p) {
    p.age += dt;
    return p.age >= 5*m.life;
  }), particles.end());
  auto noise = [](core::Draws &uniform) {
    // Twelve centred uniforms approximate a unit normal.
    float value = -6;
    for (int i = 0; i < 12; ++i) value += uniform();
    return value;
  };
  for (const auto &e : events) {
    float count = 80 * e.yield;
    auto draws = [&](uint32_t particle) {
      return core::Draws(s.seed ^ d.random_key, 0, tick, e.ordinal, particle);
    };
    int n = int(count + draws(0)());
    float kick = std::min(5.f, 1.1f + .24f * e.speed);
    for (int k = 0; k < n; ++k) {
      if (particles.size() == particles.capacity()) {
        if (particles.size() >= 1u << 20)
          throw BudgetError("smoke.particles", allocated() + sizeof(Particle),
                            std::to_string(tree.budget.record) + " Smoke exceeds 1048576 live particles.");
        auto next = std::max<size_t>(1, 2*particles.size());
        tree.budget.check(next * sizeof(Particle));  // old storage lives through reserve
        auto previous = allocated();
        particles.reserve(next);
        tree.budget.add(allocated() - previous);
      }
      auto uniform = draws(k + 1);
      XYZ source = e.rim.empty() ? e.position : e.rim[size_t(uniform()*e.rim.size())];
      Particle p{source, e.velocity, 0, d.amount*m.area/80, m.fall * (.5f + uniform()), e.birth};
      auto dispersion = basis.world({noise(uniform), noise(uniform), noise(uniform)});
      for (int i = 0; i < 3; ++i) {
        // Start exactly at the source so the first sweep covers all dispersion.
        p.v[i] = std::clamp(p.v[i], -18.f, 18.f) + kick * dispersion[i];
        p.v[i] += basis.lift[i] * (.65f * kick);
      }
      particles.push_back(p);
    }
  }

  Tiles grid;
  float h = d.voxel;
  auto integrate = [&](size_t begin, size_t end) {
    for (size_t j = begin; j < end; ++j) {
      auto &p = particles[j];
      // Divergence-free shear waves at two scales. Integrate drag analytically
      // towards the local air velocity plus the gravitational terminal slip.
      float step = dt * (1-p.birth);
      float travel = -.27f * float(decay_delta(step / .27f));
      XYZ old = p.p, local = basis.local(old), shear;
      for (int i = 0; i < 3; ++i) {
        float a = local[(i+1)%3], b = local[(i+2)%3];
        shear[i] = .65f*wave(2*a + .8f*time + i) + .45f*wave((3*b - time) + 1.5707963267948966)
                     + .32f*wave(7*a - 5*b + 2*time);
      }
      auto eddy = basis.world(shear);
      for (int i = 0; i < 3; ++i) {
        float target = d.turbulence * eddy[i] + s.gravity[i] * (p.settling / 9.81f);
        p.p[i] += target*step + (p.v[i]-target)*travel;
        p.v[i] += (target-p.v[i]) * (travel/.27f);
      }
      if (!solids.move(old, p.p, p.v, dt, p.birth)) p.area = 0;
      p.birth = 0;
    }
  };
  // Independent trajectories, then accumulate in particle order for replay.
  size_t n = particles.size();
  size_t jobs = std::min<size_t>(threads, 1+n/8192);
  std::vector<std::future<void>> workers;
  for (size_t i = 1; i < jobs; ++i)
    workers.push_back(std::async(std::launch::async, integrate, n*i/jobs, n*(i+1)/jobs));
  integrate(0, n/jobs);
  for (auto &worker : workers) worker.get();
  particles.erase(std::remove_if(particles.begin(), particles.end(),
                                 [](const Particle &p) { return p.area == 0; }), particles.end());
  for (auto &p : particles) {
    splat(tree, grid, p.p, h, p.area * float(1 + decay_delta(p.age/m.life)) / (h*h*h));
  }
  return grid;
}
}
