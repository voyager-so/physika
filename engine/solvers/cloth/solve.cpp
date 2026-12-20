// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solve.h"
#include "solvers/deformable/solve.h"
#include "world/field_record.h"
#include <algorithm>
#include <fstream>
#include <map>
#include <queue>
namespace {
using namespace physika;
using namespace core;
using namespace deformable;
void check(bool ok, int line) {
  if (!ok)
    throw std::runtime_error("cloth input or capacity error at line " +
                             std::to_string(line));
}
#define CHECK(x) check(bool(x), __LINE__)
void bake(std::istream &in, const std::filesystem::path &raw,
          Hash key, U target, U threads,
          std::filesystem::path folder, gpu::Session *session, int64_t &published) {
  U n, m, frames, bodies;
  float fps;
  U fields = 0;
  float shell = 0;
  U sheets = 1;
  in >> n;
  // A zero introduces a batch with a material and vertex range per sheet.
  bool batch = n == 0;
  if (batch)
    in >> sheets;
  // Extended batch carries per-vertex constraints and prescribed surfaces.
  bool mapped = batch && sheets == 0;
  U seams = 0;
  if (mapped)
    in >> sheets;
  if (batch)
    in >> n;
  if (mapped)
    in >> seams >> fields;
  CHECK(in && seams <= 3ull * n && fields <= 4096 &&
        uint64_t(n) * fields <= UINT32_MAX / 4);
  in >> m >> frames >> bodies >> fps;
  CHECK(in && n >= 3 && n <= 1000000 && m && m <= 2000000 && frames &&
        bodies <= 4096 && fps >= 1 && fps <= 1000000 && sheets &&
        sheets <= n / 3);
  // Standalone takes use zero to request a sweep at every elastic step.
  U quality = 0;
  if (mapped) {
    in >> quality;
    CHECK(in && quality <= 512 && (!quality || !bodies));
  }
  // Blender stores vertices and playback relative to the rest object,
  // but its analytic field records are in world space.
  Vec3 fieldOrigin{};
  if (quality && fields && (in >> std::ws).peek() == 'O') {
    in.get();
    for (auto &component : fieldOrigin)
      in >> component;
  }
  std::vector<Fabric> fabrics(sheets);
  std::vector<Pressure> pressure(sheets);
  std::vector<double> sheetMass(sheets);
  std::vector<float> entrainment(sheets);
  std::vector<U> sheetSize(sheets);
  std::vector<U> owner;
  for (U i = 0; i < sheets; ++i) {
    U size = n;
    if (batch)
      in >> size;
    auto &a = fabrics[i];
    in >> a.density >> a.stretch >> a.bend >> a.friction >> a.shell;
    a.selfGap = 2 * a.shell;
    if (mapped)
      in >> a.selfGap >> a.selfFriction >> a.entrainment >> a.pressure >> a.acceleration[0]
         >> a.acceleration[1] >> a.acceleration[2] >> a.diffusion >> a.backfaceCull >> a.drag;
    // Optional chamber row after the mapped material. Legacy standalone
    // pressure remains a prescribed normal traction in Pa.
    if (mapped && (in >> std::ws).peek() == 'P') {
      in.get();
      auto &load = pressure[i];
      in >> load.target >> load.scale >> load.density;
      CHECK(in && (load.target == -1 || load.target >= 0) && load.scale >= 0);
      // Blender scales the offset as well as the feedback. Without
      // feedback or hydrostatics, even an open sheet has a defined
      // normal traction. Reuse the prescribed-load path in Pa.
      if (std::abs(load.density) <= 1e-6f) load.density = 0;
      load.enabled = load.density != 0 ||
                     (load.scale != 0 && (load.target < 0 || load.target > 1e-6f));
      if (!load.enabled) a.pressure *= load.scale;
    }
    CHECK(a.selfGap >= 0 && a.selfFriction >= 0 && a.entrainment >= 0 && a.drag >= 0);
    CHECK(in && size >= 3 && size <= n - owner.size() && a.density > 0 &&
          a.stretch > 0 && a.bend > 0 && a.shell > 0 && a.friction >= 0);
    entrainment[i] = a.entrainment;
    sheetSize[i] = size;
    owner.insert(owner.end(), size, i);
    shell = std::max(shell, a.shell);
  }
  CHECK(owner.size() == n);
  std::vector<Vec3> x(n), v(n);
  std::vector<float> w(n), spacing(n, std::numeric_limits<float>::max());
  std::vector<Node> nodes(n);
  std::vector<float> scale(n, 1), stretch(n, 1), bend(n, 1);
  std::vector<U> pin(n), faces(3 * m), offset, incident;
  std::vector<std::vector<U>> adj(n);
  auto xyz = [&](Vec3 &a) { in >> a[0] >> a[1] >> a[2]; };
  for (U i = 0; i < n; i++) {
    xyz(x[i]);
    xyz(v[i]);
    in >> pin[i];
    if (mapped)
      in >> nodes[i].goal >> scale[i] >> stretch[i] >> bend[i];
    CHECK(in && scale[i] > 0 && stretch[i] > 0 && bend[i] > 0 &&
          nodes[i].goal >= 0);
  }
  // Q carries two consecutive collision triangles and a single
  // compliance for both shear directions. Only perimeter edges bend.
  std::vector<U> diagonal(m, n);
  std::vector<float> shears;
  for (U t = 0; t < m; t++) {
    U *f = &faces[3 * t];
    if (diagonal[t] == n) {
      if (quality && (in >> std::ws).peek() == 'Q') {
        CHECK(t + 1 < m);
        in.get();
        float shear;
        in >> f[0] >> f[1] >> f[2] >> f[5] >> shear;
        CHECK(in && shear > 0 && f[5] < n && f[5] != f[1] &&
              f[5] != f[0] && f[5] != f[2]);
        shears.push_back(shear);
        f[3] = f[0];
        f[4] = f[2];
        diagonal[t] = f[1];
        diagonal[t + 1] = f[5];
      } else {
        in >> f[0] >> f[1] >> f[2];
      }
    }
    CHECK(in && f[0] < n && f[1] < n && f[2] < n);
    CHECK(owner[f[0]] == owner[f[1]] && owner[f[0]] == owner[f[2]]);
    for (U k = 0; k < 3; ++k)
      adj[f[k]].push_back(t);
  }
  // Label components before rounding positions into the integration
  // frame. Open components are marked after assembling their edges.
  std::vector<U> roots, closed(n, UINT32_MAX), patch;
  for (U i = 0; i < n; ++i) {
    if (closed[i] != UINT32_MAX) continue;
    closed[i] = i;
    patch.assign(1, i);
    for (U j = 0; j < patch.size(); ++j) {
      U v = patch[j];
      nodes[v].patch = i;
      for (U t : adj[v])
        for (U k = 0; k < 3; ++k) {
          U u = faces[3 * t + k];
          if (closed[u] == UINT32_MAX) {
            closed[u] = i;
            patch.push_back(u);
          }
        }
    }
    roots.push_back(i);
  }
  // Choose the grid from the first connected patch's bounds.
  // Build the rest metric in the integration frame because
  // rounding edges in a different frame preloads an unstressed fabric.
  // Use a power-of-two cell enclosing the patch's span. Snapping the
  // centre removes the large common translation without introducing
  // low bits from an unrelated vertex into every subtraction.
  Vec3 origin{};
  double span = 0;
  for (U k = 0; k < 3; ++k) {
    float lo = x[0][k], hi = lo;
    for (U i = 1; i < n; ++i) {
      if (closed[i] != 0) continue;
      lo = std::min(lo, x[i][k]);
      hi = std::max(hi, x[i][k]);
    }
    origin[k] = .5f * lo + .5f * hi;
    span = std::max(span, double(hi) - lo);
  }
  // Leave a collapsed sheet for the face-area diagnostic below.
  int exponent = 0;
  double fraction = std::frexp(span, &exponent);
  double cell = std::ldexp(1., exponent - (fraction == .5));
  for (U k = 0; k < 3; ++k) {
    float shift = float(std::round(origin[k] / cell) * cell);
    // A common origin must preserve every input coordinate on this
    // axis. A small patch near zero can otherwise collapse when the
    // first patch is far away. Zero always preserves the source bits.
    for (const auto &point : x)
      if (point[k] - shift + shift != point[k]) {
        shift = 0;
        break;
      }
    origin[k] = shift;
  }
  for (U i = 0; i < n; ++i) {
    nodes[i].rest = x[i];
    x[i] = sub(x[i], origin);
  }
  struct Side {
    U opposite, left, right, row;
    float area;
  };
  std::map<std::pair<U, U>, Side> sides;
  Distances distances(n), hinges(n);
  std::vector<Edge> membrane;
  auto structural = [&](U i, U j) {
    return membrane[sides.at(std::minmax(i, j)).row].compliance;
  };
  auto add = [&](U a, U b, float compliance) {
    float l = length(sub(x[a], x[b]));
    CHECK(l > 0);
    // Ramp the metric with zero endpoint speed. Duration proportional
    // to sqrt(strain) keeps peak strain acceleration at 6 / s² for
    // the cubic ramp regardless of shrink strength or tessellation.
    spacing[a] = std::min(spacing[a], l);
    spacing[b] = std::min(spacing[b], l);
    float ratio = .5f * (scale[a] + scale[b]);
    membrane.push_back({a, b, l * ratio, compliance, l, std::sqrt(std::abs(1 - ratio))});
  };
  auto area = [&](U i, U j, U k) {
    auto a = sub(x[j], x[i]), b = sub(x[k], x[i]);
    return .5f * length({a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
                          a[0]*b[1] - a[1]*b[0]});
  };
  float shear = 0, quadArea = 0;
  U quad = 0;
  for (U t = 0; t < m; t++) {
    U *f = &faces[3 * t];
    U fourth = n;
    if (diagonal[t] != n) {
      if (diagonal[t] == f[1]) {
        fourth = f[5];
        shear = shears[quad++];
      } else {
        fourth = diagonal[t - 1];
      }
    }
    auto &fabric = fabrics[owner[f[0]]];
    float faceArea = area(f[0], f[1], f[2]);
    if (diagonal[t] == f[1])
      quadArea = faceArea + area(f[0], f[2], fourth);
    float mass = fabric.density * faceArea / 3;
    if (!(mass > 0))
      throw Error("cloth.degenerate", "Zero mass on triangle " + std::to_string(t),
                  "Remove degenerate faces or increase the mesh scale and density.");
    sheetMass[owner[f[0]]] += 3.0 * mass;
    for (U k = 0; k < 3; k++) {
      U i = f[k], j = f[(k + 1) % 3], z = f[(k + 2) % 3];
      w[i] += mass;
      auto [it, fresh] = sides.try_emplace(std::minmax(i, j), Side{z, z, z, U(membrane.size()), 0});
      auto &side = it->second;
      if (side.opposite >= n)
        throw Error("cloth.nonmanifold", "More than two faces share edge " +
                    std::to_string(i) + "-" + std::to_string(j),
                    "Split non-manifold edges before baking.");
      if (z == diagonal[t]) {
        CHECK(k == 2 ? fresh : (!fresh && t > 0 && side.opposite == diagonal[t - 1]));
        // Equal diagonal strain costs equal energy per cell area.
        // Normalize to unit compliance multiplier on a square.
        U p = fresh ? i : side.opposite, q = fresh ? j : z;
        float d = length(sub(x[p], x[q]));
        add(p, q, shear * (d*d / (2*quadArea)));
        if (!fresh) side.opposite = n;
        continue;
      }
      // Allocate half the cell area to each yarn in a parallel pair.
      // On triangles the three directions share two strain components.
      // Equating spring and membrane energy gives compliance C L²/A.
      side.area += diagonal[t] == n ? faceArea * (2.f/3) : quadArea * .5f;
      U left = z, right = z;
      if (diagonal[t] != n) {
        (diagonal[t] == i ? right : left) = fourth;
        if (j < i) std::swap(left, right);
      }
      if (fresh) {
        add(i, j, fabric.stretch * 2 / (stretch[i] + stretch[j]));
        side.left = left;
        side.right = right;
        continue;
      }
      side.opposite = n;
      // On a quad sample both ends of the shared edge. A triangle
      // contributes the same opposite point to both samples.
      U count = left != right || side.left != side.right ? 2 : 1;
      auto axis = sub(x[j], x[i]);
      float width = length(axis);
      auto foot = [&](U vertex, float &t) {
        auto r = sub(x[vertex], x[i]);
        t = (r[0]*axis[0] + r[1]*axis[1] + r[2]*axis[2]) / (width*width);
        for (U k = 0; k < 3; ++k) r[k] -= t*axis[k];
        return length(r);
      };
      for (U arm = 0; arm < count; ++arm) {
        U u = arm ? side.right : side.left;
        U v = arm ? right : left;
        if (u == v) continue;
        float p, q;
        float h = foot(u, p), g = foot(v, q);
        if (!(h > 0 && g > 0)) continue;
        // A radian of rotation displaces the intersection of the
        // unfolded chord and hinge by h*g/(h+g) metres.
        float fraction = h/(h+g), projection = p + fraction*(q-p);
        Vec3 gap{};
        for (U k = 0; k < 3; ++k)
          gap[k] = (x[u][k]-x[i][k]) + fraction*(x[v][k]-x[u][k]) - projection*axis[k];
        float lever = fraction*g;
        // Average the two one-sided curvatures. Their effective
        // width is the harmonic mean 2hg/(h+g) = 2*lever. An
        // arithmetic mean lets a wide panel soften a narrow seam.
        float compliance = fabric.bend * lever*lever * (4*lever) / (width * (bend[u]+bend[v]));
        float ratio = .25f * (scale[u] + scale[v] + scale[i] + scale[j]);
        float initial = length(gap);
        hinges.add({u, v, initial*ratio, compliance*count, initial, std::sqrt(std::abs(1-ratio)),
                    0, i, j, fraction, projection, .2f*lever},
                   pin[u] && pin[v] && pin[i] && pin[j]);
      }
    }
  }
  // A closed surface can carry hoop tension without anchors. Determine
  // its load paths and contact clock from connectivity, even at zero load.
  // An unmatched edge opens the entire component. Each closed shell
  // has its own root for containment, even on a shared collider mesh.
  std::vector<bool> open(n);
  for (auto &[pair, side] : sides) {
    if (side.opposite != n) open[closed[pair.first]] = true;
    if (side.area == 0) continue;
    auto &edge = membrane[side.row];
    // Once yarn crimp is taken up, a tensile projection must leave
    // at most the available slack. Shear diagonals and seams have no
    // yarn limit. Only structural edges own tributary area.
    // Equal energy per rest area at lock-up, calibrated to 5% at
    // 1.25 MN/m. Compliant materials can extend further.
    edge.limit = .05f * std::sqrt(edge.compliance / 8e-7f);
    edge.compliance *= edge.initial * edge.initial / side.area;
  }
  for (auto &root : closed)
    if (open[root]) root = UINT32_MAX;
  std::vector<Edge> stitches;
  Distances sewing(seams ? n : 0);
  for (U k = 0; k < seams; ++k) {
    U a, b;
    // Untagged pairs in saved takes end after b. The next number
    // belongs to another edge or the first motion sample.
    float maxForce = 0;
    if ((in >> std::ws).peek() == 'S') {
      in.get();
      in >> maxForce;
    }
    in >> a >> b;
    CHECK(in && maxForce >= 0 && a < n && b < n && a != b && owner[a] == owner[b]);
    // Close with zero endpoint speeds and peak relative acceleration g.
    float l = length(sub(x[a], x[b]));
    stitches.push_back({a, b, 0, fabrics[owner[a]].stretch, l, std::sqrt(6.f * l / 9.81f)});
    stitches.back().maxForce = maxForce;
    sewing.add(stitches.back(), quality && pin[a] && pin[b]);
    // A prescribed pair cannot pull either panel into contact.
    if (!pin[a] || !pin[b]) {
      ++nodes[a].partners;
      ++nodes[b].partners;
    }
  }
  bool shells = std::any_of(roots.begin(), roots.end(),
                            [&](U i) { return closed[i] != UINT32_MAX; });
  Distances perimeter(shells ? n : 0);
  for (auto e : membrane) {
    auto &phase = e.limit && closed[e.a] != UINT32_MAX ? perimeter : distances;
    phase.add(e, quality && pin[e.a] && pin[e.b]);
  }
  std::vector<bool> dynamicSheet(sheets);
  for (U i = 0; i < n; i++) {
    CHECK(w[i] > 0);
    if (!pin[i]) dynamicSheet[owner[i]] = true;
    // Blender specifies a mass per vertex, including hems and corners.
    if (quality) w[i] = sheetMass[owner[i]] / sheetSize[owner[i]];
    w[i] = pin[i] ? 0 : 1 / w[i];
    offset.push_back(incident.size());
    incident.insert(incident.end(), adj[i].begin(), adj[i].end());
  }
  offset.push_back(incident.size());
  // Visit structural neighbours in incident face order. Diffusion
  // counts both copies of interior edges and omits prescribed ends.
  // Tension needs the complete path, including its hard attachment.
  auto adjacent = [&](U i, auto visit) {
    for (U face : adj[i])
      for (U k = 0; k < 3; ++k) {
        U j = faces[3 * face + k];
        if (i == j) continue;
        if (diagonal[face] != n && diagonal[face] != i && diagonal[face] != j)
          continue;
        visit(j);
      }
  };
  for (U i = 0; i < n; ++i) {
    offset.push_back(incident.size());
    if (!w[i]) continue;
    adjacent(i, [&](U j) {
      if (!w[j]) return;
      auto e = sub(x[i], x[j]);
      nodes[i].h2 = std::min(nodes[i].h2, e[0]*e[0] + e[1]*e[1] + e[2]*e[2]);
      incident.push_back(j);
    });
  }
  offset.push_back(incident.size());
  // Append counted partner lists after the face and diffusion ranges.
  // A vertex may be sewn to more than one other vertex at a junction.
  for (auto &node : nodes) {
    if (!node.partners) continue;
    U count = node.partners;
    node.partners = incident.size();
    incident.resize(incident.size() + 1 + count);
  }
  for (const auto &e : stitches) {
    if (pin[e.a] && pin[e.b]) continue;
    U i = nodes[e.a].partners, j = nodes[e.b].partners;
    ++incident[i];
    ++incident[j];
    incident[i + incident[i]] = e.b;
    incident[j + incident[j]] = e.a;
  }
  // Long-range attachments transmit tension directly to hard pins.
  // Find the shortest material path over structural edges, excluding
  // quad diagonals and seams. Springs along a path act in series.
  // A unilateral bound must allow both ends of a changing rest
  // metric, including a prescribed expansion (negative shrink).
  auto spanOf = [&](U i, U j) {
    return length(sub(x[i], x[j])) * std::max(1.f, .5f * (scale[i] + scale[j]));
  };
  using Path = std::pair<float, U>;
  std::priority_queue<Path, std::vector<Path>, std::greater<Path>> paths;
  std::vector<U> parent(n, n), settled;
  for (U i = 0; i < n; ++i) {
    if (pin[i] && dynamicSheet[owner[i]]) {
      nodes[i].anchor = float(i);
      nodes[i].span = 0;
      paths.emplace(0, i);
    }
  }
  while (!paths.empty()) {
    auto [distance, i] = paths.top();
    paths.pop();
    if (distance != nodes[i].span) continue;
    settled.push_back(i);
    adjacent(i, [&](U j) {
      if (pin[j]) return;
      float span = distance + spanOf(i, j);
      if (span >= nodes[j].span) return;
      parent[j] = i;
      nodes[j].span = span;
      nodes[j].anchor = nodes[i].anchor;
      nodes[j].compliance = nodes[i].compliance + structural(i, j);
      paths.emplace(span, j);
    });
  }
  // A stitched path is bounded from both ends. Seed the shortest
  // complete pin-to-pin paths, then propagate them once toward their
  // roots. Each ancestor sees the same ordering of complete lengths.
  std::vector<U> stitchOrder(stitches.empty() ? 0 : n, seams);
  for (U k = 0; k < seams; ++k) {
    // A hard pin-to-pin projection would bypass a finite spring force.
    const auto &e = stitches[k];
    if (e.maxForce > 0) continue;
    U a = e.a, b = e.b;
    if (nodes[a].anchor < 0 || nodes[b].anchor < 0 ||
        nodes[a].anchor == nodes[b].anchor)
      continue;
    float span = nodes[a].span + nodes[b].span;
    for (U side = 0; side < 2; ++side) {
      auto &node = nodes[a];
      if (span < node.farSpan) {
        stitchOrder[a] = k;
        node.farPin = nodes[b].anchor;
        node.farSpan = span;
        node.closure = e.initial;
      }
      std::swap(a, b);
    }
  }
  for (auto it = settled.rbegin(); it != settled.rend(); ++it) {
    auto &node = nodes[*it];
    if (node.farPin < 0 || pin[*it]) continue;
    auto &next = nodes[parent[*it]];
    // Preserve authored order when two branches have equal length.
    if (node.farSpan < next.farSpan ||
        (node.farSpan == next.farSpan && stitchOrder[*it] < stitchOrder[parent[*it]])) {
      stitchOrder[parent[*it]] = stitchOrder[*it];
      next.farPin = node.farPin;
      next.farSpan = node.farSpan;
      next.closure = node.closure;
    }
    node.farSpan -= node.span;
  }
  // Share tension between the two arms of an obtuse bend on
  // attached material. Closed shells can also carry tension.
  // On those, span only straight rest yarns (allowing relative
  // roundoff in the two lengths). A fold is free to shorten.
  Distances yarns(n);
  for (U i = 0; i < n; ++i) {
    if ((nodes[i].anchor < 0 && closed[i] == UINT32_MAX) || pin[i]) continue;
    std::vector<U> neighbors;
    adjacent(i, [&](U u) {
      if (std::find(neighbors.begin(), neighbors.end(), u) == neighbors.end())
        neighbors.push_back(u);
    });
    for (U a : neighbors)
      for (U b : neighbors) {
        if (a >= b) continue;
        float u = length(sub(x[i], x[a])), v = length(sub(x[i], x[b]));
        float chord = length(sub(x[a], x[b]));
        if (chord <= std::hypot(u, v)) continue;
        if (nodes[i].anchor < 0 && chord < .99999f*(u+v)) continue;
        float c = structural(i, a) + structural(i, b);
        float span = spanOf(i, a) + spanOf(i, b);
        yarns.add({a, b, span, c, span, 0, 1}, pin[a] && pin[b]);
      }
  }
  auto schedule = std::move(yarns).pack();
  // First-fit colouring may fill an earlier hole. Pack the phases
  // separately so shear and bending precede perimeter corrections
  // and structural rows cannot reopen the seam in the same step.
  for (auto *phase : {&hinges, &distances, &perimeter, &sewing}) {
    auto local = std::move(*phase).pack();
    schedule.edges.insert(schedule.edges.end(), local.edges.begin(), local.edges.end());
    schedule.counts.insert(schedule.counts.end(), local.counts.begin(), local.counts.end());
  }
  // With one XPBD sweep, control the stiffness-to-inertia ratio dt²/(m α).
  // Use the least step count that keeps it at most 100 on a typical patch
  // of each fabric. Below contact resolution use the two-shell footprint.
  float minShell = shell;
  U baseSteps = std::max(1u, U(std::ceil(720 / fps)));
  for (U i = 0; i < sheets; ++i) {
    if (!dynamicSheet[i]) continue;
    const auto &a = fabrics[i];
    minShell = std::min(minShell, a.shell);
    double patch = std::max(sheetMass[i] / sheetSize[i],
                            4. * a.shell * a.shell * a.density);
    double required = 1 / (fps * std::sqrt(100. * patch * a.stretch));
    baseSteps = std::max(baseSteps, U(std::ceil(std::min(512., required))));
  }

  for (U k = 0; k < 3; ++k)
    fieldOrigin[k] += origin[k];
  Model model{{std::move(x), std::move(v), std::move(w), std::move(spacing),
               std::move(pin), std::move(owner), std::move(nodes)},
              {std::move(faces), std::move(offset), std::move(incident),
               std::move(fabrics), std::move(dynamicSheet), std::move(closed), {}},
              std::move(schedule), frames, bodies, fields, quality,
              baseSteps, fps, shell, minShell, {}, {}, baseSteps, origin, fieldOrigin};
  buildChambers(model, pressure, diagonal);
  auto &surface = model.surface;
  auto cloth = [&](U i) { return model.isCloth(model.points.owner[i]); };
  if (std::any_of(roots.begin(), roots.end(), [&](U i) {
        return surface.closed[i] != UINT32_MAX && !cloth(i);
      }))
    for (U i : roots)
      if (cloth(i)) surface.patches.push_back(i);
  Source source;
  auto rotation = [&](Quat &q) {
    for (auto &x : q)
      in >> x;
  };
  source.collider = [&](Vec3 &position, Quat &orientation) {
    std::string kind;
    in >> kind;
    const bool open = kind == "SHELL";
    if (open)
      kind = "MESH";
    CHECK(kind == "BOX" || kind == "SPHERE" || kind == "MESH");
    U words = kind == "BOX" ? 3 : 1;
    if (kind == "MESH") {
      U tris;
      in >> tris;
      CHECK(in && tris && tris <= 1000000);
      words = 9 * tris;
    }
    Shape s{kind, 2, std::vector<float>(words)};
    for (auto &a : s.data) {
      in >> a;
      CHECK(in && (kind == "MESH" || a > 0));
    }
    xyz(position);
    rotation(orientation);
    CHECK(in);
    return Collider{std::move(s), open};
  };
  source.cursor = [&](Checkpoint &io) {
    int64_t cursor = in.eof() ? -1 : int64_t(in.tellg());
    io(cursor);
    if (io.reading()) {
      in.clear();
      if (cursor == -1)
        in.seekg(0, std::ios::end);
      else
        in.seekg(cursor);
      CHECK(in);
    }
  };
  source.sample = [&](Motion &motion) {
    for (U i = 0; i < sheets; ++i) {
      auto &a = model.surface.materials[i];
      xyz(a.wind);
      // Blender has separate isotropic air damping. Only an incident
      // wind field adds relative pressure, including when keyed on/off.
      // Scripted sheets carry their own entrainment coefficient.
      if (quality)
        a.entrainment = length(a.wind) > 0 ? entrainment[i] : 0.f;
      if (mapped)
        xyz(a.acceleration);
    }
    if (fields) {
      auto &batchFields = motion.fields;
      for (U i = 0; i < fields; ++i) {
        Field field{};
        in >> field.type >> field.shape >> field.falloff >> field.side
           >> field.inverse_square >> field.global >> field.seed;
        for (auto &x : field.origin) in >> x;
        for (auto &x : field.axis) in >> x;
        for (auto r : {&field.distance, &field.radial})
          in >> r->minimum >> r->maximum >> r->power;
        in >> field.fps >> field.weight >> field.strength >> field.damping
           >> field.flow >> field.size >> field.noise;
        CHECK(in && field.fps >= 1 && !field.host_sampled() &&
              field.type != "GRID" && !field.stride() && field.inverse_square >= 0 &&
              field.inverse_square <= 1 && field.global >= 0 && field.global <= 1);
        if (field.type == "TURBULENCE")
          for (auto &entry : field.permutation) {
            U value;
            in >> value;
            CHECK(in && value <= 255);
            entry = static_cast<unsigned char>(value);
          }
        world::append_field(batchFields, field, 0, 0);
      }
    }
    for (U i = 0; i < n; ++i)
      if (model.points.pin[i] || model.points.nodes[i].goal > 0)
        xyz(motion.targets[i]);
    for (U i = 0; i < bodies; ++i) {
      xyz(motion.positions[i]);
      rotation(motion.rotations[i]);
    }
    CHECK(in);
  };
  deformable::solve(model, source, raw, key, target, threads, folder, session, published);
}
} // namespace

void physika::cloth::warm(gpu::Device &device) {
  deformable::warm(device);
}

void physika::cloth::solve(const Path &source, const Path &raw, const Path &folder,
                           uint32_t target, uint32_t threads, gpu::Session *session) {
  std::ifstream file(source, std::ios::binary);
  CHECK(file);

  // The world adds device, driver and adapter identity for GPU modules.
  std::string identity = std::string(PHYSIKA_BUILD) + "/";
  std::vector<char> chunk(1 << 20);
  while (file.read(chunk.data(), chunk.size()) || file.gcount()) {
    identity += hex(hash({chunk.data(), size_t(file.gcount())}));
  }
  CHECK(file.eof());
  auto key = hash({identity.data(), identity.size()});
  gpu::BusyRetry retries;
  gpu::Session recovery;
  int64_t published = -1;
  for (;;) {
    file.clear();
    file.seekg(0);
    try {
      bake(file, raw, key, target, threads, folder, session, published);
      return;
    } catch (const core::Error &e) {
      if (!retries.wait(e.code)) throw;
      if (!session) session = &recovery;
      session->discard();
    }
  }
}
