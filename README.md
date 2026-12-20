<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme-header-dark.png">
    <img alt="Physika by Voyager" src="docs/images/readme-header-light.png" width="600">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/physika/"><img alt="PyPI" src="https://img.shields.io/pypi/v/physika?label=PyPI&color=black"></a>
  <a href="https://github.com/voyager-so/physika/releases"><img alt="latest release" src="https://img.shields.io/github/v/release/voyager-so/physika?label=release&color=black"></a>
  <img alt="Blender 4.5+" src="https://img.shields.io/badge/Blender-4.5%2B-black?logo=blender&logoColor=white">
  <img alt="macOS, Linux, Windows" src="https://img.shields.io/badge/macOS%20%C2%B7%20Linux%20%C2%B7%20Windows-black">
  <a href="#licence"><img alt="licence: engine MIT or Apache-2.0, Blender add-on GPL-3.0" src="https://img.shields.io/badge/licence-MIT%20%2F%20Apache--2.0%20%C2%B7%20add--on%20GPL-black"></a>
  <a href="https://discord.com/invite/voyagerai"><img alt="Discord" src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white"></a>
  <a href="https://x.com/ravisparikh"><img alt="Follow @ravisparikh on X" src="https://img.shields.io/badge/X-@ravisparikh-black?logo=x&logoColor=white"></a>
</p>

<p align="center"><b>The free, open-source physics engine for AI agents, starting in Blender.</b></p>

<p align="center">
  Bake Blender Cloth with Physika. Simulate liquids, rigid bodies and fracture in Blender or Python.
  Smoke and fire are available in Preview.
</p>

<p align="center">
  <a href="#paste-this-into-your-agent">Get started</a> ·
  <a href="#examples">Examples</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="skills/physika/SKILL.md">Agent manual</a> ·
  <a href="python/README.md">Command line</a> ·
  <a href="https://discord.com/invite/voyagerai">Discord</a>
</p>

<p align="center">
  <a href="examples/tower-split"><img src="docs/images/hero.webp" width="800" alt="The same 20,175-piece building and wrecking balls baked twice. Left, the structure sags before impact in Blender. Right, it stands until impact in Physika."></a>
</p>

<p align="center">
  Same building, same wrecking balls. Watch the base before impact.
  <a href="examples/tower-split">Run the comparison</a>.
</p>

<a id="ways-to-use-physika"></a>

## Three ways to use Physika

| | Best for | Start |
| --- | --- | --- |
| **Agent or CLI** | Describe the shot or run a headless bake with [JSON reports](python/README.md) | [Copy the prompt](#paste-this-into-your-agent) or install the skill with `npx skills add voyager-so/physika` |
| **Blender** | Bake rigid bodies or import [Fluid domains](docs/bake-with-physika.md) and [Cloth modifiers](docs/cloth.md) | [Install the extension](#install) |
| **Plain Python** | Build a scene, resume a take and export USD, Alembic, [glTF or VAT](docs/game-engines.md) | [Bake a wall](docs/standalone.md) |

<!-- Insert approved release reel and stills here. -->

## Examples

After [installation](#install), try a four-frame bake. Change `physika` to `blender` for the built-in
solver or remove `--tiny` for the complete shot.

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- tower-split physika --tiny
```

<table>
<tr><td align="center" valign="top" width="33%"><a href="examples/million-dominoes"><img src="docs/images/gallery/million-dominoes.webp" width="260" alt="994,098 dominoes"></a><br><b>994,098 dominoes</b><br><a href="docs/benchmarks.md#million-dominoes">Branching chains</a></td><td align="center" valign="top" width="33%"><a href="examples/avalanche"><img src="docs/images/gallery/avalanche.webp" width="260" alt="100,000 rocks"></a><br><b>100,000 rocks</b><br><a href="docs/benchmarks.md#avalanche">Check terrain contact</a></td><td align="center" valign="top" width="33%"><a href="examples/implosion"><img src="docs/images/gallery/implosion.webp" width="260" alt="A 20-storey implosion"></a><br><b>A 20-storey implosion</b><br>7,448 pieces with dust and debris (experimental)</td></tr>
<tr><td align="center" valign="top" width="33%"><a href="examples/supermarket"><img src="docs/images/gallery/supermarket.webp" width="260" alt="2,376 products"></a><br><b>2,376 products</b><br><a href="docs/benchmarks.md#supermarket">Check shelf stability</a></td><td align="center" valign="top" width="33%"><a href="examples/galton"><img src="docs/images/gallery/galton.webp" width="260" alt="20,032 steel balls"></a><br><b>20,032 steel balls</b><br><a href="docs/benchmarks.md#galton-board">Galton board</a> through 748 pins</td><td align="center" valign="top" width="33%"><a href="examples/bowling"><img src="docs/images/gallery/bowling.webp" width="260" alt="5,151 pins"></a><br><b>5,151 pins</b><br><a href="docs/benchmarks.md#bowling">Pin collisions</a></td></tr>
<tr><td align="center" valign="top" width="33%"><a href="examples/earthquake"><img src="docs/images/gallery/earthquake.webp" width="260" alt="An earthquake"></a><br><b>An earthquake</b><br><a href="docs/benchmarks.md#earthquake">Watch the pier</a> before the quake</td><td align="center" valign="top" width="33%"><a href="examples/rube-goldberg"><img src="docs/images/gallery/rube-goldberg.webp" width="260" alt="A Rube Goldberg machine"></a><br><b>A Rube Goldberg machine</b><br>Gears, chains, ramps and dominoes</td><td align="center" valign="top" width="33%"><a href="examples/dominoes"><img src="docs/images/gallery/dominoes.webp" width="260" alt="145,408 dominoes"></a><br><b>145,408 dominoes</b><br><a href="docs/benchmarks.md#domino-field">Watch the wave</a></td></tr>
</table>

[All 13 examples and rendering instructions](examples/) · [Jenga](examples/jenga/) ·
[Dominoes logo](examples/dominoes-logo/) · [Agent demo](examples/agent-demo/)

## Paste this into your agent

> Make **[describe the shot and output]**. Write a script and verify a short bake first.
> Choose the workflow by output. For a local wheel, install it with dependencies in a fresh
> venv and use its Python and `physika` command throughout, in place of `uvx physika`.
>
> **Python exports** — Install `physika` (`physika[usd]` for USD). No Blender setup needed.
> Use `import physika as pk`, `scene = pk.Scene()`, `pk.help("export")` and
> `pk.help(module)` for standalone settings. Use metres, Z up and fresh paths.
> Run `take = scene.bake("shot.vsim", frames=48)`. Inspect `take.inspect()`.
> For campfire smoke use `scene.fire(wick, material="campfire", voxel=.05)` on a small exposed
> rigid origin and `take.export_vdb("volumes")`. For water use `scene.liquid(pool, voxel=.1)`
> on a stationary box, add a floor and walls, drop an active box with `scene.float_box(crate, density=500)` and
> call `take.export("shot.abc")` or `take.export("shot.usdc")`. For cloth use a separate scene,
> `scene.cloth(mesh, pins=[0, 1], wind=(5, 0, 0))` and `take.export("flag.vat")` for Godot
> shader playback. Direct GLB animation is rigid only. For a short single-file cloth GLB,
> sample the baked vertices into Blender shape keys, key their weights and export glTF morphs.
>
> **Blender projects** — Run `uvx physika install-blender` then `uvx physika doctor --json`.
> Use the reported executable as BLENDER with the same profile. Avoid factory resets.
> If Blender crashes at startup, check GPU access in the job environment before debugging the shot.
> Run `"$BLENDER" -b --disable-autoexec input.blend --python-exit-code 1 -P script.py`
> on a working copy. Omit input.blend for a new scene. Import `bpy` and `physika as v`.
> Save before baking. For existing Mantaflow gas **or liquid**, activate the domain and call
> `bpy.ops.physika.bake_gas()`. For an existing Cloth modifier use `bpy.ops.physika.bake_cloth()`.
> Check FINISHED and translation blockers. Use `v.help("mantaflow")` for domains.
>
> **New Blender destruction** — Match scene and rigid cache end frames. Leave the wall without
> a rigid body for material density. Use `v.fracture(wall, material="concrete", count=200)`,
> `v.debris(wall)` and `v.smoke(wall)`. Drive a rigid striker through it. Check `v.help("force")`
> for loads. Save, call `v.bake()`, verify breaks and gas, save again and inspect
> `v.preview([1, 24, 48], "stills")` for a 48-frame shot. Call `v.clear()` before rebaking.
> Read errors and their `fix`, check `gas_skipped` on combined bakes, and verify
> motion and output files before delivering the shot with its external caches.

Blender workflows need Blender 4.5+. Gas and liquids require Metal or Vulkan.
Small [Blender Cloth imports](docs/cloth.md#how-the-importer-chooses-a-device) can run on CPU.
[Agent manual](skills/physika/SKILL.md) · [Command line](python/README.md) · [Install by hand](#install)

## Why Physika

- **[Smoke and fire (Preview)](docs/smoke-fire.md).** Attach fuel to a moving object, time a burst
  or emit dust when a wall breaks. For an existing gas or liquid domain choose
  [Bake with Physika](docs/bake-with-physika.md) in Fluid settings and review the translation report.
  Without a usable GPU, combined bakes skip gas and continue rigid motion, fracture and debris.

- **Liquids.** [Drop a box into water](docs/standalone.md#bake-liquid) and let pressure push it back.
  Export changing meshes, spray, foam and bubbles to Alembic or USD.
- **Real destruction.** [Fracture](blender/README.md#fracture) concrete, stone, wood or glass into
  bonded pieces with detailed cut surfaces. Structures crack under their own weight, on their bearings or on impact.
  Breaks and impacts throw [chips](blender/README.md#chip-playback) and
  [dust](blender/README.md#volume-playback) that settle against the solids.
- **Renders without the add-on.** Blender stores rigid motion in the .blend. Geometry Nodes
  instances read chip motion from mesh caches and dust uses a Volume sequence.
  Send the .blend, debris and dust folders, cloth `.pc2` files and imported `physika_gas_*`
  folders together to the render farm. Include `physika_liquid_*` for imported liquids. [Make imported Volume paths relative](docs/bake-with-physika.md)
  before moving the project.
- **Control motion.** [Drive a body](docs/standalone.md#apply-forces) with forces and torque
  calculated every substep. Weld pieces into rigid compounds and read [impact events](engine/README.md#impact-events)
  to time sound or animation.
- **Cloth.** [Pin a flag](docs/cloth.md), set wind and bake several sheets together.
  Keep the PC2 files with the scene for playback.
- **Game engines.** [Play a GLB in Godot](docs/game-engines.md) or animate a single mesh
  with textures. Unity and Unreal shader examples are untested.
- **Built for agents.** Use `pk.help("bake")` in Python or `v.help("mantaflow")` in Blender.
  Read the suggested fix in CLI error reports with `--json`.
- **Free and open source.** [MIT or Apache-2.0 for the engine, GPL for the Blender add-on](#licence).
  Built on Jolt, the physics engine behind Horizon Forbidden West.

## The API

Start in a saved Blender scene with a mesh called Wall, a camera and a cache range covering frames 1–48.

```python
import bpy, physika as v
wall = bpy.data.objects["Wall"]

v.fracture(wall, material="concrete", count=200, seed=1)  # bonded pieces on Blender's rigid body settings
v.debris(wall)                                            # chips from the wall's breaks and impacts
v.smoke(wall)                                            # concrete dust from the same breaks
# For mixed rubble, use v.smoke(wall, material="debris_dust", voxel=.1)
bpy.ops.wm.save_mainfile()
report = v.bake()                                         # rigid motion, chips and dust together
bpy.ops.wm.save_mainfile()
v.preview([1, 24, 48], "stills")                          # PNGs to look at
v.help("smoke")                                           # parameters, units, ranges, presets, one example
```

By default, `v.fracture()` creates bonded rigid bodies immediately. In [impact mode](blender/README.md#breaking-on-impact),
the mesh stays intact until a strong enough collision during the bake. If the source already has an active
rigid body, the pieces share its total mass, even Blender’s default 1 kg. Otherwise the
material density sets their masses. Debris and smoke are recorded until `v.bake()`. Read the records with
`v.intent()`, delete one with `v.remove("smoke", "Wall")` and free a bake with `v.clear()`.
Mistakes come back as data:

```json
{"ok": false, "code": "smoke.unknown_key", "module": "smoke", "path": "voxle",
 "message": "Unknown smoke key 'voxle'. Did you mean 'voxel'?",
 "fix": "Valid keys are swirl_size, disturbance, sharpening, vorticity, amount, voxel, turbulence"}
```

The same works from a terminal: `uvx physika bake scene.blend --json` and
`uvx physika preview scene.baked.blend --frames 1,24,48 -o stills --json`.
[Agent manual](skills/physika/SKILL.md) · [Parameters and presets](blender/README.md#agent-api)

## Benchmarks

In development tests on Apple M2 Pro and NVIDIA L4, three 12 cm liquid scenes ran **1.9–2.4× as fast as Mantaflow**.
These are ratios of median solve and mesh times with prescribed motion. Startup matters on
short shots. On the L4 a 20-frame Quick Smoke bake took 1,508 ms immediately after install,
271 ms warm and 459 ms in Blender's native solver.
[See all six liquid comparisons, warm-up costs, Quick Smoke and cloth results](docs/benchmarks.md).

## Install

Blender 4.5+ on Apple Silicon (macOS 13+), Linux x64 (glibc 2.28+) or Windows x64.

**From PyPI.** Install into your Blender profile, check it and bake a saved scene:

```sh
uvx physika install-blender
uvx physika doctor --json
uvx physika bake scene.blend --json
```

The bake writes `scene.baked.blend`, refusing existing files unless you pass `--overwrite`. Use `-o result.blend` for
another destination or `--in-place` to replace the input. [Command line](python/README.md)

**In Blender.** Download your platform's extension ZIP and `dominoes.blend` from the
latest GitHub release. In Preferences → Add-ons → menu → **Install from Disk**, select the ZIP and
enable Physika. Open the scene, choose Scene Properties → Physika → **Bake**, then save.

[Build from source](blender/README.md#build-from-source)

## Limits

- Rigid bodies and destruction run on the CPU. Bake cloth separately. It cannot push rigid colliders back.
- Moving meshes collide as convex pieces, so gaps under about 1% of an object's size can close.
- Detailed cut surfaces affect rendering. Collision hulls stay simple. Chips bounce off solids and do not push them.
- Gas uses sparse grids. If a plume exceeds available tiles, increase voxel width.
- Keep external caches beside the .blend and use **Clear** before editing a baked scene.

[Coverage and differences from Blender](blender/README.md#coverage)

## Roadmap

Future work includes soft bodies, sand, snow and mud.

## Licence

Engine under [MIT](engine/LICENSE-MIT) or [Apache-2.0](engine/LICENSE-APACHE), your choice.
Blender add-on under [GPL-3.0-or-later](blender/physika/LICENSE). Example scripts under MIT.
[Licence summary](LICENSE) · [Third-party notices](engine/NOTICE)
