# Smoke and fire

## Smoke and fire (Preview)

Compare a short bake with Mantaflow before rendering the full sequence.
Keep the same material, camera and exposure. Check these differences.

- Flames can differ in brightness, height and flicker.
- Smoke can rise at a different speed and leave a denser or thinner wake.
- Fireballs can show separate bright cores or fade early. The panel warns
  about one-shot fuel, animated inflow switches and the explosion preset.

The original Fluid setup remains available for a Mantaflow bake.
For smoke, check `pk.help("smoke")["known_differences"]`. For fire, read `pk.help("fire")["known_differences"]` in Python.

For Blender Quick Smoke or an existing Fluid domain use [Bake with Physika](bake-with-physika.md).
For a new effect choose a source below. Save the project before the bake
and keep its volume folders beside it after saving.

## Choose the source

- **Fracture dust.** Call `v.smoke(wall)` on the original fractured mesh
  or a rigid root with a breakable Fixed bond. Breaks and impacts feed
  `concrete_dust` by default. Choose `wood_dust`, `glass_dust` or
  `debris_dust` for wood, glass or mixed rubble. A stationary unbroken
  mesh won't make a continuous plume. Use a gas inflow for that.
- **Fire.** Use a small rigid mesh named Wick in a saved scene with a rigid
  body world. Enable Animated for a prescribed path. Fuel follows the origin,
  so keep it exposed. An origin buried inside a solid can block emission.
  Try several small outlets for a broad source.

Start with a free rigid cache. Before rebaking, call `v.clear()`. If the scene
has baked cloth, the first call removes cloth playback. Call it again to
free the rigid cache.
Save as `fire.py` and run `blender -b --disable-autoexec wick.blend --python-exit-code 1 -P fire.py`
on a working copy. For the standalone API, see [Declare effects](standalone.md#declare-effects).

```python
import bpy, physika as v
wick = bpy.data.objects["Wick"]
v.fire(wick, material="wood", voxel=.05, start=0, duration=0, wind_x=1)
print(v.bake())
bpy.ops.wm.save_mainfile()
```

Try `campfire`, `torch` or `house_fire` for a specific source.
Choose `wood` for a sustained burn, `gasoline` for a faster fuel feed,
`candle` for a small low-soot source or `explosion` for a burst. Omit
`duration` for the explosion preset's 0.12-second pulse. Zero means continuous.
Pressure can load nearby bodies. Check the break events before relying on a
burst to fracture anything.

## Outflow masks

A fully covered outflow cell removes incoming smoke, heat and fuel while
letting the carrier pass through. A partial mask gives the fraction removed
per second of exposure. A parcel in a 50% mask retains half after one second
and a quarter after two, regardless of how the bake is split.

## Inflow temperature or heating rate?

Use an **inflow temperature** when gas enters at a known temperature.
For example, a 393 K inlet replenishes a 100 K contrast above 293 K.
It does not add another 100 K every time the solver samples it. Mantaflow
imports keep this behavior, including for additive smoke and fuel.

For a continuous, absolute mesh fuel inlet, the prescribed velocity
vector also controls how much gas enters. The solver uses the projected
inlet area and the speed through it to carry fuel, smoke and heat into
the pressure solve. Moving the mesh carries the nozzle along without
increasing this flow. Additive inlets already specify rates.

Use **heat_rate** for a burner or heater that keeps supplying power to gas
in its footprint. In Blender use `v.fire` or in standalone Python use
`scene.fire`. Set `amount=0` to supply heat without fuel.

```python
scene.fire(heater, amount=0, heat_rate=120_000, voxel=.05)
```

At full weight this supplies 120,000 W/m³, initially 100 K/s in ambient
air. Each substep adds power times active seconds divided by the local
volumetric heat capacity at the start of the substep. Overlapping heaters
use the same carrier density, even when an inlet resets temperature.
Combustion uses the same capacity, 1,200 J/(m³ K)
at 293 K and scaled by 293/T in hotter gas. Smoke density measures light
extinction and does not set the carrier mass.

For a prescribed temperature rise use `heat_rate_k_s` instead. The power
then follows the local gas density. For example, `heat_rate_k_s=1100`
adds 45.83 K in five 1/120 s steps at full weight before cooling and
transport. Both forms follow the source mask and active interval.

For continuous mesh or particle inflows, put one rate on each
`flows[]` record beside `sample`. Keep `sample[11]` at 293 K for heating
alone. A temperature target and a heater can also act together. Single
deposits, sinks and fracture dust do not take a heating rate.

## Fuel, heat and lift

The fuel field is in kg/m³. A full charge uses 0.08 kg of fuel per
cubic metre of ambient air (1.2 kg/m³ at a 15:1 air-to-fuel mass ratio).
For example, a 1,793 K flame target gives a 1,500 K rise per charge in
ambient air, or 22.5 MJ/kg. A source expressed in charges per second
therefore needs a factor of 0.08 to give kg/(m³ s). Keep existing mass
inputs as authored. The Mantaflow importer converts each unit of
`fuel_amount` to one charge. Each unit of `burning_rate` consumes 2.5
charges per simulated second, up to the available fuel.
Additive inflows divide the charge by the simulated seconds per frame.
Smoke temperature, flame ignition and maximum flame temperature all use
100 K per unit above 293 K. The inlet uses Temperature Difference.
The square root of the transported reaction coordinate sets flame intensity.
Playback interpolates from Minimum to Maximum above 0.01 intensity and
outputs zero temperature below that threshold or at it. Smoke and heat
can persist after the flame goes out. Dissolve affects both, leaving fuel alone.

The point candle supplies 3.5 × 10⁻⁶ m³/s at 1 kg/m³. Its 1,750 K
target corresponds to 21.855 MJ/kg, giving about 77 W of available
chemical power. This matches the heat budget of the taper in the
[NIST candle study](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=861302)
using the solver's fuel yield. The earlier preset supplied about 1.31 kW.
Use `amount=60/3.5` to reproduce that feed rate.

Unmixed vapour burns as it mixes with air. Turbulence adds
`4 × turbulence / (swirl_size × d²)^(1/3)` per second to the still-air
mixing rate. Here `d` is the RMS distance heat diffuses along one axis
in one burn time at the target temperature, capped at the swirl size.
Refining the grid leaves this turnover time unchanged. Adjacent cells
exchange heat through their open face area with air conductivity evaluated at the
face temperature. Conductive heating and cooling enter the same pressure
step as combustion. A hotter parcel needs less
energy for the same temperature rise. Heating expands the gas and
cooling contracts it. Products lose heat through mixing, exponential
cooling and thermal radiation, which increases rapidly with temperature.

In a 293 K atmosphere, the thermal acceleration opposite gravity is
`heat_lift × |gravity| × (T − 293 K) / 293 K`. A hotter parcel has
less mass for the same volume, so the lift continues to increase above
ignition. Imported domains use `2.93 × beta / L` for `heat_lift`,
where `L` is the longest side of the domain in metres.

## Map Houdini Pyro controls to Physika

| What you want to adjust | What to change |
| --- | --- |
| Voxel size | `voxel` in metres, 0.005 to 1 for fire and 0.01 to 1 for smoke. Start coarse. Reduce it to resolve thin obstacles and small outlets. |
| Sourcing | `amount` scales dust optical area or fuel supply. In fire, `start` and `duration` use seconds from take start and seconds of feeding, respectively. |
| Wind and turbulence | Fire takes world `wind_x`, `wind_y`, `wind_z`. Both effects take `turbulence` in m/s. Start with wind alone to check direction. |
| Combustion and dissipation | Select a material. Inspect burn, heat, cooling and soot in the fire profile, or fall and life in the dust profile. These are preset data. Pass only keys listed under `parameters` in CLI help. |
| Disturbance and shredding | Use `disturbance` for smoke or fire and `shredding` for fire. Both take m/s². |

Use `physika help fire --json` and `physika help smoke --json` with the
matching wheel. Clear playback before rebaking. Repeating the same kind
and record name updates the declaration.

## Check lighting before rebaking

Preview a representative bright frame in Cycles. Keep the view transform
fixed. Lower Color Management exposure until the flame core shows variation,
then check an unlit frame at the same exposure. If the environment gets too
dark, adjust **Emission** on the generated volume group instead. Adjust
**Extinction** for smoke opacity. These shading changes need no new simulation.
Imported domains reuse their own material. Check its volume connections first.

## GPU and cloud workers

Smoke, fire and dust require Metal on macOS or Vulkan on Linux and Windows.
There is no CPU gas solver. A combined bake can succeed with `gas_skipped`
true. Inspect warnings even on exit zero.

> Skipped smoke, fire and dust because no usable GPU was found. A Metal or Vulkan GPU is required.

Rigid bodies, fracture and debris still run. Check GPU access under the
actual worker account. Run the [pre-warm script](standalone.md#pre-warm-gpu-workers)
at image build on matching hardware or at worker startup. Keep the Vulkan
cache across jobs, repeat after driver or wheel changes and warm imported
flows with a small domain bake. A skipped bake doesn't warm the worker.


## Check standalone VDB export

Run this as `python live.py` with the wheel installed. The short take checks
the pipeline. With no impact or broken bond, expect empty density grids.

```python
import physika as pk
s = pk.Scene(substeps=2)
block = s.box("Block", position=(0, 0, 1))
s.fracture(block, count=8, seed=7)
s.smoke(block, material="concrete_dust", voxel=.2)
s.bake("live.vsim", frames=3)
```

Inspect `live.vsim/report.json` for warnings, then run
`physika export-vdb live.vsim -o live --json`. Look for `live/dust.0/0000001.vdb`.
A successful copy alone cannot tell you whether gas ran.
