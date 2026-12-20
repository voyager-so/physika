# Bake the same scene with either engine

For standalone scenes see [Python](../docs/standalone.md). For game playback choose [animated glTF or vertex animation textures](../docs/game-engines.md).

[Install Physika](../README.md#install) in Blender 4.5 or later. Run from the repository root,
with Blender on your PATH. Both commands use the extension to build scenes that call its fracture API.
The native run uses Blender’s own rigid body solver and has no equivalent dust or debris pass.

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- tower-split physika --tiny
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- tower-split blender --tiny
```

Each command starts from an empty scene, runs the selected folder’s `scene.py`, saves a local
`scene.blend` and prints the same JSON it writes to `result.json`. The output goes under
`renders/<scene>/<engine>/`. Use `--output PATH` to choose a fresh root. Keep any dust directory with the bake.

**Remove `--tiny` for measurements or rendering.** Tiny runs cover four frames and reduce large
populations. The early snapshot checks playback before most impacts. For a full shot, `frame` is the
audit frame and `seconds` covers only the bake, including export and cache installation for Physika.
`engine_seconds` isolates the engine portion. See [measurement conditions](../docs/benchmarks.md).
`python3 examples/test_examples.py blender` runs every scene's tiny bake as a test.
The film timings are historical single runs on a shared machine. Solver revisions and CPU load matter.

## Choose a shot

| Folder | What to check | Camera views, default first |
| --- | --- | --- |
| [Tower split](tower-split/) | Pieces that sink before impact | wide |
| [Million dominoes](million-dominoes/) | Tiles past 45° | wide, macro |
| [Domino field](dominoes/) | Tiles at least 64° from upright | wide |
| [Avalanche](avalanche/) | Rock centres below −1 m | wide |
| [Supermarket](supermarket/) | Products that fall before contact | wide |
| [Bowling](bowling/) | Pins down in the final pose | wide, track, macro |
| [Earthquake](earthquake/) | Pier height before shaking | wide, macro |
| [Galton board](galton/) | Bearings in the bins | wide, macro |
| [Jenga](jenga/) | Blocks that drop over 10 cm | wide, macro |
| [Implosion](implosion/) | Highest deck fragment | wide, street, pier |
| [Rube Goldberg](rube-goldberg/) | Blocks displaced by the seesaw | follow, chain, mesh |
| [Dominoes logo](dominoes-logo/) | The painted spiral in the million-tile bake | wide, macro |
| [Agent demo](agent-demo/) | Bottom block height | wide, macro |

## Make the comparison

Use Blender 5.2.1 for the production camera scripts, Python 3.11+, FFmpeg with libx264, and
Pillow 10.1+ for tower labels and supermarket packaging. The supermarket uses the DejaVu Sans
and Serif bold fonts. Neither fonts nor Blender files are bundled. On systems without Avenir
Next the tower labels use Pillow’s default font. Set `BLENDER` to an absolute executable path
if needed. After two **full** bakes in a fresh output root, run

```sh
python3 examples/film.py renders/tower-split/blender
python3 examples/film.py renders/tower-split/physika
python3 examples/split.py renders/tower-split
```

The first two commands create PNG sequences and silent 24 fps MP4s. The last makes `split.mp4`
with Blender on the left. For another camera, append its name to the film command. For example,
`python3 examples/film.py renders/bowling/physika track` follows the balls. Do not edit the baked
geometry or object names before rendering. Large shots write a temporary pose array next to the
frames. The million-tile array alone takes about 4.2 GB. CPU rendering can take hours.

## Sources and licence

The example scripts use the [MIT licence](../engine/LICENSE-MIT). Collision geometry is procedural
except for the five [avalanche](avalanche/) hulls derived from [Poly Haven](https://polyhaven.com/)
scans. Those scans and the render models, textures and environments listed in [assets.py](assets.py)
are [CC0](https://polyhaven.com/license). Only the film command downloads assets. It verifies SHA-256
before starting a separate Blender process with a temporary profile and automatic script execution
disabled. The [DejaVu fonts](https://dejavu-fonts.github.io/License.html) remain under their own terms.
