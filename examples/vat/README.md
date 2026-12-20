# Play the tower with one mesh

See the [game engine guide](../../docs/game-engines.md) for format limits and tested players.

Install the Physika wheel and Blender extension. Run from the repository root with fresh
output names. The first command builds and bakes the [tower](../tower-split). The Blender
adapter reads the baked object matrices and scaled local geometry because Blender caches
do not contain standalone render meshes. It is specific to this fixed set of rigid objects.

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- tower-split physika
blender -b --disable-autoexec renders/tower-split/physika/scene.blend --python-exit-code 1 -P examples/vat/tower.py
python examples/vat/tower.py
godot --path examples/vat/godot -- "$PWD/tower.vat"
```

Standalone users can instead run `physika export shot.vsim --vat tower.vat`.
See the [format and cloth workflow](../../python/README.md#vertex-animation-textures-for-game-engines).
All players use the same mesh and two EXRs. Disable texture compression, sRGB, resizing,
mipmaps, streaming, alpha processing and mesh compression. Keep UV0 and positions in
float32. Use point filtering, clamp and all four channels including negative values.
Set mesh bounds to encompass the manifest min/max after converting both corners into
engine space and taking componentwise minima and maxima. Keep the mesh transform at identity. Rigid pieces share the origin in the rest mesh.
Preserve distinct UVs at coincident vertices when importing.

## Godot 4

The project loads the GLB and EXRs directly from disk. Press play via the command above.
For a render test on a Linux machine without a display, use a virtual X server with OpenGL.
Godot's dummy headless renderer skips shader execution.

```sh
xvfb-run -a godot --audio-driver Dummy --resolution 256x256 --path examples/vat/godot -- "$PWD/tower.vat" "$PWD/tower-probes"
```

The Blender script writes independent world positions of each body's first triangle corner at the
first, middle and last frames. The test runs the playback shader, projects those vertices
onto a 256² grid and counts pixels within 0.1 mm of the reference. Godot 4.4.1 with Mesa
llvmpipe passed all 60,543 tower comparisons. Across all 2,906,064 samples the EXR round
trip measured 0 mm maximum translation error and under 0.000004° rotation error including
quaternion normalization. The 6,727 × 432 textures need a device supporting at least
6,727 pixels per side. [Godot recommends 4,096 for broad portability](https://docs.godotengine.org/en/4.6/tutorials/3d/3d_rendering_limitations.html).
This tower targets desktop devices.

## Unity URP Shader Graph (setup only, untested)

1. Import mesh.glb with glTFast. The function assumes mirrored X and flipped V. Set EXR
   Max Size to 8192, NPOT scaling to None and platform format to RGBA Float. Check
   [SystemInfo.maxTextureSize](https://docs.unity3d.com/ScriptReference/SystemInfo-maxTextureSize.html)
   (Unity upper limit 16384) and RGBAFloat support. Check actual dimensions after import.
2. In a URP Lit graph add a Float precision Custom Function in File mode, source
   [Unity.hlsl](Unity.hlsl), name `PhysikaVAT`. Wire Texture2D inputs Positions and Directions
   to the EXRs, Vector3 Rest and RestNormal to object position and normal, Vector2 UV to UV0,
   and scalar Seconds to Time. For the tower use FPS 24, Frames 144 and Soft 0.
3. Connect Vector3 outputs Position and Normal to the vertex blocks. Apply the material to
   the mesh, set Renderer.localBounds from the converted bounds and disable static batching.
   For cloth set Soft to 1 and use the sample's FPS and frame count.

## Unreal Engine 5 material function (setup only, untested)

1. Import the GLB as a single static mesh with full precision UVs, Nanite off. The function
   assumes glTF (x,y,z) maps to local (−z,x,y) × 100 cm and V starts at the top. Check the
   importer basis and UV orientation before playback. Import the EXRs as linear full-float
   RGBA data and verify the cooked format and dimensions. Allow 8192 in the
   [device profile texture group](https://dev.epicgames.com/documentation/unreal-engine/texture-format-support-and-settings-in-unreal-engine).
   A 4096 clamp, half-float conversion or lost alpha invalidates this precision test.
2. Create a Material Function with a Custom expression. Paste [Unreal.hlsl](Unreal.hlsl),
   output Float3, additional output AnimatedNormal Float3. Add Texture Object inputs
   Positions and Directions, float2 UV from TexCoord0, float3 Rest and RestNormal from
   Pre-Skinned Local Position and Normal, and scalar Seconds from Time, FPS 24, Frames 144,
   Soft 0 (1 for cloth). Pass through both outputs with Function Output nodes.
3. In the parent material transform the returned local offset vector to world space for
   World Position Offset. Transform AnimatedNormal to world space through a Vertex
   Interpolator, normalize and connect to Normal with Tangent Space Normal off. Extend
   static mesh bounds for the motion and apply the material to the tower.
