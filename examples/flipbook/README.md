# Motion-blended sprites

[Export the sheets](../../docs/game-engines.md#smoke-fire-and-dust). Treat **all**
PNGs as linear data, including beauty. Use bilinear filtering, clamp, no mipmaps,
no compression, no alpha dilation, no second premultiplication and no resizing.
Keep motion as ordinary RGB. A normal-map importer can discard or invert channels.
The samples use the grid, frame count and motion scale in `flipbook.json`.
The motion vector is measured in one tile's UVs per playback frame.

## Godot 4

Run at a square resolution with an absolute directory path.

```sh
godot --resolution 512x512 --path examples/flipbook/godot -- "$PWD/atlas"
xvfb-run -a godot --audio-driver Dummy --resolution 128x128 --path examples/flipbook/godot -- "$PWD/atlas" verify
```

The viewer loads PNG bytes directly, bypassing import transforms. For particles
use the same ShaderMaterial on GPUParticles2D, set `particle_age` true and use
a square sprite with full UVs. Leave animation in the process material disabled.
Set lifetime to frames / fps and enable particle repetition for a looping effect.
The shader reads normalized lifetime from INSTANCE_CUSTOM.y. The example drives
the same shader on a rectangle with a frame clock so it can stop at exact times.

The verification command needs a real renderer, including under a virtual display.
It compares both sides of every frame boundary and the final hold or wrap. It
also renders the midpoints with motion disabled and requires a change in alpha,
so use moving, visible gas. A still or completely transparent clip will fail.

## Unity Shuriken (Built-in pipeline, unrun)

Create a material with [Physika/Flipbook](Unity.shader). Assign Beauty and
Motion, set Grid XY to columns and rows, then set Frames, Motion scale and Loop.
Use a Linear project. Disable sRGB and Alpha Is Transparency on both textures.
In Particle System Renderer select Billboard, the material and Custom Vertex
Streams in order Position, Color, UV, AgePercent. Check the inspector packs UV
in TEXCOORD0.xy and age in TEXCOORD0.z. Disable Texture Sheet Animation because
the shader selects both cells. Use white start color and a lifetime of frames / fps.

## Unreal Niagara (unrun)

Create an Unlit, AlphaComposite sprite material. Use [this HLSL](Unreal.hlsl)
in a Custom expression returning Float4. Connect Texture Object parameters
Beauty and Motion with sRGB disabled, TexCoord 0 as UV, Grid as float2, and
scalar Frames, Tile (pixels), Scale (motion_scale) and Loop (0 or 1).
Connect RGB to Emissive Color and A to Opacity. Multiply both by particle
opacity for fades.

Drive Frame with a Niagara Dynamic Material Parameter from the continuous
Particles.SubImageIndex (normalized age times Frames). Keep the Sprite Renderer
Sub Image Size at 1×1 and turn off built-in Sub UV Blending. The expression
does the SubUV lookup and vector warp together and needs the full local UV.
For all engines, verify the first tile is top left and smoke rises before
applying lighting or tint.
