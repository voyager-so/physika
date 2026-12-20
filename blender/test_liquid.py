"""Test the installed extension or pass a source build of liquid_study after --."""
import sys
from pathlib import Path
import bpy

binary = None
if "--" in sys.argv:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    binary = sys.argv[-1]
import physika as v
if binary:
    bpy.ops.wm.read_factory_settings(use_empty=True)
else:
    bpy.ops.wm.read_homefile(use_empty=True)
scene = bpy.context.scene
scene.frame_end = 3
bpy.ops.mesh.primitive_cube_add(size=.5,location=(0,0,.4))
pool = bpy.context.object
bpy.ops.mesh.primitive_cube_add(location=(0,0,-1))
floor = bpy.context.object
for material in ("water","honey","mud"):
    row = v.liquid(pool,material=material,voxel=.08)
    assert row["profile"]==v.help("liquid")["presets"][material]["profile"]
    assert v.intent()==[row]
bpy.ops.mesh.primitive_cube_add(size=.2,location=(0,0,.65))
crate = bpy.context.object
crate.keyframe_insert(data_path="location",frame=1)
crate.location.x = .2
crate.keyframe_insert(data_path="location",frame=3)
result = v.bake_liquid(row["name"],colliders=[floor,crate],executable=binary)
objects = bpy.data.collections[result["collection"]].objects
for tick in range(1,4):
    scene.frame_set(tick)
    visible = [o for o in objects if not o.hide_render and not o.hide_viewport]
    assert len(visible)==1 and len(visible[0].data.polygons)>0
    assert visible[0].data.attributes["liquid.foam"].domain=="POINT"
print("Liquid playback passed")
