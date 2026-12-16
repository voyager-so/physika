# SPDX-License-Identifier: MIT
import math
from settings import tiny
import bpy
from board import D, feed, pins, walls

n = 1 if tiny else 313
end = 673
s = bpy.context.scene
s.render.fps = 96
s.frame_end = end
b = bpy.ops
b.object.select_all(action="SELECT")
b.object.delete()


def body(shape, active=False):
    o = bpy.context.object
    b.rigidbody.object_add(type="ACTIVE" if active else "PASSIVE")
    r = o.rigid_body
    r.collision_shape = shape
    r.mass = 0.002105
    r.friction = 0.25 if active else 0.49
    r.restitution = 0.72
    r.use_margin = True
    r.collision_margin = 0
    r.linear_damping = 0.025
    r.angular_damping = 0.08
    r.use_deactivation = True
    r.deactivate_linear_velocity = 0.012
    r.deactivate_angular_velocity = 1.0
    return o


def duplicate(proto, xyz):
    o = proto.copy()
    s.collection.objects.link(o)
    o.location = xyz
    return o


for loc, size in walls:
    b.mesh.primitive_cube_add(size=1, location=loc)
    bpy.context.object.scale = size
    body("BOX")
b.mesh.primitive_cylinder_add(radius=0.006, depth=D, rotation=(math.pi / 2, 0, 0))
p = body("CYLINDER")
for i, (x, z) in enumerate(pins[:32] if tiny else pins):
    if i:
        duplicate(p, (x, 0, z))
    else:
        p.location = (x, 0, z)
b.mesh.primitive_uv_sphere_add(segments=8, ring_count=4, radius=0.004)
# use exact bounds
o = bpy.context.object

a = body("SPHERE", True)
balls = []
for i, loc in enumerate(feed(n)):
    if not i:
        a.location = loc
    balls.append(duplicate(a, loc) if i else a)
w = s.rigidbody_world
w.substeps_per_frame = 4
w.solver_iterations = 8
w.point_cache.frame_end = end
print("COUNT", len(w.collection.all_objects), flush=True)
