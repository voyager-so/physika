"""Exercise regular bake, replacement, inlet and clear in a disposable scene."""
import bpy, sys, tempfile
import numpy as np
from pathlib import Path
if "--" in sys.argv:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import physika as v
if "--" in sys.argv:
    v.ENGINE=Path(sys.argv[-1]).resolve()


# Factory settings disable the installed extension. Preserve its registration
# across both scenes while keeping source builds isolated from user settings.
def empty_scene():
    if "--" in sys.argv:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    else:
        bpy.ops.wm.read_homefile(use_empty=True)
    return bpy.context.scene


sc=empty_scene()
bpy.ops.mesh.primitive_cube_add(location=(0,0,-1))
floor=bpy.context.object
bpy.ops.rigidbody.object_add()
floor.rigid_body.type="PASSIVE"
floor.rigid_body.collision_shape="BOX"
bpy.ops.mesh.primitive_cube_add(size=.2,location=(.7,0,1))
bpy.ops.rigidbody.object_add()
bpy.context.object.rigid_body.collision_shape="BOX"
bpy.ops.mesh.primitive_cube_add(size=.45,location=(0,0,.6))
source=bpy.context.object
sc.rigidbody_world.point_cache.frame_end=4
with tempfile.TemporaryDirectory() as tmp:
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/"water.blend"))
    for inflow in (0,1):
        v.liquid(source,voxel=.08,vz=-2,inflow=inflow)
        # A script can resize the source immediately before export.
        width = .48 if not inflow else .45
        source.dimensions = (width,)*3
        result=v.bake()
        assert result["modules"]["liquid"]["records"]==1,result
        for tick in range(1,5):
            sc.frame_set(tick)
            visible=[o for o in sc.objects if o.get("physika_liquid") and not o.hide_render]
            assert len(visible)==int(tick>1 or not inflow),(tick,len(visible))
            for obj in visible:
                assert obj.data.attributes["liquid.foam"].domain=="POINT"
                import bmesh
                mesh = bmesh.new()
                mesh.from_mesh(obj.data)
                expected = width**2*(2*(tick-1)/24 if inflow else width)
                actual = mesh.calc_volume(signed=True)
                mesh.free()
                assert abs(actual-expected)<.02*expected,(tick,actual,expected)
        sc.frame_set(1)
        assert source.hide_render and source.hide_viewport
        # A later installation error must restore the old generation and
        # release every new frame, including its visibility action.
        class OneFrame:
            def box_instances(self, tick):
                return []

            def column(self, tick, table, key):
                if key == "liquid.id":
                    return np.array([1], "<u8")
                if key == "liquid.phase":
                    return np.zeros(1, "<u4")
                if key in ("P", "v"):
                    return np.zeros(3, "<f4")
                return np.array([float(key == "liquid.weight")], "<f4")

        def playback_ids():
            return [set(blocks.keys()) for blocks in (bpy.data.objects, bpy.data.meshes, bpy.data.actions)]

        before = playback_ids()
        try:
            with (v if "--" in sys.argv else v._addon).install_liquid(v.intent(), OneFrame(), sc, 1, 1):
                raise RuntimeError("abort liquid install")
        except RuntimeError as error:
            assert str(error) == "abort liquid install", error
        assert playback_ids() == before
        assert source.hide_render and source.hide_viewport
        v.clear()
        assert not source.hide_render and not source.hide_viewport
        assert not any(o.get("physika_liquid") for o in sc.objects)
import importlib
addon = v if "--" in sys.argv else v._addon
surface = importlib.import_module(addon.__name__+".liquid").surface
# Whitewater is persistent particle state. A velocity discontinuity
# alone must not shade the mesh or add water to it.
markers = np.array([[0,0,0,1,2+sign,0,0,0] for sign in (-1,1)],dtype="f")
for air in ([],[[0,0,.025,-.002,1,0,0,.2],[0,0,-.01,-.001,0,0,.24,-.1]]):
    mesh = surface(np.vstack((markers,air)) if air else markers,.1)
    assert not mesh.validate()
    foam = np.empty(len(mesh.vertices),"f")
    mesh.attributes["liquid.foam"].data.foreach_get("value",foam)
    assert (foam.max()>0)==bool(air)
    if air:
        assert [v.value for v in mesh.attributes["liquid.phase"].data][-2:]==[2,3]
    bm = bmesh.new()
    bm.from_mesh(mesh)
    assert abs(bm.calc_volume(signed=True)/(.05**3*2)-1)<.003
    bm.free()

with tempfile.TemporaryDirectory() as tmp:
    sample = np.vstack((markers,air,[[.1,0,.1,.015625,1,2,3,.5]]))
    ids = np.arange(5,dtype="u8")+0x1234ffffffff
    frame = bpy.data.objects.new("Export",surface(sample,.1,ids))
    path = Path(tmp)/"frame.npz"
    addon.export_liquid(frame,path)
    with np.load(path) as data:
        assert np.array_equal(data["id"],ids[2:])
        assert np.array_equal(data["phase"],[2,3,1])
        assert np.allclose(data["P"],sample[2:,:3])
        assert np.allclose(data["v"],sample[2:,4:7])
        assert data["triangles"].max()<len(data["vertices"])
        assert np.allclose(data["radius"][:2]**2*np.pi,[.002,.001])
        assert np.isclose(data["radius"][2]**3*4*np.pi/3,.015625*.05**3)

tiny = surface(np.array([[1/60]*3+[.008]]),.1)
assert len(tiny.polygons)
mixed = surface(np.array([[0.,0.,0.,1.],[1.,1.,1.,1e-6]]),.1)
assert len(mixed.polygons)>8
for weight in (1e-6,.05,.8):
    pair = surface(np.array([[1/60]*3+[weight],[1/60+.001,1/60,1/60,weight]]),.1)
    assert len(pair.polygons)>0
# The first two merge and their larger radius reaches the third.
cluster = surface(np.array([[0.,0.,0.,.001]]*2+[[.0096,0.,0.,.001]]),.1)
assert len(cluster.polygons)==8
coincident = surface(np.array([[1/60]*3+[1e-6]]*2),.1)
bm = bmesh.new()
bm.from_mesh(coincident)
assert abs(bm.calc_volume(signed=True)/(.05**3*2e-6)-1)<.001
bm.free()


# Disconnected droplets must not allocate a grid across empty space.
surface_module=importlib.import_module(addon.__name__+".liquid_surface")
reconstruct=surface_module.surface
class Plate:
    def box_instances(self, tick):
        q = np.float32(np.sqrt(.5))
        yield (1,2,3), (0,0,q,q), (-2,1,1), (5,.01,.25)
lo,hi=surface_module.box_colliders(Plate(),0)[0]
np.testing.assert_allclose(lo,[.99,-8,2.75])
np.testing.assert_allclose(hi,[1.01,12,3.25])
try:
    reconstruct(np.array([[.005,0,0,.008]]),.1,bounds=([0,-1,-1],[.01,1,1]))
except ValueError as error:
    assert "diameter" in str(error)
else:
    raise AssertionError("unresolved drop crossed the domain")
corner=np.array([[.11,.11,.01]])
project=surface_module._project
project(corner,np.array([[0.,0.,0.],[1.,1.,1.]]),
        [(np.array([-.01,-.01,-.01]),np.array([.2,.3,.3])),
         (np.array([.19,0.,0.]),np.array([.23,.18,.3]))])
assert np.allclose(corner,[[.2,.18,.01]])
trail=np.array([[.5*i]*3+[.008] for i in range(40)]+[[25.]*3+[1000.]])
vertices,faces=reconstruct(trail,.1)
assert np.ptp(vertices[:,0])>25 and len(faces)>40*8
a,b,c=(vertices[faces].astype(float)-25.).transpose(1,0,2)
assert abs(np.sum(a*np.cross(b,c))/6/(.05**3*trail[:,3].sum())-1)<.003
for samples in (3,8):
    far=np.array([[0.,0.,0.,.008],[11.,11.,11.,.008]])
    vertices,faces=reconstruct(far,.1,samples=samples)
    assert len(faces)==16 and np.ptp(vertices[:,0])>10
    wall=[(np.array([-.005,-1,-1]),np.array([.005,1,1]))]
    vertices,faces=reconstruct(np.array([[-.026,0,0,1],[.026,0,0,1]]),.1,samples=samples,solids=wall)
    assert np.min(abs(vertices[:,0]))>=.005-1e-6
    assert not np.ptp(np.sign(vertices[faces][:,:,0]),axis=1).any()
    vertices,faces=reconstruct(np.array([[0.,0.,.022,1.]]),.1,samples=samples,
                               bounds=([-1,-1,0],[1,1,1]))
    assert vertices[:,2].min()>=0
    a,b,c=vertices[faces].astype(float).transpose(1,0,2)
    assert abs(np.sum(a*np.cross(b,c))/6/.05**3-1)<.003


# Check a free body through native playback. A prescribed animation could
# pass a surface-only comparison without ever receiving a pressure load.
sc=empty_scene()
def box(location,scale,kind=None):
    bpy.ops.mesh.primitive_cube_add(location=location)
    obj=bpy.context.object
    obj.scale=scale
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    if kind:
        bpy.ops.rigidbody.object_add()
        rb=obj.rigid_body
        rb.type=kind
        rb.collision_shape='BOX'
        rb.use_margin=True
        rb.collision_margin=0
    return obj
box((0,0,-.1),(1,1,.1),'PASSIVE')
for sign in (-1,1):
    box((sign*.85,0,.5),(.1,1,.5),'PASSIVE')
    box((0,sign*.85,.5),(1,.1,.5),'PASSIVE')
pool=box((0,0,.3),(.74,.74,.3))
crate=box((0,0,.78),(.2,.2,.16),'ACTIVE')
v.float_box(crate,density=550)
assert abs(crate.rigid_body.mass-.4*.4*.32*550)<1e-4
sc.rigidbody_world.point_cache.frame_end=32
with tempfile.TemporaryDirectory() as tmp:
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/"float.blend"))
    v.liquid(pool,voxel=.075,vx=.25)
    v.bake()
    def track():
        for i in range(1,sc.rigidbody_world.point_cache.frame_end+1):
            sc.frame_set(i)
            yield tuple(crate.matrix_world.translation)
    heights=[p[2] for p in track()]
    trough=min(heights)
    assert .35<trough<.7 and max(heights[heights.index(trough):])>trough+.04, heights
    sc.frame_set(1)
    v.clear()
    # A centered light box must bob without picking up lateral thrust
    # from the discrete pressure quadrature in still water.
    v.float_box(crate,density=200)
    sc.rigidbody_world.point_cache.frame_end=80
    v.liquid(pool,voxel=.075)
    v.bake()
    still=np.asarray(list(track()))
    assert np.linalg.norm(still[:,:2],axis=1).max()<.02,still
    assert still[:,2].min()>.55 and np.ptp(still[:,2])>.04,still
    sc.frame_set(1)
    v.clear()
    v.float_box(crate,density=550)
    pool.location=(-.38,0,.35)
    pool.dimensions=(.7,1.48,.7)
    crate.location=(.12,0,.165)
    bpy.context.view_layer.update()
    sc.rigidbody_world.point_cache.frame_end=8
    v.liquid(pool,voxel=.075,vx=1.5)
    v.bake()
    x=[p[0] for p in track()]
    assert x[-1]>x[0]+.1, x
print("World liquid passed")
