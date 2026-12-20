# SPDX-License-Identifier: MIT OR Apache-2.0
import json
import math
import os
import shutil
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as directory:
    src, dst = (Path(directory)/name for name in ("input","output"))
    floor = (0,0,-1,0,5,5,1,0,0,0,0,0)
    # Free fall on a negative tile seam, plus a marker approaching the floor.
    src.write_bytes(struct.pack("<4f2I28f",.1,1e-6,1/24,1000,2,1,
                                -.8,0,2,1,0,0,0,0, .5,0,.023,1,0,0,-2,0, *floor))
    run = subprocess.run([sys.argv[1],src,dst],capture_output=True,text=True)
    if run.returncode==77:
        sys.exit(77)
    assert run.returncode==0,run.stderr
    data = dst.read_bytes()
    n,*p = struct.unpack("<I16f",data)
    assert n==2 and all(map(math.isfinite,p))
    assert abs(p[0]+.8)<.001 and abs(p[6]+9.81/24)<.01 and 1.98<p[2]<2
    assert p[10]>=.02 and p[14]>=-.01, p
    subprocess.run([sys.argv[1],src,dst],check=True)
    assert data==dst.read_bytes()

    # Two adjacent staggered samples carry opposite tangential velocities.
    # Quarter markers keep the pair below the pressure threshold. The
    # antisymmetric mode of this two-node Laplacian has eigenvalue 2/h².
    # The largest coefficient used to require 150 explicit substeps.
    h,dt=.02,.01
    for nu in (0.,.007,1.):
        pair=b"".join(struct.pack("<8f",h/2,k*h,1,.25,v,0,0,0)
                      for k,v in enumerate((.1,-.1)))
        src.write_bytes(struct.pack("<4f2I",h,nu,dt,1000,2,1)+pair+struct.pack("<12f",*floor))
        subprocess.run([sys.argv[1],src,dst],check=True)
        left,right=struct.iter_unpack("<8f",dst.read_bytes()[4:])
        expected=.1/(1+2*nu*dt/h**2)
        assert abs(left[4]-expected)<1e-5 and abs(right[4]+expected)<1e-5,(nu,left,right)
        assert abs(left[0]-h/2-expected*dt)<1e-6 and abs(right[0]-h/2+expected*dt)<1e-6
        assert abs(left[6]+9.81*dt)<1e-5 and abs(right[6]+9.81*dt)<1e-5

    # A subcell plate halfway between the two tangential samples
    # imposes a half-cell wall distance even with both centres outside.
    # Exchange moving and fixed roles. The same lost fluid impulse
    # acts on the plate, 20 cm above its centre, with reversed sign.
    for speed in (0.,.1):
        sheet=(0,h/2,.8,0,1,.001,1,0,speed,0,0,0)
        pair=b"".join(struct.pack("<8f",h/2,k*h,1,.25,.1-speed,0,0,0) for k in range(2))
        src.write_bytes(struct.pack("<4f2I",h,.02,dt,1000,2,1)+pair+struct.pack("<12f",*sheet))
        result=subprocess.run([sys.argv[1],src,dst],check=True,capture_output=True,text=True)
        left,right=struct.iter_unpack("<8f",dst.read_bytes()[4:])
        load=next(line.split() for line in result.stdout.splitlines() if line.startswith("TRACTION "))
        impulse,torque=float(load[2]),float(load[6])
        expected=1000*(h/2)**3*.25*(2*(.1-speed)-left[4]-right[4])
        assert math.isclose(impulse,expected,abs_tol=1e-8),(impulse,expected)
        assert math.isclose(torque,.2*expected,abs_tol=1e-8),(torque,expected)
        assert abs(left[4]-.05)<1e-5 and abs(right[4]-.05)<1e-5,(left,right)

    # Only one of the 16 patches on the adjacent y face is moving.
    # The x sample's owning centre is beyond the 1.22 h point query.
    plate=(-.375*h-.1*dt,.5*h,1+.375*h,0,.001,.001,.001,0,.1,0,0,0)
    src.write_bytes(struct.pack("<4f2I20f",h,.02,dt,1000,1,1,h/2,0,1,.25,0,0,0,0,*plate))
    subprocess.run([sys.argv[1],src,dst],check=True)
    marker=struct.unpack("<8f",dst.read_bytes()[4:])
    assert abs(marker[4]-.1/(1+32*1.22))<1e-5,marker

    # Mirror the patch and its velocity about the staggered x sample.
    # The two equally covered patches must exert no net shear.
    mirror=(h-plate[0],*plate[1:8],-.1,0,0,0)
    src.write_bytes(struct.pack("<4f2I32f",h,.02,dt,1000,1,2,h/2,0,1,.25,0,0,0,0,*plate,*mirror))
    subprocess.run([sys.argv[1],src,dst],check=True)
    marker=struct.unpack("<8f",dst.read_bytes()[4:])
    assert abs(marker[4])<1e-6,marker

    # Excess volume should generate the same expansion velocity when
    # distant spray forces a shorter step. Overfill a single wet cell.
    packet = b"".join(struct.pack("<8f", x, y, 1+z, 1, 0, 0, 0, 0)
                      for x in (-.025,.025) for y in (-.025,.025) for z in (-.025,.025))
    speeds = []
    for dt in (1/48,1/192):
        src.write_bytes(struct.pack("<4f2I",.1,0.,dt,1000,32,1) + packet*4 +
                        struct.pack("<12f",*floor))
        subprocess.run([sys.argv[1],src,dst],check=True)
        _,*first = struct.unpack_from("<I8f",dst.read_bytes())
        speeds.append(-first[4])
    assert min(speeds)>.01 and abs(speeds[0]-speeds[1])<.001,speeds

    # A high-weight isolated packet cannot exchange multiple cell
    # volumes with a neighbour merely because its density error is large.
    dense = b"".join(struct.pack("<8f", x, y, 1+z, 64, 0, 0, 0, 0)
                     for x in (-.025,.025) for y in (-.025,.025) for z in (-.025,.025))
    src.write_bytes(struct.pack("<4f2I",.1,0.,1/24,1000,8,1) + dense + struct.pack("<12f",*floor))
    subprocess.run([sys.argv[1],src,dst],check=True)
    water = list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    assert len(water)==8
    for marker in water:
        assert 0 < math.copysign(1,marker[0])*marker[4]/24 <= .1, marker

    # Sealed pair. The cell on the right is already full. Forcing
    # additional water into it collapses both markers onto the wall.
    h=.05
    walls=[]
    for a in range(3):
        for side in (-1,1):
            p=[h/2,0.,0.]
            p[a]+=side*(h if a==0 else h/2)+side*.05
            w=[1.,1.,1.]
            w[a]=.05
            walls.append((*p,0,*w,0,0,0,0,0))
    points=[(0,0,0,32,0,0,0,0),(.045,0,0,4,0,0,0,0),(.055,0,0,4,0,0,0,0)]
    src.write_bytes(struct.pack("<4f2I",h,0,.1,1000,3,6)
                    +b"".join(struct.pack("<8f",*q) for q in points)
                    +b"".join(struct.pack("<12f",*w) for w in walls))
    subprocess.run([sys.argv[1],src,dst],check=True)
    water = list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    assert len(water)==3 and abs(water[2][0]-water[1][0]-.01)<1e-5,water

    # Open the positive end and leave a full cell between the
    # overfilled donor and the free surface. It must transmit flow.
    walls.pop(1)
    points=[(0,0,0,16,0,0,0,0),(.05,0,0,8,0,0,0,0),(.1,0,0,6,0,0,0,0)]
    src.write_bytes(struct.pack("<4f2I",h,0,.02,1000,3,5)
                    +b"".join(struct.pack("<8f",*q) for q in points)
                    +b"".join(struct.pack("<12f",*w) for w in walls))
    subprocess.run([sys.argv[1],src,dst],check=True)
    water=list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    assert water[1][0]>.05 and water[2][0]>.1,water

    # The far end of a packed channel has only one outlet. More
    # upstream donors must not multiply the allowed outlet travel.
    points = [(i*h,0,0,64,0,0,0,0) for i in range(16)]
    src.write_bytes(struct.pack("<4f2I",h,0,.02,1000,len(points),5)
                    +b"".join(struct.pack("<8f",*q) for q in points)
                    +b"".join(struct.pack("<12f",*w) for w in walls))
    subprocess.run([sys.argv[1],src,dst],check=True)
    water=list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    assert len(water)==len(points) and 0 < max(q[4] for q in water)*.02 <= h

    # Balanced fill errors in adjacent layers should redistribute water
    # without lifting the surface. The thin tank has dry grid centres
    # immediately outside, separated from the pool by fully blocked faces.
    walls = [(0,0,-.1,0,2,2,.1,0,0,0,0,0)]
    for side in (-1,1):
        walls.extend([(.355*side,0,.5,0,.005,.4,.5,0,0,0,0,0),
                      (0,.355*side,.5,0,.4,.005,.5,0,0,0,0,0)])
    pool = []
    for x in range(-3,4):
        for y in range(-3,4):
            # At the wall only this fraction of the linear kernel is
            # accessible, including the 0.22-cell marker clearance.
            fraction = 1-.5*(.5+.22)**2 if max(abs(x),abs(y))==3 else 1.
            for z in range(1,7):
                fill = 1.1 if z==2 else .9*fraction if z==3 else 1.
                pool.append((.1*x,.1*y,.1*z,8*fill,0,0,0,0))
    src.write_bytes(struct.pack("<4f2I",.1,0.,1/24,1000,len(pool),len(walls))
                    + b"".join(struct.pack("<8f",*row) for row in pool)
                    + b"".join(struct.pack("<12f",*row) for row in walls))
    projection=subprocess.run([sys.argv[1],src,dst],check=True,capture_output=True,text=True)
    _,tick,error,discarded=next(line.split() for line in projection.stdout.splitlines()
                               if line.startswith("PROJECTION "))
    assert tick=="1" and float(error)<1e-3 and float(discarded)<1e-5,projection.stdout
    water = list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))[:len(pool)]
    assert sum(p[6] for p in water[1::6])/49 > .02
    assert abs(sum(p[6] for p in water[5::6])/49) < .005

    # A level surface through grid centres deposits exactly half fill.
    # Roundoff must not switch a column between ballistic and supported.
    # Put all five solid planes directly on grid centres as well.
    h=1/16
    # The imported domain instead places walls half a cell off-grid.
    # Corner marker support then clips along all three axes.
    for offset in (0,.5):
        span=range(-12-int(2*offset),12+int(2*offset))
        tank=[(0,0,-offset*h,0,1,1,h,0,0,0,0,0)]
        for sign in (-1,1):
            tank.extend([((7+offset)*h*sign,0,.5,0,h,1,.5,0,0,0,0,0),
                         (0,(7+offset)*h*sign,.5,0,1,h,.5,0,0,0,0,0)])
        water=b"".join(struct.pack("<8f",(x+.5)*h/2,(y+.5)*h/2,(z+.5)*h/2+(1-offset)*h,1,0,0,0,0)
                       for x in span for y in span for z in range(12))
        boxes=b"".join(struct.pack("<12f",*row) for row in tank)
        src.write_bytes(b"".join(struct.pack("<4f2I",h,1e-6,1/24,1000,len(water)//32 if not k else 0,len(tank))
                                 +(water if not k else b"")+boxes for k in range(12)))
        subprocess.run([sys.argv[1],src,dst],check=True)
        with dst.open("rb") as frames:
            for k in range(12):
                n,=struct.unpack("<I",frames.read(4))
                assert n*32==len(water)
                peak=max(math.hypot(*p[4:7]) for p in struct.iter_unpack("<8f",frames.read(32*n)))
                assert peak<.01,(k,peak)

    # A closing gap has no admissible normal push. Water must exit
    # at a free edge before the moving box meets the tank floor.
    # Also end the interval immediately after release. The departing
    # particle on the floor must not inherit the closing wall's speed.
    for speed in (1.44,.84):
        press=(0,0,.31,0,.25,.25,.25,0,0,0,-speed,0)
        src.write_bytes(struct.pack("<4f2I8f24f",.0625,0,1/24,1000,1,2,
                                    .08,.05,.025,.25,0,0,0,0,*floor,*press))
        subprocess.run([sys.argv[1],src,dst],check=True)
        n,*point=struct.unpack("<I8f",dst.read_bytes())
        assert n==1 and point[3]==.25 and point[2]>=0 and point[0]>.25,point
        assert point[6]>=-1e-5,point

    # The free edge can itself be a corner. Both the tank floor and
    # side must stop inward motion, independent of which is closest.
    side=(1.2725,0,0,0,1,5,5,0,0,0,0,0)
    src.write_bytes(struct.pack("<4f2I8f36f",.0625,0,1/24,1000,1,3,
                                .07,.05,.025,.25,.24,0,0,0,*floor,*press,*side))
    subprocess.run([sys.argv[1],src,dst],check=True)
    n,*point=struct.unpack("<I8f",dst.read_bytes())
    assert n==1 and abs(point[0]-.25875)<1e-5 and point[4]<=1e-5 and point[6]>=-1e-5,point

    # A free-slip wall blocks normal flow but does not absorb momentum
    # along it. Exercise both a buried stencil and a partially open face.
    for face in (0., -.0125):
        wall=(face-1,0,1,0,1,5,5,0,0,0,0,0)
        src.write_bytes(struct.pack("<4f2I20f",.1,0.,1/48,1000,1,1,
                                    face+.023,0,1,1,0,0,3,0,*wall))
        subprocess.run([sys.argv[1],src,dst],check=True)
        _,*drop=struct.unpack("<I8f",dst.read_bytes())
        vz=3-9.81/48
        assert abs(drop[6]-vz)<.001 and abs(drop[2]-1-(3+vz)/96)<.001,drop

    # Sweep the separator through the lattice, including a slab that
    # contains no centre. Translate the wall and both streams together.
    for offset, speed_x in ((.05,0.), (0.,0.), (.025,.2), (-.047,-.3)):
        slab=(offset,0,1,0,.005,5,5,0,speed_x,0,0,0)
        src.write_bytes(struct.pack("<4f2I28f",.1,0.,1/48,1000,2,1,
                                    offset+.027,0,1,1,speed_x,0,2,0,
                                    offset-.027,0,1,1,speed_x,0,-2,0,*slab))
        subprocess.run([sys.argv[1],src,dst],check=True)
        streams=list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
        assert len(streams)==2
        for speed,drop in zip((2,-2),streams):
            vz=speed-9.81/48
            assert abs(drop[6]-vz)<.001 and abs(drop[2]-1-(speed+vz)/96)<.001,(offset,drop)

    # Change collider layout and marker count across published frames.
    # Retired pages can shift in the allocation order. Unused
    # tails must never contribute stale markers or wall motion.
    def flight(extra):
        stream=bytearray()
        for tick in range(5):
            walls=[floor]
            if extra and tick in (1,3):
                walls.append((8,0,0,0,.1,.1,.1,0,0,0,0,0))
            stream.extend(struct.pack("<4f2I8f",.1,0.,1/24,1000,1,len(walls),
                                      -.3+tick*.6,0,2,1,0,0,0,0))
            for wall in walls:
                stream.extend(struct.pack("<12f",*wall))
        src.write_bytes(stream)
        subprocess.run([sys.argv[1],src,dst],check=True)
        with dst.open("rb") as f:
            for n in range(1,6):
                assert struct.unpack("<I",f.read(4))==(n,)
                markers=list(struct.iter_unpack("<8f",f.read(n*32)))
                assert len(markers)==n and all(m[3]==1 and m[6]<0 for m in markers)
            assert not f.read()
        return dst.read_bytes()
    assert flight(True)==flight(False)

    # A fast drop crosses more than one voxel in a projection interval.
    # Contact sampling must stop it on the upper side of a thin plate.
    plate = (0,0,-.025,0,1,1,.025,0,0,0,0,0)
    src.write_bytes(struct.pack("<4f2I20f",.1,0.,1/24,1000,1,1,
                                0,0,.119,1,0,0,-4,0,*plate))
    subprocess.run([sys.argv[1],src,dst],check=True)
    _,*drop=struct.unpack("<I8f",dst.read_bytes())
    assert drop[2]>=.021 and drop[6]>=-.01,drop

    # A two-millimetre plate moving nearly a cell in one tick must
    # carry a slow marker on its original side, even between grid sites.
    moving = (0,0,.011,0,1,1,.001,0,0,0,2.3,0)
    src.write_bytes(struct.pack("<4f2I20f",.1,0.,1/24,1000,1,1,
                                .2,.2,.052,1,0,0,0,0,*moving))
    subprocess.run([sys.argv[1],src,dst],check=True)
    _,*drop=struct.unpack("<I8f",dst.read_bytes())
    assert drop[2]>=.012+2.3/24+.021 and drop[6]>=2.29,drop

    # A deep initial overlap projects out of the seed tile.
    box = (0,.42,.42,0,.85,1,1,0,0,0,0,0)
    src.write_bytes(struct.pack("<4f2I20f",.1,.06,1/24,1000,1,1,
                                .42,.42,.42,1,0,0,0,0,*box))
    subprocess.run([sys.argv[1],src,dst],check=True)
    _,*drop=struct.unpack("<I8f",dst.read_bytes())
    assert drop[0]>=.871,drop

    # Six co-located high-speed samples exceed one signed face accumulator.
    src.write_bytes(struct.pack("<4f2I",1.,0.,.0001,1000,6,1)
                    + struct.pack("<8f",.5,0,2,1,100000,0,0,0)*6
                    + struct.pack("<12f",*floor))
    run = subprocess.run([sys.argv[1],src,dst],capture_output=True,text=True)
    assert run.returncode and "liquid.transfer" in run.stderr and "transfer overflow" in run.stderr,run.stderr
    assert not dst.read_bytes()

    # Isolated drops at fractional lattice positions. FLIP velocity alone
    # can hide a vanished deposit, so also check PIC displacement directly.
    for mass, offset in ((2.8/4096,0.),(.4/4096,.021),(1e-6,.047),(1e-9,-.013)):
        start=(offset,.31*offset,1-.79*offset)
        velocity=(.4,-.73,5.17)
        src.write_bytes(struct.pack("<4f2I20f",.1,0.,1/48,1000,1,1,
                                    *start,mass,*velocity,0,*floor))
        subprocess.run([sys.argv[1],src,dst],check=True)
        _,*drop=struct.unpack("<I8f",dst.read_bytes())
        assert math.isclose(drop[3],mass,rel_tol=1e-7)
        for a,speed in enumerate(velocity):
            expected=speed-(9.81/48 if a==2 else 0.)
            assert abs(drop[4+a]-expected)<.001,drop
            assert abs(48*(drop[a]-start[a])-(speed+expected)/2)<.001,drop

    # A nearly empty corner must not drag an isolated fast drop even when
    # the face mass rounds to zero but the remaining corners participate.
    src.write_bytes(struct.pack("<4f2I20f",.1,0.,.001,1000,1,1,
                                -.049988,0,1,4001*2**-44,20,0,0,0,*floor))
    subprocess.run([sys.argv[1],src,dst],check=True)
    _,*drop=struct.unpack("<I8f",dst.read_bytes())
    assert abs((drop[0]+.049988)*1000-20)<.001,drop

    # Nonzero mass alone is insufficient: two mass quanta per x face
    # would round away all of a 0.2 m/s translation.
    src.write_bytes(struct.pack("<4f2I20f",.1,0.,1/48,1000,1,1,
                                0,0,1,4*2**-44,.2,0,0,0,*floor))
    run=subprocess.run([sys.argv[1],src,dst],capture_output=True,text=True)
    assert run.returncode and "momentum resolution" in run.stderr,run.stderr

    # A 41 cm tap delivers one 9 cm layer per tick. Include tiny
    # rejoined spray in the peak check: a mass average hides runaway drops.
    def pour(along_wall):
        h, dt, speed = .12, 1/24, 2.16
        walls = [(0,0,-.1,0,3,2,.1,0,0,0,0,0)]
        for side in (-1,1):
            walls.extend([(side*.43,0,.42,0,.05,.48,.42,0,0,0,0,0),
                          (0,side*.43,.42,0,.38,.05,.42,0,0,0,0,0)])
        if along_wall:
            walls.append((.26,0,1.5,0,.05,.48,.85,0,0,0,0,0))
        weight = .41**2*speed*dt/(98*(h/2)**3)
        packet = struct.pack("<4f2I",h,1e-6,dt,1000,98,len(walls))
        for x in range(7):
            for y in range(7):
                for z in range(2):
                    packet += struct.pack("<8f",(x-3)*.41/7,(y-3)*.41/7,2.05+(z-.5)*.045,
                                          weight,0,0,-speed,dt/2)
        packet += b"".join(struct.pack("<12f",*wall) for wall in walls)
        src.write_bytes(packet*64)
        subprocess.run([sys.argv[1],src,dst],check=True)
        head = 9.81*2.05 + .5*speed**2
        with dst.open("rb") as f:
            for tick in range(1,65):
                n, = struct.unpack("<I",f.read(4))
                energy = peak = mass = 0.
                for x,y,z,m,vx,vy,vz,age in struct.iter_unpack("<8f",f.read(n*32)):
                    if m<0:
                        continue
                    specific = 9.81*z + .5*(vx*vx+vy*vy+vz*vz)
                    energy += m*specific
                    mass += m
                    if age==0:
                        peak = max(peak,specific)
                assert math.isclose(mass,98*tick*weight,rel_tol=1e-5), (tick,mass)
                # Allow discretization error and local focusing at impact.
                assert energy <= 1.05*mass*head and peak < 4*head, (along_wall,tick,energy/mass,peak)
            assert not f.read()
    pour(False)
    pour(True)

    # A slow fountain near the ballistic turning point cannot use a
    # steady falling-jet contraction. Keep initial lateral motion zero.
    for speed in (.205,-.205):
        src.write_bytes(struct.pack("<4f2I",.05,1e-6,1/24,1000,100,1)
                        + b"".join(struct.pack("<8f",x*.025,y*.025,1,.34,0,0,speed,1/24)
                                   for x in range(10) for y in range(10))
                        + struct.pack("<12f",*floor))
        subprocess.run([sys.argv[1],src,dst],check=True)
        assert max(abs(p[a]) for p in struct.iter_unpack("<8f",dst.read_bytes()[4:])
                   for a in (4,5))<.01

    # Identical geometry under translation and alternating counterflow.
    # The latter spends relative kinetic energy on both spray and air.
    # Two detached parcels in still air. The smaller sphere has
    # more cross-section per unit water mass and slows faster.
    src.write_bytes(struct.pack("<4f2I36f",.1,0,1/48,1000,3,1,
                                0,0,.2,1,0,0,0,0,
                                -.2,0,1,.001,3,0,0,.1,
                                .2,0,1,.008,3,0,0,.1,*floor))
    subprocess.run([sys.argv[1],src,dst],check=True)
    _,small,large = struct.iter_unpack("<8f",dst.read_bytes()[4:])
    assert 0 < small[4] < large[4] < 3

    # A returning drop must join a thin sheet even when its smoothed
    # fill peaks below the upper edge of the launch band.
    layer = b"".join(struct.pack("<8f",x*.1,y*.1,1,.7,0,0,0,0)*8
                     for x in range(-1,2) for y in range(-1,2))
    src.write_bytes(struct.pack("<4f2I",.1,0,1/48,1000,73,1) + layer +
                    struct.pack("<8f12f",0,0,1,.005,0,0,-1,.2,*floor))
    subprocess.run([sys.argv[1],src,dst],check=True)
    assert struct.unpack_from("<8f",dst.read_bytes(),4+72*32)[7]==0

    def sheet(speed, air=0):
        seed = [(x*.05,y*.05,.6+z*.05,1,1,0,speed*(3 if (x+y)%2 else -3),0)
                for x in range(-5,6) for y in range(-5,6) for z in range(6)]
        if air:
            # The second marker expires in just one of the two takes.
            # Subsequent donors move rows without changing birth IDs.
            seed.insert(1,(0,0,.73,-air,0,0,0,-.1))
        with src.open("wb") as f:
            for k in range(6):
                f.write(struct.pack("<4f2I",.1,0,1/48,1000,0 if k else len(seed),1))
                if not k:
                    for row in seed:
                        f.write(struct.pack("<8f",*row))
                f.write(struct.pack("<12f",*floor))
        subprocess.run([sys.argv[1],src,dst],check=True)
        with dst.open("rb") as f:
            for k in range(6):
                n, = struct.unpack("<I",f.read(4))
                rows = list(struct.iter_unpack("<8f",f.read(32*n)))
                assert abs(sum(max(0,r[3]) for r in rows)-len(seed)+bool(air))<1.e-4
                if speed:
                    # No moving walls or inflow. Include recoil and the
                    # change in potential energy of all water parcels.
                    def mechanical(points):
                        return sum(r[3]*(.5*sum(v*v for v in r[4:7])+9.81*r[2])
                                   for r in points if r[3]>0)
                    assert mechanical(rows) <= mechanical(seed)
                if air and k==0:
                    assert (rows[1][3]<0)==(air>1.e-6)
                if air and k==1:
                    return [r for r in rows if r[3]>0]
                if not speed:
                    assert n==len(seed) and all(r[7]==0 for r in rows)
            if speed:
                assert any(r[3]>0 and r[7]>1/48 for r in rows)
                assert any(r[3]<0 and r[7]<0 for r in rows)
                assert any(r[3]<0 and r[7]>0 for r in rows)
                drops = [r for r in rows if r[3]>0 and r[7]>0]
                assert len({r[:3] for r in drops}) == len(drops)
                assert len({r[3] for r in drops}) > 1
                return dst.read_bytes(), sum(r[3] for r in drops), sum(
                    r[3]*sum(v*v for v in r[4:7]) for r in drops)
    sheet(0)
    strong = sheet(1)
    assert strong == sheet(1)
    weak = sheet(.5)
    assert strong[1]>weak[1] and strong[2]>weak[2]
    assert sheet(1,1e-8)==sheet(1,.001)

    # World tick 2 has no physical duration. The inlet must neither emit
    # nor integrate. Restart in a new process from that paused boundary.
    scene = Path(directory)/"scene"
    live, resumed = Path(directory)/"live", Path(directory)/"resumed"
    shutil.copytree(Path(__file__).with_name("break.vsim"),scene)
    manifest = scene/"manifest.json"
    spec = json.loads(manifest.read_text())
    spec["clock"]["spans"] = [dict(ticks=1,dt=d) for d in ("1/24","0","1/24")]
    spec["intent"] = [dict(kind="liquid",name="Feed",material="water",targets=["A"],
                           voxel=.1,profile=dict(density=1000,viscosity=1e-6),
                           x=1,y=0,z=2,sx=.2,sy=.2,sz=.1,vx=0,vy=0,vz=-2,inflow=1)]
    spec["schemas"]["liquid.0"] = [dict(name=k,type=t,roles=3,unit=u) for k,t,u in
                                    (("P","f32x3","m"),("v","f32x3","m/s"),("liquid.weight","f32",""),
                                     ("liquid.area","f32","m2"),("liquid.age","f32","s"),("liquid.phase","u32",""),
                                     ("liquid.id","u64",""))]
    # A valid but too-fast liquid interval must survive engine routing.
    failed = Path(directory)/"too-fast"
    spec["intent"][0].update(inflow=0,vz=-1000)
    manifest.write_text(json.dumps(spec))
    run = subprocess.run([sys.argv[2],scene,failed],capture_output=True)
    assert run.returncode
    error = json.loads((failed/"report.json").read_text())["error"]
    assert error["module"]=="liquid" and error["code"]=="liquid.interval", error
    assert "frame interval" in error["fix"] and "voxel" in error["fix"], error
    spec["intent"][0].update(inflow=1,vz=-2)
    manifest.write_text(json.dumps(spec))
    subprocess.run([sys.argv[2],scene,live,"--checkpoint-every","1"],check=True)
    subprocess.run([sys.argv[2],live,resumed,"--resume","2"],check=True)
    # Overlapped Blender export must produce the identical take, including
    # the paused tick. A path is published only after export succeeds.
    exported = Path(directory)/"from export"
    path = str(scene).encode("utf8") if os.name == "nt" else os.fsencode(scene)
    subprocess.run([sys.argv[2],"export","liquid",exported,"--checkpoint-every","1"],
                   input=path+b"\0",check=True)
    for file in ("ticks/000003.json","packs/checkpoint-000003.pack","checkpoints/000003.json"):
        assert (live/file).read_bytes()==(exported/file).read_bytes(),file
    # The second request reuses both pipelines and dirty buffers. Compare
    # output and checkpoint bytes to the standalone process.
    repeated = [Path(directory)/name for name in ("worker1", "worker2")]
    requests = b"warm\0ready\0" + b"".join(b"export\0liquid\0" + str(out).encode("utf8") + b"\0" + path + b"\0"
                        for out in repeated)
    worker = subprocess.run([sys.argv[2],"--worker-v1"], input=requests, capture_output=True)
    assert not worker.returncode and worker.stdout.splitlines().count(b"END")==2, worker
    for out in repeated:
        for file in ("ticks/000003.json","packs/checkpoint-000003.pack","checkpoints/000003.json"):
            assert (live/file).read_bytes()==(out/file).read_bytes(),file
    aborted = subprocess.run([sys.argv[2],"export","liquid",Path(directory)/"aborted"],
                             input=b"",capture_output=True)
    assert aborted.returncode and b"cli.export" in aborted.stdout+aborted.stderr

    def markers(k):
        index = json.loads((live/"ticks"/f"{k:06}.json").read_text())
        return index["tables"]["liquid.0"]
    assert markers(0)["count"]==0 and markers(1)["count"]==64
    assert markers(2)["hash"]==markers(1)["hash"] and markers(3)["count"]==128
    for file in ("ticks/000003.json","packs/checkpoint-000003.pack","checkpoints/000003.json"):
        assert (live/file).read_bytes()==(resumed/file).read_bytes(),file

    # A translating refill exactly vacates a stratum per 1/40 second.
    # Check the source momentum and volume on two frame schedules, and
    # intercept a parcel between contact samples with a 0.2 mm sink.
    original=spec["intent"][0]
    source=dict(center=[1.023,0,2],size=[.05]*3,behavior="REFILL",velocity=[2,0,0])
    sink=dict(center=[1.055,0,2],size=[.0002,.5,.5],behavior="OUTFLOW",velocity=[0]*3)
    for k,dt,drain in ((1,"1/20",False),(2,"1/40",False),(1,"1/20",True)):
        live=Path(directory)/f"budget-{k}-{drain}"
        spec["clock"]["spans"]=[dict(ticks=k,dt=dt)]
        spec["intent"]=[dict(kind="liquid",name="Feed",material="water",targets=["A"],
                             voxel=.1,profile=original["profile"],bounds=[[-5]*3,[5]*3],
                             boxes=[source,sink] if drain else [source])]
        manifest.write_text(json.dumps(spec))
        subprocess.run([sys.argv[2],scene,live],check=True)
        assert markers(0)["count"]==1
        assert markers(k)["count"]==(2 if drain else 4*k+1),markers(k)
        if not drain:
            def column(name,fmt):
                for block in markers(k)["columns"][name]:
                    with (live/"packs"/(block["pack"]+".pack")).open("rb") as f:
                        f.seek(block["offset"])
                        yield from struct.iter_unpack(fmt,f.read(block["bytes"]))
            mass=[m for m, in column("liquid.weight","<f")]
            momentum=sum(m*v[0] for m,v in zip(mass,column("v","<3f")))
            # Each contact sample rounds the world position to float32.
            assert math.isclose(sum(mass),3,rel_tol=1e-5),mass
            assert math.isclose(momentum,6,rel_tol=1e-5),momentum
        balance=json.loads((live/"report.json").read_text())
        assert balance["liquid_escaped_kg"]==0
        assert math.isclose(balance["liquid_drained_kg"],.25 if drain else 0,abs_tol=1e-6)
        assert math.isclose(balance["liquid_admitted_kg"],.375,abs_tol=1e-6)
    # Tangential displacement matters on each inward face. An internal
    # seam has no area, even either side of a float32 velocity tie.
    spec["clock"]["spans"]=[dict(ticks=1,dt="1/40")]
    k=1
    for vy in (2-2**-22,2+2**-22):
        for tiles in (1,2):
            live=Path(directory)/f"oblique-{vy}-{tiles}"
            boxes=[dict(source,center=[1.023,(i+.5)*.1/tiles,2],
                        size=[.05,.1/tiles,.05],velocity=[2,vy,0]) for i in range(tiles)]
            spec["intent"][0]["boxes"]=boxes
            manifest.write_text(json.dumps(spec))
            subprocess.run([sys.argv[2],scene,live],check=True)
            balance=json.loads((live/"report.json").read_text())
            q=1000*(.1*.05*2+.05*.05*vy)
            assert math.isclose(balance["liquid_admitted_kg"],.25+q/40,rel_tol=1e-5),balance
            weights=[w for w, in column("liquid.weight","<f")]
            assert math.isclose(sum(weights)*.125,.25+q/40,rel_tol=1e-5)
            # x-face births originate on x=.998 at y=.025 or .075.
            births=list(column("P","<3f"))[2:]
            assert any(.998<x<1.023 and abs((y-.025)-(x-.998))<1e-5 for x,y,z in births),births
    # A narrow tile adjacent to a long one across a near-zero seam
    # must not contribute another upstream face after float rounding.
    live=Path(directory)/"unequal"
    spec["intent"][0]["boxes"]=[dict(source,center=[x+1e-7,2,2],size=[w,.05,.05])
                                for x,w in ((-.5,1),(.005,.01))]
    manifest.write_text(json.dumps(spec))
    subprocess.run([sys.argv[2],scene,live],check=True)
    balance=json.loads((live/"report.json").read_text())
    assert math.isclose(balance["liquid_admitted_kg"],2.5*(1.01+2/40),rel_tol=1e-5),balance
    # Reservoir and initial fill must both respect the fixture at tick 0.
    live=Path(directory)/"buried"
    spec["intent"][0]["boxes"]=[dict(source,behavior="RESERVOIR",center=[0,0,2],velocity=[0]*3)]
    manifest.write_text(json.dumps(spec))
    subprocess.run([sys.argv[2],scene,live],check=True)
    assert markers(0)["count"]==markers(1)["count"]==0
    assert json.loads((live/"report.json").read_text())["liquid_rejected_kg"]>0
    # A four-layer vertical source accelerates under gravity. Neither
    # its length nor its downstream vacancies multiply the inlet rate.
    live=Path(directory)/"nozzle"
    source.update(size=[.05,.05,.2],velocity=[0,0,-2])
    spec["intent"][0]["boxes"]=[source]
    spec["clock"]["spans"]=[dict(ticks=4,dt="1/30")]
    manifest.write_text(json.dumps(spec))
    subprocess.run([sys.argv[2],scene,live],check=True)
    for k in range(5):
        mass=sum(m for m, in column("liquid.weight","<f"))
        assert math.isclose(mass,4+4*k/3,rel_tol=1e-5),(k,mass)
    # The last half-step has two centroids with distinct flight
    # times. Their velocities must resolve the acceleration gradient.
    tips=sorted((p[2],v[2]) for p,v in zip(column("P","<3f"),column("v","<3f")))[-2:]
    assert tips[0][1]<tips[1][1]<-2, tips
    # The distal centroid crosses a thin drain during its birth step.
    # The original four markers are downstream and the last proximal
    # sample has yet to reach the drain. No new water can pass it.
    live=Path(directory)/"birth-drain"
    spec["intent"][0]["boxes"].append(dict(sink,center=[1.023,0,2.084],size=[.5,.5,.0002]))
    spec["clock"]["spans"]=[dict(ticks=1,dt="1/40")]
    manifest.write_text(json.dumps(spec))
    subprocess.run([sys.argv[2],scene,live],check=True)
    k=1
    mass=sum(m for m, in column("liquid.weight","<f"))
    heights=sorted(p[2] for p in column("P","<3f"))
    assert 4<mass<=4.5 and len(heights)==5 and heights[-1]>2.084,(mass,heights)
    spec["intent"]=[original]

    # Strike the fixture, pause with live spray and air, then resume
    # through compaction and re-entry. Every child has checkpoint state.
    spec["clock"]["spans"] = [dict(ticks=6,dt="1/24"),dict(ticks=1,dt="0"),dict(ticks=2,dt="1/24")]
    spec["intent"][0].update(voxel=.08,x=.25,z=3.25,sx=.8,sy=.8,sz=.55,vz=-4,inflow=0)
    manifest.write_text(json.dumps(spec))
    live,resumed = Path(directory)/"impact",Path(directory)/"impact-resumed"
    subprocess.run([sys.argv[2],scene,live,"--checkpoint-every","1"],check=True)
    phases = set()
    for block in markers(6)["columns"]["liquid.phase"]:
        with (live/"packs"/(block["pack"]+".pack")).open("rb") as f:
            f.seek(block["offset"])
            phases.update(p for p, in struct.iter_unpack("<I",f.read(block["bytes"])))
    assert phases=={0,1,2,3},phases
    assert markers(6)["hash"]==markers(7)["hash"]
    subprocess.run([sys.argv[2],live,resumed,"--resume","7"],check=True)
    for file in ("ticks/000009.json","packs/checkpoint-000009.pack","checkpoints/000009.json"):
        assert (live/file).read_bytes()==(resumed/file).read_bytes(),file

    # Exercise the same impact through the importer's opt-in profile.
    def impact(label, **settings):
        spec["intent"][0]["whitewater"] = dict(
            dict(types=7,trappedair=[5,20],wavecrest=[2,8],energy=[1,5],
                 sampling=[40,200],lifetime=[4,10],buoyancy=.5,drag=.6), **settings)
        manifest.write_text(json.dumps(spec))
        take = Path(directory)/label
        subprocess.run([sys.argv[2],scene,take],check=True,stdout=subprocess.DEVNULL)
        table = json.loads((take/"ticks/000006.json").read_text())["tables"]["liquid.0"]
        phases = set()
        for block in table["columns"]["liquid.phase"]:
            with (take/"packs"/(block["pack"]+".pack")).open("rb") as f:
                f.seek(block["offset"])
                phases.update(p for p, in struct.iter_unpack("<I",f.read(block["bytes"])))
        return phases, table["hash"]

    assert impact("defaults")==({0,1,2,3},markers(6)["hash"])
    disabled = impact("disabled",types=0)
    assert disabled[0]=={0}
    assert impact("below_threshold",energy=[999,1000])[0]=={0}
    assert impact("zero_rate",sampling=[0,0])[0]=={0}
    assert impact("expired",lifetime=[0,.01])==disabled
    for phase in (1,2,3):
        assert impact(f"only-{phase}",types=1<<(phase-1))[0]=={0,phase}
    assert impact("no_lift",buoyancy=0,drag=0)[1]!=markers(6)["hash"]

    # APIC keeps all three affine rows through a paused checkpoint,
    # including the donor permutation after drains and compaction.
    spec["intent"][0]["transfer"]="APIC"
    spec["schemas"]["liquid.0"].extend(
        dict(name="liquid.C"+a,type="f32x3",roles=2,unit="") for a in "xyz")
    manifest.write_text(json.dumps(spec))
    live,resumed = Path(directory)/"affine",Path(directory)/"affine-resumed"
    subprocess.run([sys.argv[2],scene,live,"--checkpoint-every","1"],check=True)
    assert markers(6)["hash"]==markers(7)["hash"]
    subprocess.run([sys.argv[2],live,resumed,"--resume","7"],check=True)
    for file in ("ticks/000009.json","packs/checkpoint-000009.pack","checkpoints/000009.json"):
        assert (live/file).read_bytes()==(resumed/file).read_bytes(),file
