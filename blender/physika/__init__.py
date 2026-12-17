# SPDX-License-Identifier: GPL-3.0-or-later
import sys


def _start_fresh(namespace):
    """Enabling an add-on whose package is still imported, such as an earlier version disabled in this
    session (0.1.0 included), makes Blender reload only this file in place. Python would then hand back the
    earlier version's submodules and keep its names here, so start from what a fresh import has."""
    for name in [name for name in namespace if not name.startswith("__") and name not in {"sys", "_start_fresh"}]:
        del namespace[name]
    for name in [name for name in sys.modules if name.startswith(namespace["__name__"] + ".")]:
        del sys.modules[name]


_start_fresh(globals())
del _start_fresh

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import errno
import json
import os
import sys
from pathlib import Path
import subprocess
import tempfile
from queue import SimpleQueue, Empty
from threading import Thread
from time import perf_counter

import bpy
from bpy.app.handlers import persistent

from . import cache, debris as chips, dust, take, impact
from .records import debris, smoke, intent, remove, OWNERS
from .schema import Error, help, public
from .preview import preview
from .fracture import PHYSIKA_OT_fracture, fracture
from .export import bake_sizes, export, mib, root_slot

ENGINE = Path(__file__).parent / "bin" / {
    "darwin": "macos-arm64/physika_engine",
    "linux": "linux-x64/physika_engine",
    "win32": "windows-x64/physika_engine.exe",
}[sys.platform]
active_bake = None
last_report = None
_mesh_cache = None


@contextmanager
def bake_resources(scene, recorded=None, *, saving=False):
    try:
        yield
    except (MemoryError, OSError, RuntimeError) as exc:
        if isinstance(exc, Error) or str(exc).startswith("ERROR "):
            raise
        code = getattr(exc, "errno", None)
        memory = isinstance(exc, MemoryError) or code == errno.ENOMEM
        disk = code in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))
        file_limit = code == errno.EFBIG
        if isinstance(exc, RuntimeError):
            # Blender and OpenVDB can turn native I/O errors into text reports.
            message = str(exc).lower()
            disk = any(text in message for text in ("no space left on device", "disk full",
                                                    "not enough space on the disk", "disk quota exceeded"))
            file_limit = "file too large" in message
        if not (memory or disk or file_limit):
            raise
        world = scene.rigidbody_world
        frames = world.point_cache.frame_end - world.point_cache.frame_start + 1 if world else 0
        slots = sum(map(root_slot, world.collection.all_objects)) if world and world.collection else 0
        motion, cache_bytes, ram = bake_sizes(frames, slots, slots if recorded is None else recorded)
        if memory:
            detail = f"Out of memory during Blender bake. Poses and cache alone need about {mib(ram)} MiB."
            if str(exc):
                detail += f" {str(exc).rstrip('.')}."
            action = "Use fewer frames or bodies, or run with more memory."
        else:
            phase = "saving the .blend file" if saving else "writing the Blender bake"
            resource = "File size limit reached" if file_limit else "Out of disk space or disk quota"
            detail = f"{resource} while {phase}. Allow about {mib(cache_bytes if saving else motion + cache_bytes)} MiB for rigid bake data."
            action = ("Raise the file size limit or use fewer frames or bodies." if file_limit
                      else "Free disk space or use fewer frames or bodies.")
        raise Error("bake", "memory" if memory else "disk", f"{detail} {action}", action,
                    estimate={"bytes": ram if memory else cache_bytes if saving else motion + cache_bytes}) from exc


def executable():
    if not ENGINE.is_file():
        raise RuntimeError(f"Physika engine missing from the extension: {ENGINE}")
    if not os.access(ENGINE, os.X_OK):
        ENGINE.chmod(ENGINE.stat().st_mode | 0o100)
    return ENGINE


def shared_collections(scene):
    local = {scene.collection, *scene.collection.children_recursive}
    shared = set()
    for other in bpy.data.scenes:
        if other != scene:
            shared.update(other.collection.children_recursive)
    # Includes Empty and particle instances, Collection Info socket defaults, nested node groups,
    # collection inputs on Geometry Nodes modifiers and modifier operands.
    for collection, users in bpy.data.user_map(subset=local.union(bpy.data.collections)).items():
        if any(isinstance(user, (bpy.types.NodeTree, bpy.types.Object)) for user in users):
            shared.add(collection)
            shared.update(collection.children_recursive)
    # Particle settings also reference effector and collision filter groups, so count only the
    # collections they instance (whatever the possibly animated render mode).
    for settings in bpy.data.particles:
        if settings.instance_collection:
            shared.add(settings.instance_collection)
            shared.update(settings.instance_collection.children_recursive)
    return local, shared


def baked(scene):
    return bool(scene.rigidbody_world and scene.rigidbody_world.point_cache.is_baked)


def _check_scene(scene):
    if scene != bpy.context.scene or not scene.is_editable or bpy.context.mode != 'OBJECT':
        raise RuntimeError("Use the active editable scene in Object Mode")
    if active_bake is not None:
        raise RuntimeError("A bake is already running")
    if baked(scene):
        raise RuntimeError("Free the existing rigid body bake first")


@public("inspect", "Open the project in Blender.")
def inspect():
    """Describe saved declarations and current playback without running a solver."""
    scene = bpy.context.scene
    return dict(ok=True, intent=intent(), baked=baked(scene), resumable=False, take=None,
                outputs=_outputs(scene))


def _outputs(scene):
    return [dict(kind="smoke", name=o.get("physika_record"), object=o.name)
            for o in dust.generated(scene)] + [
            dict(kind="debris", name=name, object=o.name)
            for o in chips.generated(scene) for name in json.loads(o.get("physika_records", "[]"))]


@public("bake", "Use the active editable scene in Object Mode.")
def bake(scene=None):
    """Bake the active scene synchronously and return the report."""
    return bake_project(bpy.context.scene if scene is None else scene, None, None)


def bake_project(scene, destination, save):
    job = _Bake()
    job.destination = destination
    job.save = save
    try:
        _check_scene(scene)
        job.start_engine(bpy.context)
        while job.consume():
            pass
        return job.finish()
    except Error:
        raise
    except (ValueError, RuntimeError, OSError) as exc:
        raise Error("bake", "unsupported", str(exc), "Check the active scene and rigid body settings.") from exc
    finally:
        job.cleanup()


def _redraw_properties():
    # Modal cancellation changes operator polls without changing scene data.
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'PROPERTIES':
                area.tag_redraw()


class _Bake:
    completed = 0
    process = timer = temp = reader = sampler = None
    changed = False
    destination = save = None

    def start_engine(self, context):
        with bake_resources(context.scene):
            self.export_and_launch(context)

    def export_and_launch(self, context):
        global active_bake
        active_bake = self
        self.warnings = []
        self.start = perf_counter()
        self.scene = context.scene
        self.wm = context.window_manager
        if not bpy.data.filepath:
            raise RuntimeError("Save the .blend file before baking")
        engine = executable()
        # Budget the tile stream and VDBs together on the project drive.
        rows = intent()
        self.dust = [r for r in rows if r["kind"] == "smoke"]
        self.debris = [r for r in rows if r["kind"] == "debris"]
        project = (self.destination or Path(bpy.data.filepath)).parent if self.dust or self.debris else None
        self.temp = tempfile.TemporaryDirectory(prefix="physika-", dir=project, ignore_cleanup_errors=True)
        root = Path(self.temp.name)
        self.output = root / "result.vsim"
        impact.clear(self.scene)
        cache.restore_parents(self.scene)
        (self.objects, self.first, self.last, self.animated, self.names,
         host_fields, self.parents) = export(self.scene, root / "input.vsim", self.warnings.append, rows)
        if host_fields:
            from .fields import HostSampler
            self.sampler = HostSampler(self.scene, host_fields, self.first)
        # Drain the dependency updates caused by removing the sampling
        # scene before we start watching for edits during the modal bake.
        context.view_layer.update()
        self.exported = perf_counter()
        self.requests = SimpleQueue()
        self.progress = self.error = self.summary = None
        global _mesh_cache
        if _mesh_cache is None:
            _mesh_cache = tempfile.TemporaryDirectory(prefix="physika-mesh-")
        self.process = subprocess.Popen([engine, root / "input.vsim", self.output],
                                        env=dict(os.environ, PHYSIKA_MESH_CACHE=_mesh_cache.name),
                                        stdin=subprocess.PIPE if host_fields else subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.reader = Thread(target=self.drain)
        self.reader.start()

    def drain(self):
        # Only one SAMPLE can be outstanding. The engine waits for its reply.
        try:
            for line in self.process.stdout:
                if line.startswith(b"SAMPLE "):
                    self.requests.put(line)
                elif line.startswith(b"PROGRESS "):
                    self.progress = line
                elif line.startswith(b"WARNING "):
                    self.warnings.append(line[8:].decode(errors="replace").strip())
                elif line.startswith(b"ERROR "):
                    self.error = line.decode(errors="replace").strip()
                elif line.startswith(b"DONE "):
                    self.summary = line[5:]
        finally:
            self.requests.put(None)

    def consume(self, timeout=None):
        if self.timer and self.progress:
            completed = int(self.progress.split()[1])
            if completed != self.completed:
                self.completed = completed
                _redraw_properties()
        try:
            request = self.requests.get(timeout=timeout)
        except Empty:
            return None
        if request is None:
            return False
        with bake_resources(self.scene, len(self.objects)):
            self.process.stdin.write(self.sampler.reply(request))
            self.process.stdin.flush()
        return True

    def finish(self):
        self.process.wait()
        if self.process.returncode:
            if self.error:
                if self.error.startswith("ERROR {"):
                    detail = json.loads(self.error[6:])
                    error = Error(detail["module"], "engine", detail["message"], detail["fix"])
                    error.report = detail
                    error.code = detail["code"]
                    raise error
                if self.error.startswith("ERROR budget "):
                    code, size, message = self.error[13:].split(" ", 2)
                    module, reason = code.split(".")
                    details = {"estimate": {"bytes": int(size)}} if int(size) else {}
                    if module == "smoke":
                        index, message = message.split(" ", 1)
                        row = self.dust[int(index)]
                        obj = self.scene[OWNERS].get(row["targets"][0])
                        details.update(record=row["name"], target=obj.name if obj else row["name"],
                                       path="targets" if reason == "particles" else "voxel")
                    elif module == "debris":
                        details["path"] = "amount"
                    fix = {
                        "smoke.memory": "Increase voxel width or use fewer sources or smoke records.",
                        "smoke.particles": "Use fewer fracture pieces or stagger their breaks.",
                        "debris.memory": "Reduce debris amount.",
                        "bake.events": "Reduce fragment count or stagger impacts.",
                        "bake.disk": "Free disk space or reduce frame count and cache size.",
                        "bake.memory": "Use fewer bodies or frames, or run with more memory.",
                    }[code]
                    raise Error(module, reason, message, fix, **details)
                # Body diagnostics start with the numeric ID assigned by export.
                ident, sep, detail = self.error.removeprefix("ERROR ").partition(": ")
                if sep and ident.isdecimal() and int(ident) < len(self.names):
                    raise RuntimeError(f"{self.names[int(ident)]}: {detail}")
                raise RuntimeError(self.error)
            code = self.process.returncode
            reason = f"signal {-code}" if code < 0 else f"exit code {code}"
            raise RuntimeError(f"Physika engine stopped unexpectedly ({reason})")
        if self.summary is None:
            raise ValueError("Missing engine summary")
        summary = json.loads(self.summary)
        breaks = summary["broken"]
        if type(breaks) is not int or breaks < 0:
            raise ValueError("Invalid break count")
        for key, issue in (
            ("outside", "Left initial rigid body bounds"),
            ("moving", "Still moving at end"),
            ("capped", "Reached speed limit"),
            ("fast", "Fast Animated motion may miss collisions. Increase substeps"),
        ):
            if any(type(i) is not int or not 0 <= i < len(self.names) for i in summary[key]):
                raise ValueError("Invalid diagnostic body ID")
            if summary[key]:
                self.warnings.append(issue + ": " + ", ".join(self.names[i] for i in summary[key]))
        baked = perf_counter()
        global last_report
        try:
            from .physika_vsim import Reader
            # The file reader is independent of Blender. Keep every RNA
            # access on the main thread while the native codec checks indexes.
            with bake_resources(self.scene, len(self.objects)), ThreadPoolExecutor(1) as pool:
                loading = pool.submit(Reader, self.output)
                roots = cache.roots(self.scene)
                previous = dust.cached(self.scene, chips.generated)
                reader = loading.result()
                changing = previous or self.debris or self.dust or bpy.data.volumes
                if changing:
                    take.check_slots(self.scene, reader.manifest["slots"], roots)
            with (bake_resources(self.scene, len(self.objects)),
                  dust.install(self.dust, reader, self.scene, self.first, self.last, self.destination) as commit_dust,
                  chips.install(self.scene, reader, summary["chips"] if self.debris else 0,
                                self.first, self.last, self.destination, previous) as commit_chips):
                if changing:
                    roots = cache.roots(self.scene)
                poses = take.motion(reader, self.scene, roots, self.objects, self.last - self.first + 1)
                with (impact.install(self.scene, reader, self.first, self.output, len(self.objects)),
                      cache.install(self.scene, self.objects, poses, self.animated, self.first, self.parents,
                                    cache.roots(self.scene) if impact.CACHE in self.scene else roots)):
                    timings = dict(export=self.exported-self.start, engine=baked-self.exported,
                                   cache=perf_counter()-baked)
                    emitted = summary["emitted_chips"] if self.debris else []
                    for obj in chips.generated(self.scene):
                        obj["physika_records"] = json.dumps(
                            [r["name"] for r, count in zip(self.debris, emitted, strict=True)
                             if count and r["material"] == obj["physika_material"]])
                    modules = dict(rigid=dict(bodies=len(self.objects), breaks=breaks),
                                   smoke=dict(records=len(self.dust)), debris=dict(records=len(self.debris), count=sum(emitted)))
                    report = dict(ok=True, modules=modules, outputs=_outputs(self.scene),
                                  resumable=False, take=None, peak_bytes=summary.get("peak_bytes"),
                                  bodies=len(self.objects), frames=self.last - self.first + 1,
                                  breaks=breaks, warnings=self.warnings, timings=timings)
                    if self.save:
                        def commit():
                            commit_dust()
                            commit_chips()
                        self.save(report, commit)
        except OSError as exc:
            if getattr(exc, "winerror", None) in (3, 206):
                raise RuntimeError("Cannot access the cache path. Save the scene in a shorter, writable path.") from exc
            raise
        last_report = report
        return last_report

    def cleanup(self):
        global active_bake
        if active_bake is not self:
            return
        active_bake = None
        try:
            if self.process and self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            if self.sampler:
                self.sampler.close()
                if self.process:
                    self.process.stdin.close()
            if self.reader and self.reader.ident is not None:
                self.reader.join()
                self.process.stdout.close()
            if self.temp:
                self.temp.cleanup()
        finally:
            if self.timer:
                self.wm.event_timer_remove(self.timer)
                _redraw_properties()


class PHYSIKA_OT_bake(bpy.types.Operator):
    bl_idname = "physika.bake"
    bl_label = "Bake"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT':
            cls.poll_message_set("Switch to Object Mode before baking")
            return False
        return (active_bake is None and context.scene and context.scene.is_editable
                and not baked(context.scene))

    def execute(self, context):
        try:
            if bpy.app.background:
                return self.complete(bake())
            self.job = _Bake()
            self.job.start_engine(context)
            job = self.job
            job.view_layer = context.view_layer
            job.window = context.window
            job.timer = job.wm.event_timer_add(.01 if job.sampler else .1, window=context.window)
            _redraw_properties()
            if not job.wm.modal_handler_add(self):
                raise RuntimeError("Could not start the Physika modal operator")
            return {'RUNNING_MODAL'}
        except Exception as exc:
            self.cancel(context)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

    def modal(self, context, event):
        job = self.job
        if active_bake is not job or event.type == 'ESC':
            self.cancel(context)
            return {'CANCELLED'}
        if event.type == 'TIMER':
            try:
                if job.changed or context.scene != job.scene or context.view_layer != job.view_layer:
                    raise RuntimeError("Scene changed during the bake. Run the bake again.")
                deadline = perf_counter() + .008
                while True:
                    consumed = job.consume(max(0, deadline - perf_counter()) if job.sampler else 0)
                    if consumed is False:
                        result = job.finish()
                        job.cleanup()
                        return self.complete(result)
                    if consumed is None or perf_counter() >= deadline:
                        break
            except Exception as exc:
                self.cancel(context)
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
        return {'RUNNING_MODAL'}

    def complete(self, report):
        for warning in report["warnings"]:
            self.report({'WARNING'}, warning)
        try:
            print("Physika:", json.dumps(report), flush=True)
        except OSError:
            pass
        return {'FINISHED'}

    def cancel(self, context):
        if hasattr(self, "job"):
            self.job.cleanup()


@persistent
def stop_bake(*_):
    if active_bake is not None:
        active_bake.cleanup()


@persistent
def scene_updated(scene, graph):
    if active_bake is not None and active_bake.timer and scene == active_bake.scene and graph.updates:
        active_bake.changed = True


def _can_clear(context):
    return (active_bake is None and context.scene and context.scene.is_editable
            and context.mode == 'OBJECT' and (baked(context.scene)
                                               or impact.CACHE in context.scene or cache.PARENTS in context.scene or any(dust.generated(context.scene))
                                               or chips.CACHE in context.scene or any(chips.generated(context.scene))))


@public("clear", "Bake the active editable scene first and use Object Mode.")
def clear(scene=None):
    context = bpy.context
    sc = context.scene if scene is None else scene
    if sc != context.scene or not _can_clear(context):
        raise RuntimeError("Clear requires a baked active editable scene in Object Mode")
    links = dust.cached(sc)
    chip_links = dust.cached(sc, chips.generated)
    with dust.detached(links), chips.detached(sc, chip_links):
        if baked(sc):
            with context.temp_override(point_cache=sc.rigidbody_world.point_cache):
                if 'FINISHED' not in bpy.ops.ptcache.free_bake():
                    raise RuntimeError("Could not free bake")
        impact.clear(sc)
        cache.restore_parents(sc)
    dust.retire(links)


class PHYSIKA_OT_clear(bpy.types.Operator):
    bl_idname = "physika.clear"
    bl_label = "Clear"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return _can_clear(context)

    def execute(self, context):
        clear(context.scene)
        return {'FINISHED'}


def _bake_label(point):
    count = cache.frame_count(point)
    if count is None or point.use_external:
        return point.info
    if not count or point.frame_start <= 0 or point.is_frame_skip or point.frame_step != 1 or point.use_disk_cache:
        return f"Baked · {count} frames"
    return f"Baked · {point.frame_start}–{point.frame_start + count - 1}"


class PHYSIKA_PT_scene(bpy.types.Panel):
    bl_label = "Physika"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'scene'

    def draw(self, context):
        rigid_bodies = self.layout.box()
        rigid_bodies.label(text="Rigid Bodies")
        job = active_bake
        if job and job.timer and job.scene == context.scene:
            total = job.last - job.first + 1
            text = "Baking · Esc to cancel" if context.window == job.window else "Baking"
            rigid_bodies.progress(factor=job.completed / total, text=text)
        elif baked(context.scene):
            point = context.scene.rigidbody_world.point_cache
            rigid_bodies.label(text=_bake_label(point))
        else:
            rigid_bodies.label(text="No bake")
        rigid_bodies.operator("physika.fracture")
        self.layout.operator("physika.bake")
        self.layout.operator("physika.clear")


classes = (PHYSIKA_OT_fracture, PHYSIKA_OT_bake, PHYSIKA_OT_clear, PHYSIKA_PT_scene)
stop_handlers = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)
# Older Blender versions call unregister() on quit without an exit_pre handler.
if hasattr(bpy.app.handlers, "exit_pre"):
    stop_handlers += (bpy.app.handlers.exit_pre,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    for handlers in stop_handlers:
        handlers.append(stop_bake)
    bpy.app.handlers.depsgraph_update_post.append(scene_updated)


def unregister():
    global _mesh_cache
    module = sys.modules.get("physika")
    if module and vars(module).get("__physika_api__"):
        del sys.modules["physika"]
    stop_bake()
    if _mesh_cache is not None:
        _mesh_cache.cleanup()
        _mesh_cache = None
    bpy.app.handlers.depsgraph_update_post.remove(scene_updated)
    for handlers in stop_handlers:
        handlers.remove(stop_bake)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
