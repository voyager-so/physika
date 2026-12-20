# SPDX-License-Identifier: GPL-3.0-or-later
import sys


def _start_fresh(namespace):
    """Enabling an add-on whose package is still imported, such as an earlier version disabled in this
    session (0.1.0 included), makes Blender reload only this file in place. Python would then hand back the
    earlier version's submodules and keep its names here, so start from what a fresh import has."""
    if "worker" in namespace:
        namespace["worker"].stop()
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
import tempfile
from queue import SimpleQueue, Empty
from threading import Thread
from time import perf_counter

import bpy
from bpy.app.handlers import persistent

from .liquid import (bake_liquid, export_liquid, float_box, install as install_liquid, generated as liquid_objects,
                     is_generated as is_liquid_frame,
                     retire as retire_liquid)
from . import worker, intent_v2, cache, debris as chips, dust, take, impact, manta_import, cloth_import
from .records import cloth, debris, fire, liquid, force, smoke, intent, remove, OWNERS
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
_last_update = 0


@contextmanager
def bake_resources(scene, recorded=None, *, saving=False):
    try:
        yield
    except (MemoryError, OSError, RuntimeError) as exc:
        if isinstance(exc, Error) or str(exc).startswith("ERROR "):
            raise
        code = getattr(exc, "errno", None)
        if isinstance(exc, OSError) and (
                code in (errno.EACCES, errno.EPERM, errno.EROFS, errno.EIO, errno.ENAMETOOLONG)
                or saving and code in (errno.ENOENT, errno.ENOTDIR)
                or getattr(exc, "winerror", None) in (3, 206)):
            if saving:
                fix = "Choose a short path in an existing, writable output folder and retry."
                raise Error("bake", "output_path", f"Cannot save the output. {exc}. {fix}", fix) from exc
            fix = "Use short, writable paths for the cache and temporary folders."
            raise Error("bake", "path", f"Cannot access a bake file. {exc}. {fix}", fix) from exc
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


def executable(binary=None):
    if binary is None:
        binary = ENGINE
    if not binary.is_file():
        raise RuntimeError(f"Physika engine missing from the extension: {binary}")
    if not os.access(binary, os.X_OK):
        binary.chmod(binary.stat().st_mode | 0o100)
    return binary


def shared_collections(scene, owner=None):
    local = {scene.collection, *scene.collection.children_recursive}
    shared = set()
    for other in bpy.data.scenes:
        if other != scene:
            shared.update(other.collection.children_recursive)

    def external_user(user):
        if isinstance(user, bpy.types.NodeTree):
            return True
        if not isinstance(user, bpy.types.Object) or user == owner:
            return False
        # Object.copy() retains the cloth source's collection references.
        # Only the staged copy and this scene's playback belong to this bake.
        # Copies in other scenes can use the collection as a modifier operand.
        return not (owner is not None and user.type == 'MESH' and user.get("physika_domain") == owner
                    and user.users_scene in ((), (scene,)))

    # Includes Empty and particle instances, Collection Info socket defaults, nested node groups,
    # collection inputs on Geometry Nodes modifiers and modifier operands.
    for collection, users in bpy.data.user_map(subset=local.union(bpy.data.collections)).items():
        if any(external_user(user) for user in users):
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
    if baked(scene) and not any(r["kind"] == "cloth" for r in intent()):
        raise RuntimeError("Free the existing rigid body bake first")


@public("inspect", "Open the project in Blender.")
def inspect():
    """Describe saved declarations and current playback without running a solver."""
    scene = bpy.context.scene
    outputs = _outputs(scene)
    for kind, playback in (("cloth", cloth_import.playback), ("gas", manta_import.playback)):
        for obj in playback(scene):
            source = obj.get("physika_domain")
            outputs.append(dict(kind=kind, name=getattr(source, "name", None), object=obj.name))
    return dict(ok=True, intent=intent(), baked=baked(scene) or bool(outputs),
                resumable=False, take=None, outputs=outputs)


def _outputs(scene):
    return [dict(kind="liquid", name=o["physika_liquid"], object=o.name)
            for o in liquid_objects(scene) if o.get("physika_first")] + [dict(kind="cloth", name=o["physika_cloth_record"], object=o.name)
            for o in _cloth_outputs(scene)] + [
            dict(kind=o.get("physika_kind", "smoke"), name=o.get("physika_record"), object=o.name)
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
        rows = intent()
        if any(row["kind"] == "cloth" for row in rows):
            if destination or save:
                raise ValueError("Use v.bake() in the saved Blender project for cloth.")
            from .fabric import bake_cloth
            return bake_cloth(scene, rows, executable())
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
    process = timer = temp = sampler = None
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
        self.liquids = [r for r in rows if r["kind"]=="liquid"]
        self.dust = [r for kind in ("smoke", "fire") for r in rows if r["kind"] == kind]
        self.debris = [r for r in rows if r["kind"] == "debris"]
        project = (self.destination or Path(bpy.data.filepath)).parent if self.dust or self.debris else None
        with bake_resources(self.scene, saving=bool(project and self.destination)):
            self.temp = tempfile.TemporaryDirectory(prefix="physika-", dir=project, ignore_cleanup_errors=True)
        root = Path(self.temp.name)
        self.output = root / "result.vsim"
        source = root / "input.vsim"
        if self.dust:
            # Fire can sample wooden pieces discovered during body export.
            surfaces = any(r["kind"] == "fire" for r in self.dust)
            self.launch(engine, "export", "flows" if surfaces else "gas")
        impact.clear(self.scene)
        cache.clear_sync(self.scene)
        cache.restore_parents(self.scene)
        # Stationary liquid boxes are read from matrix_world before rigid
        # sampling. Flush pending source edits made by scripts in this tick.
        if self.liquids:
            context.view_layer.update()
        (self.objects, self.first, self.last, self.animated, self.names,
         host_fields, self.parents) = export(self.scene, source, self.warnings.append, rows)
        if host_fields:
            from .fields import HostSampler
            self.sampler = HostSampler(self.scene, host_fields, self.first)
        # Drain the dependency updates caused by removing the sampling
        # scene before we start watching for edits during the modal bake.
        context.view_layer.update()
        self.exported = perf_counter()
        if self.dust:
            self.process.send(intent_v2.export_path(source))
        else:
            self.launch(engine, "bake", source)

    def launch(self, engine, command, source):
        self.requests = SimpleQueue()
        self.progress = self.error = self.summary = None
        self.process = worker.Request(engine, command, source, self.output)
        self.process.reader = Thread(target=self.drain)
        self.process.reader.start()

    def drain(self):
        # Only one SAMPLE can be outstanding. The engine waits for its reply.
        try:
            for line in self.process:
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
            self.process.send(self.sampler.reply(request))
        return True

    def finish(self):
        if self.process.returncode is None:
            raise RuntimeError("Lost the Physika worker response")
        if self.process.returncode:
            if self.error:
                if self.error.startswith("ERROR {"):
                    detail = json.loads(self.error[6:])
                    # Stable piece and link IDs are independent of solver order.
                    target = detail.get("target")
                    if detail["code"] == "rigid.invalid" and target and target != "0":
                        from .identity import REGISTRY
                        for row in json.loads(self.scene.get(REGISTRY, "[]")):
                            if target in (row["piece"], row["link"]):
                                message = detail["message"].removeprefix(target + ": ")
                                detail["message"] = f'{row["name"]}: {message}'
                                break
                    error = Error(detail["module"], "engine", detail["message"], detail["fix"])
                    error.report = detail
                    error.code = detail["code"]
                    raise error
                if self.error.startswith("ERROR budget "):
                    code, size, message = self.error[13:].split(" ", 2)
                    module, reason = code.split(".")
                    details = {"estimate": {"bytes": int(size)}} if int(size) else {}
                    if module == "debris":
                        details["path"] = "amount"
                    fix = {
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
            if self.process.truncated:
                raise RuntimeError("Missing worker completion")
            code = self.process.returncode
            reason = f"signal {-code}" if code < 0 else f"exit code {code}"
            raise RuntimeError(f"Physika engine stopped unexpectedly ({reason})")
        if self.summary is None:
            raise ValueError("Missing engine summary")
        summary = json.loads(self.summary)
        skipped = summary.get("gas_skipped", False)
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
        with bake_resources(self.scene, len(self.objects)):
            from .physika_vsim import Reader
            # The file reader is independent of Blender. Keep every RNA
            # access on the main thread while the native codec checks indexes.
            with ThreadPoolExecutor(1) as pool:
                loading = pool.submit(Reader, self.output)
                roots = cache.roots(self.scene)
                # Collect both kinds of mesh output in one scene traversal
                # while the native reader validates the cache. Keep the
                # exact same frame set for slot checks and replacement.
                water, fragments = [], []
                for obj in self.scene.objects:
                    if is_liquid_frame(obj):
                        water.append(obj)
                    if chips.is_generated(obj):
                        fragments.append(obj)
                previous = dust.cached(self.scene, lambda _: fragments)
                reader = loading.result()
                changing = self.liquids or water or previous or self.debris or self.dust or bpy.data.volumes
                if changing:
                    take.check_slots(self.scene, reader.manifest["slots"], roots)
            with (install_liquid(self.liquids, reader, self.scene, self.first, self.last, water),
                  dust.install([] if skipped else self.dust, reader, self.scene, self.first, self.last, self.destination) as commit_dust,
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
                    modules = dict(rigid=dict(bodies=len(self.objects), breaks=breaks),
                                   smoke=dict(records=sum(r["kind"] == "smoke" for r in self.dust)),
                                   fire=dict(records=sum(r["kind"] == "fire" for r in self.dust)), debris=dict(records=len(self.debris), count=sum(emitted)))
                    if self.liquids:
                        modules["liquid"] = dict(records=len(self.liquids))
                    report = dict(ok=True, modules=modules, gas_skipped=skipped, outputs=_outputs(self.scene),
                                  resumable=False, take=None, peak_bytes=summary.get("peak_bytes"),
                                  bodies=len(self.objects), frames=self.last - self.first + 1,
                                  breaks=breaks, warnings=self.warnings, timings=timings)
                    for key in ("pressure_relative_l2", "pressure_discarded_divergence"):
                        if key in summary:
                            report[key] = summary[key]
                    if self.save:
                        def commit():
                            commit_dust()
                            commit_chips()
                        self.save(report, commit)
        last_report = report
        return last_report

    def cleanup(self):
        global active_bake
        if active_bake is not self:
            return
        active_bake = None
        try:
            if self.process:
                self.process.close()
            if self.sampler:
                self.sampler.close()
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
                and (not baked(context.scene) or any(r["kind"] == "cloth" for r in intent())))

    def execute(self, context):
        try:
            if bpy.app.background or any(r["kind"] == "cloth" for r in intent()):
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
    global _last_update
    _last_update = perf_counter()
    if active_bake is not None and active_bake.timer and scene == active_bake.scene and graph.updates:
        active_bake.changed = True


def _cloth_outputs(scene):
    return (o for o in scene.objects if o.get("physika_cloth_record") and "Physika Cloth" in o.modifiers)


def _can_clear(context):
    return (active_bake is None and context.scene and context.scene.is_editable
            and context.mode == 'OBJECT' and (baked(context.scene) or any(_cloth_outputs(context.scene))
                                               or any(manta_import.playback(context.scene))
                                               or any(cloth_import.playback(context.scene))
                                               or impact.CACHE in context.scene or cache.SYNC in context.scene
                                               or any(cache.orphan_sync(context.scene))
                                               or cache.PARENTS in context.scene or any(dust.generated(context.scene))
                                               or chips.CACHE in context.scene or any(chips.generated(context.scene))
                                               or any(liquid_objects(context.scene))))


@public("clear", "Bake the active editable scene first and use Object Mode.")
def clear(scene=None):
    context = bpy.context
    sc = context.scene if scene is None else scene
    if sc != context.scene or not _can_clear(context):
        raise RuntimeError("Clear requires a baked active editable scene in Object Mode")
    imported = dust.cached(sc, cloth_import.playback)
    if imported:
        with dust.detached(imported):
            manta_import.restore(sc, imported)
        dust.cleanup(cloth_import.retire, imported)
        return
    cloth_outputs = list(_cloth_outputs(sc))
    if cloth_outputs:
        for obj in cloth_outputs:
            obj.modifiers.remove(obj.modifiers["Physika Cloth"])
            del obj["physika_cloth_record"]
        return
    cache.sync_owner(sc)  # Validate ownership before freeing the native bake.
    gas_links = dust.cached(sc, manta_import.playback)
    links = dust.cached(sc)
    chip_links = dust.cached(sc, chips.generated)
    water = dust.cached(sc, liquid_objects)
    with dust.detached(water), dust.detached(links), dust.detached(gas_links), chips.detached(sc, chip_links):
        if baked(sc):
            with context.temp_override(point_cache=sc.rigidbody_world.point_cache):
                if 'FINISHED' not in bpy.ops.ptcache.free_bake():
                    raise RuntimeError("Could not free bake")
        impact.clear(sc)
        cache.clear_sync(sc)
        cache.restore_parents(sc)
        manta_import.restore(sc, gas_links + water)
    dust.cleanup(dust.retire, gas_links)
    dust.retire(links)
    retire_liquid(water)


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


def _fire_preview(scene, domain=None):
    """Return whether this setup contains a gas effect and a pulsed fuel supply."""
    from .export import action_bindings, action_curves
    present = False
    if domain is None:
        try:
            for row in intent():
                if row["kind"] == "smoke":
                    present = True
                if row["kind"] == "fire":
                    present = True
                    if row["material"] == "explosion" or row.get("blast_strength", 0) > 0:
                        return True, True
        except Error:
            # Invalid records are diagnosed by Bake. Keep Clear available.
            pass
    group = domain.fluid_group if domain else None
    for obj in scene.objects:
        if group and obj.name not in group.all_objects:
            continue
        for mod in obj.modifiers:
            if mod.type != "FLUID" or mod.fluid_type != "FLOW" or not mod.show_render:
                continue
            flow = mod.flow_settings
            if not flow or flow.flow_type not in {"FIRE", "BOTH"} or flow.flow_behavior == "OUTFLOW":
                continue
            if not flow.fuel_amount:
                continue
            ad = obj.animation_data
            if ad:
                path = flow.path_from_id("use_inflow")
                if any(fc.data_path == path for fc in ad.drivers):
                    return True, True
                for binding in action_bindings(ad):
                    if binding.action and binding.action_slot and any(
                            fc.data_path == path for fc in action_curves(binding.action, binding.action_slot)):
                        return True, True
            if flow.use_inflow:
                present = True
                if flow.flow_behavior == "GEOMETRY":
                    return True, True
    return present, False


def _draw_fire_preview(layout, scene, domain=None):
    present, burst = _fire_preview(scene, domain)
    if present or domain is not None:
        layout.label(text="Smoke and fire · Preview", icon='INFO')
    if burst:
        layout.label(text="Fireballs may split or fade early.", icon='ERROR')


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
        _draw_fire_preview(self.layout, context.scene)
        self.layout.operator("physika.bake")
        self.layout.operator("physika.clear")
        self.layout.operator("physika.export_flipbook")


class PHYSIKA_OT_bake_gas(bpy.types.Operator):
    bl_idname = "physika.bake_gas"
    bl_label = "Bake with Physika"
    bl_description = "Bake a gas or liquid domain with its existing material"

    @classmethod
    def poll(cls, context):
        obj = context.object
        return active_bake is None and obj is not None and any(
            m.type == "FLUID" and m.fluid_type == "DOMAIN" and m.domain_settings
            and m.domain_settings.domain_type in {"GAS", "LIQUID"} for m in obj.modifiers)

    def execute(self, context):
        from .manta_import import bake_domain
        try:
            volume, report = bake_domain(context, context.object, executable())
        except (ValueError, RuntimeError, OSError, Error) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Baked {volume.name}. Translation report saved to {report}")
        return {'FINISHED'}


class PHYSIKA_OT_export_flipbook(bpy.types.Operator):
    bl_idname = "physika.export_flipbook"
    bl_label = "Export Flipbook"
    bl_description = "Render a saved Physika volume take in a separate Blender process"

    source: bpy.props.StringProperty(name="Take (.vsim)", subtype='DIR_PATH')
    output: bpy.props.StringProperty(name="New directory", subtype='DIR_PATH')
    grid: bpy.props.StringProperty(name="Columns x rows", default="8x8")
    size: bpy.props.IntProperty(name="Longest side", default=2048, min=8, max=8192)
    start: bpy.props.IntProperty(name="First tick", min=0)
    frames: bpy.props.IntProperty(name="Frames (0 for auto)", min=0)
    stride: bpy.props.IntProperty(name="Stride", min=1, default=1)
    loop: bpy.props.BoolProperty(name="Loop")
    crossfade: bpy.props.IntProperty(name="Loop overlap", min=0)
    depth: bpy.props.BoolProperty(name="Depth")
    temperature: bpy.props.BoolProperty(name="Temperature")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=480)

    def execute(self, context):
        from .flipbook import export
        from .physika_vsim import Reader

        try:
            if not self.source or not self.output:
                raise ValueError("Choose the take and a fresh output directory")
            export(Reader(bpy.path.abspath(self.source)), bpy.path.abspath(self.output), bpy.app.binary_path,
                   grid=self.grid, size=self.size, start=self.start, frames=self.frames or None,
                   stride=self.stride, loop=self.loop, crossfade=self.crossfade,
                   temperature=self.temperature, depth=self.depth)
        except (ValueError, RuntimeError, OSError, Error) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Exported flipbook to {self.output}")
        return {'FINISHED'}


def draw_gas_bake(self, context):
    mod = context.fluid
    if mod and mod.fluid_type == "DOMAIN" and mod.domain_settings.domain_type in {"GAS", "LIQUID"}:
        if mod.domain_settings.domain_type == "GAS":
            _draw_fire_preview(self.layout, context.scene, mod.domain_settings)
        self.layout.operator("physika.bake_gas")


class PHYSIKA_OT_bake_cloth(bpy.types.Operator):
    bl_idname = "physika.bake_cloth"
    bl_label = "Bake with Physika"
    bl_description = "Bake the Cloth modifier to a separate PC2 playback mesh"

    @classmethod
    def poll(cls, context):
        obj = context.object
        return active_bake is None and obj is not None and any(m.type == 'CLOTH' for m in obj.modifiers)

    def execute(self, context):
        try:
            result = cloth_import.bake_modifier(context, context.object, ENGINE)
        except (ValueError, RuntimeError, OSError, Error) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Translation report saved to {result['translation']}")
        return {'FINISHED'}


def draw_cloth_bake(self, context):
    self.layout.operator("physika.bake_cloth")


classes = (PHYSIKA_OT_export_flipbook, PHYSIKA_OT_bake_cloth, PHYSIKA_OT_bake_gas, PHYSIKA_OT_fracture, PHYSIKA_OT_bake, PHYSIKA_OT_clear, PHYSIKA_PT_scene)
stop_handlers = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)
# Older Blender versions call unregister() on quit without an exit_pre handler.
if hasattr(bpy.app.handlers, "exit_pre"):
    stop_handlers += (bpy.app.handlers.exit_pre,)


def _warm_idle():
    if (active_bake or perf_counter() - _last_update < 2 or bpy.context.screen and bpy.context.screen.is_animation_playing
            or any(bpy.app.is_job_running(job) for job in ("RENDER", "COMPOSITE"))):
        return 2
    try:
        worker.warm(executable())
    except (RuntimeError, OSError):
        worker.stop()
    return None


@persistent
def _exit(*_):
    worker.stop()


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    if hasattr(bpy.types, "PHYSICS_PT_fluid"):
        bpy.types.PHYSICS_PT_fluid.append(draw_gas_bake)
    if hasattr(bpy.types, "PHYSICS_PT_cloth"):
        bpy.types.PHYSICS_PT_cloth.append(draw_cloth_bake)
    for handlers in stop_handlers:
        handlers.append(stop_bake)
    bpy.app.handlers.depsgraph_update_post.append(scene_updated)
    if hasattr(bpy.app.handlers, "exit_pre"):
        bpy.app.handlers.exit_pre.append(_exit)
    bpy.app.timers.register(_warm_idle, first_interval=3, persistent=True)


def unregister():
    module = sys.modules.get("physika")
    if module and vars(module).get("__physika_api__"):
        del sys.modules["physika"]
    stop_bake()
    if bpy.app.timers.is_registered(_warm_idle):
        bpy.app.timers.unregister(_warm_idle)
    if hasattr(bpy.app.handlers, "exit_pre"):
        bpy.app.handlers.exit_pre.remove(_exit)
    worker.stop()
    bpy.app.handlers.depsgraph_update_post.remove(scene_updated)
    for handlers in stop_handlers:
        handlers.remove(stop_bake)
    if hasattr(bpy.types, "PHYSICS_PT_fluid"):
        bpy.types.PHYSICS_PT_fluid.remove(draw_gas_bake)
    if hasattr(bpy.types, "PHYSICS_PT_cloth"):
        bpy.types.PHYSICS_PT_cloth.remove(draw_cloth_bake)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
