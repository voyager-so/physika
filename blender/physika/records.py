# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene declarations and their lowering to the rigid solver's effect streams."""
import json
from secrets import token_hex

import bpy

from . import schema
from .schema import Error, bad, help, public, validate_rows

KEY = "physika_source"
OWNERS = "physika_sources"
STORE = "physika_intent"
PARENT = "physika_origin"
NAMES = "physika_default_names"


def editable():
    scene = bpy.context.scene
    if not scene.is_editable:
        raise Error("intent", "read_only", "The active scene is linked.", "Append the scene before editing it.")
    return scene


def source(obj):
    return Sources(editable(), 1)(obj)


class Sources:
    """Resolve a batch against one scene, including aliases of linked objects."""
    def __init__(self, scene, count):
        if not scene.is_editable:
            raise Error("intent", "read_only", "The active scene is linked.", "Append the scene before editing it.")
        if OWNERS not in scene:
            scene[OWNERS] = {}
        self.owners = scene[OWNERS]
        self.aliases = None
        self.tokens = token_hex(16 * count)
        self.offset = 0

    def token(self):
        i = self.offset
        self.offset += 32
        return self.tokens[i:i+32] or token_hex(16)

    def alias(self, obj):
        if self.aliases is None:
            self.aliases = {}
            for key, owner in self.owners.items():
                self.aliases.setdefault(owner, key)
        return self.aliases.get(obj)

    def __call__(self, obj):
        # Scene ID pointers are authoritative. Blender remaps them on full copy
        # and append. Two appended scenes may legitimately share a source UUID.
        owners = self.owners
        if not obj.is_editable or obj.override_library:
            alias = self.alias(obj)
            if not alias:
                alias = self.token()
                owners[alias] = obj
            return alias
        key = obj.get(KEY)
        if isinstance(key, str) and key:
            if owners.get(key) == obj:
                return key
            bindings = [s[OWNERS][key] for s in bpy.data.scenes if key in s.get(OWNERS, {})]
            if key in owners:
                # Alias only in this scene. Never rewrite either owning scene.
                alias = self.alias(obj)
                if alias:
                    return alias
                key = self.token() if obj in bindings else None
            elif bindings and obj not in bindings:
                key = None
        if not isinstance(key, str) or not key:
            key = obj[KEY] = self.token()
        owners[key] = obj
        return key


@public("intent", "Read records from the active scene.")
def intent():
    try:
        rows = json.loads(bpy.context.scene.get(STORE, "[]"))
        return validate_rows(rows)
    except schema.UnsupportedModule:
        raise
    except (TypeError, KeyError, ValueError, Error) as exc:
        raise Error("intent", "invalid", "Invalid scene records.", "Restore the scene's intent JSON.") from exc


def save(rows, default=None):
    scene = editable()
    # Default name bindings are scene metadata, never part of a manifest.
    names = json.loads(scene.get(NAMES, "{}"))
    live = {}
    for row in rows:
        key = row["kind"] + ":" + row["targets"][0]
        if row is default or names.get(key) == row["name"]:
            live[key] = row["name"]
    scene[STORE] = json.dumps(rows, allow_nan=False)
    scene[NAMES] = json.dumps(live)


@public("remove", "Pass the kind and name from intent().")
def remove(kind, name):
    editable()
    if not isinstance(name, str) or not name.strip():
        raise Error("remove", "invalid_name", "Invalid record name.", "Use a nonempty name.", path="name")
    help(kind)
    rows = intent()
    kept = [r for r in rows if (r["kind"], r["name"]) != (kind, name)]
    if len(kept) == len(rows):
        return False
    save(kept)
    return True


def declare(kind, targets, name, material, overrides):
    scene = editable()
    try:
        objects = [targets] if isinstance(targets, bpy.types.Object) else list(targets)
        if not objects or any(not isinstance(o, bpy.types.Object) or o.type != 'MESH'
                              or not o.is_editable or scene.objects.get(o.name) != o for o in objects):
            raise bad(kind, "Expected one or more scene meshes.")
    except (TypeError, ReferenceError):
        raise bad(kind, "Invalid or deleted target.") from None
    rows = intent()
    names = json.loads(scene.get(NAMES, "{}"))
    row = schema.declare(rows, names, lambda n: Sources(scene, n), kind, objects, name, material, overrides)
    save(rows, row if name is None else None)
    return row


@public("debris", "Check help('debris') and the target meshes.")
def debris(targets, name=None, material=None, **overrides):
    return declare("debris", targets, name, material, overrides)


@public("fire", "Check help('fire') and the target meshes.")
def fire(targets, name=None, material=None, **overrides):
    return declare("fire", targets, name, material, overrides)


@public("smoke", "Check help('smoke') and the target meshes.")
def smoke(targets, name=None, material=None, **overrides):
    return declare("smoke", targets, name, material, overrides)


@public("liquid", "Check help('liquid') and the source volume.")
def liquid(targets, name=None, material="water", **overrides):
    return declare("liquid", targets, name, material, overrides)


@public("force", "Check help('force') and the target rigid bodies.")
def force(targets, force, *, name="force", torque="float3(0)", inputs=None, bodies=None):
    scene = editable()
    objects = [targets] if isinstance(targets, bpy.types.Object) else list(targets)
    rows = intent()
    def resolve(obj):
        if not isinstance(obj, bpy.types.Object) or scene.objects.get(obj.name) != obj or not obj.rigid_body:
            raise ValueError("Expected a rigid body in this scene")
        return source(obj)
    row = schema.force_row(rows, objects, resolve, name, force, torque, inputs, bodies)
    save(rows)
    return row


def validate_targets(scene, ids, rows, emitters):
    if not rows:
        return []
    owners = scene.get(OWNERS, {})
    fragments = {}
    for obj in ids:
        parent = obj.get(PARENT)
        seen = {obj}
        while isinstance(parent, bpy.types.Object) and parent not in seen:
            fragments.setdefault(parent, []).append(ids[obj])
            seen.add(parent)
            parent = parent.get(PARENT)
    for row in rows:
        kind = row["kind"]
        for key in [*row["targets"], *row.get("bodies", {}).values()]:
            obj = owners.get(key)
            if not isinstance(obj, bpy.types.Object) or scene.objects.get(obj.name) != obj:
                raise Error(kind, "bad_target", f"{row['name']} has a missing source.",
                            "Restore the original object or replace the named record.",
                            path="targets", target=row["name"], record=row["name"])
            if kind=="liquid":
                from . import shared_collections
                _, shared = shared_collections(scene)
                if not obj.is_editable or len(obj.users_scene)>1 or any(c in shared for c in obj.users_collection):
                    raise Error(kind,"bad_target","Liquid source is linked or shared by multiple scenes.",
                                "Use a source object local to this scene.")
                if len(row["targets"])!=1 or obj in ids or obj.animation_data or obj.parent or obj.constraints:
                    raise Error(kind,"bad_target","Expected one stationary source.",help(kind)["targets"])
                continue
            if kind == "force":
                if obj not in ids:
                    raise Error(kind, "bad_target", "Missing rigid body.", "Bind a simulated object.")
                continue
            indices = {ids[obj]} if obj in ids else set(fragments.get(obj, ()))
            if not (indices if kind == "fire" else indices.intersection(emitters)):
                raise Error(kind, "bad_target", f"{obj.name} cannot emit {kind}.", help(kind)["targets"],
                            path="targets", target=obj.name, record=row["name"])


def mesh_declaration(kind):
    spec = help(kind)

    def record(obj, name=None, material=spec["material"], **overrides):
        return declare(kind, obj, name, material, overrides)

    record.__name__ = kind
    record.__doc__ = spec["targets"] + " Example: " + spec["example"]
    return public(kind, f"Check help('{kind}') and the target mesh.")(record)


cloth = mesh_declaration("cloth")
