# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene declarations and their lowering to the rigid solver's effect streams."""
import json
from uuid import uuid4

import bpy

from .schema import Error, defaults, expand, help, public, validate_rows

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
    # Scene ID pointers are authoritative. Blender remaps them on full copy
    # and append. Two appended scenes may legitimately share a source UUID.
    scene = editable()
    if OWNERS not in scene:
        scene[OWNERS] = {}
    owners = scene[OWNERS]
    key = obj.get(KEY)
    if isinstance(key, str) and key:
        if owners.get(key) == obj:
            return key
        bindings = [s[OWNERS][key] for s in bpy.data.scenes if key in s.get(OWNERS, {})]
        if key in owners:
            # Alias only in this scene. Never rewrite either owning scene.
            alias = next((k for k, owner in owners.items() if owner == obj), None)
            if alias:
                return alias
            key = uuid4().hex if obj in bindings else None
        elif bindings and obj not in bindings:
            key = None
    if not isinstance(key, str) or not key:
        key = obj[KEY] = uuid4().hex
    owners[key] = obj
    return key


def bad(kind, message):
    return Error(kind, "bad_target", message, "Use unique editable meshes in the active scene.", path="targets")


@public("intent", "Read records from the active scene.")
def intent():
    try:
        rows = json.loads(bpy.context.scene.get(STORE, "[]"))
        return validate_rows(rows)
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
    first = objects[0]
    rows = intent()
    implicit = name is None
    if implicit:
        name = first.name
    if not isinstance(name, str) or not name.strip():
        raise Error(kind, "invalid_name", "Empty or invalid name.", "Use a nonempty string.", path="name")
    preset, params = defaults(kind, first)
    if material is None:
        material = preset
    values = expand(kind, material, {**params, **overrides})
    if len(set(objects)) != len(objects):
        raise bad(kind, "Duplicate source.")
    keys = [source(o) for o in objects]
    if implicit:
        previous = json.loads(scene.get(NAMES, "{}")).get(kind + ":" + keys[0])
        used = {r["name"] for r in rows if r["kind"] == kind}
        if any(r["kind"] == kind and r["name"] == previous and r["targets"][0] == keys[0] for r in rows):
            name = previous
        elif name in used:
            name = next(f"{first.name}.{i:03}" for i in range(1, len(used)+1)
                        if f"{first.name}.{i:03}" not in used)
    row = dict(kind=kind, name=name, targets=keys, material=material, **values)
    for i, old in enumerate(rows):
        if (old["kind"], old["name"]) == (kind, name):
            rows[i] = row
            break
    else:
        rows.append(row)
    save(rows, row if implicit else None)
    return row


@public("debris", "Check help('debris') and the target meshes.")
def debris(targets, name=None, material=None, **overrides):
    return declare("debris", targets, name, material, overrides)


@public("smoke", "Check help('smoke') and the target meshes.")
def smoke(targets, name=None, material=None, **overrides):
    return declare("smoke", targets, name, material, overrides)


def lower(scene, ids, rows, emitters):
    if not rows:
        return []
    owners = scene.get(OWNERS, {})
    fragments = {}
    for obj in ids:
        parent = obj.get(PARENT)
        if isinstance(parent, bpy.types.Object):
            fragments.setdefault(parent, []).append(ids[obj])
    lines = []
    for row in rows:
        kind = row["kind"]
        selected = set()
        for key in row["targets"]:
            obj = owners.get(key)
            if not isinstance(obj, bpy.types.Object) or scene.objects.get(obj.name) != obj:
                raise Error(kind, "bad_target", f"{row['name']} has a missing source.",
                            "Restore the original object or replace the named record.",
                            path="targets", target=row["name"], record=row["name"])
            indices = {ids[obj]} if obj in ids else set(fragments.get(obj, ()))
            if not indices.intersection(emitters):
                raise Error(kind, "bad_target", f"{obj.name} cannot emit {kind}.", help(kind)["targets"],
                            path="targets", target=obj.name, record=row["name"])
            selected.update(indices)
        material = row["material"].removesuffix("_dust").upper()
        if kind == "smoke":
            fields = ["dust", material, row["voxel"], row["amount"], row["turbulence"]]
        else:
            fields = ["chips", material, row["amount"]]
        lines.append(" ".join(map(str, [*fields, *sorted(selected)])))
    return lines
