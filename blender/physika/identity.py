# SPDX-License-Identifier: GPL-3.0-or-later
"""Stable source rows are independent of solver order and Blender cache slots."""
import json

from .physika_vsim import Encoded
from .schema import Error

REGISTRY = "physika_rows"
STREAMS = {"1": "rigid:world/links", "2": "rigid:world/objects", "3": "rigid:world/pieces"}
MASK = (1 << 48) - 1


def debris_stream(name):
    escaped = name.replace("%", "%25").replace(":", "%3A").replace("/", "%2F")
    return f"debris:{escaped}/debris"


def streams(scene, records):
    # Removed emitters keep their stream so old takes cannot alias new births.
    names = json.loads(scene.get("physika_streams", "[]"))
    known = set(names)
    new = sorted({r["name"] for r in records if r["kind"] == "debris"} - known)
    if len(names) + len(new) + len(STREAMS) > 65535:
        raise ValueError("Too many debris streams")
    if new:
        names.extend(new)
        scene["physika_streams"] = json.dumps(names, separators=(",", ":"))
    result = STREAMS.copy()
    for i, name in enumerate(names, len(STREAMS) + 1):
        result[str(i)] = debris_stream(name)
    return result


def row(identifier):
    return int(identifier) & MASK


def allocate(scene, slots, bodies, joints, extra=()):
    import bpy
    from .records import PARENT, Sources
    return registry(scene, slots, bodies, joints, lambda n: Sources(scene, n), lambda o: o.get(PARENT), bpy.types.Object, extra)


def registry(scene, slots, bodies, joints, sources, parent_of, object_type, extra=()):
    objects = json.loads(scene.get(REGISTRY, "[]"))
    lookup = {item["key"]: item for item in objects}
    piece = (3 << 48) + sum(item["piece"] != "0" for item in objects)
    link = (1 << 48) + sum(item["link"] != "0" for item in objects)
    parents = []
    entries = dict.fromkeys([*bodies, *joints, *slots, *extra])
    pending = list(entries)
    source = sources(len(pending))
    for obj in pending:
        if entries.get(obj) is not None:
            continue
        key = source(obj)
        item = lookup.get(key)
        if item is None:
            item = {"key": key, "id": str((2 << 48) + len(objects)), "piece": "0", "link": "0", "parent": "0"}
            objects.append(item)
        entries[obj] = item
        item["name"] = obj.name
        parent = parent_of(obj)
        if parent is not None and isinstance(parent, object_type):
            parents.append((item, parent))
            if parent not in entries:
                pending.append(parent)
    for item, parent in parents:
        item["parent"] = entries[parent]["id"]
    for group, column, next_id in ((bodies, "piece", piece), (joints, "link", link)):
        for obj in group:
            item = entries[obj]
            if item[column] == "0":
                item[column] = str(next_id)
                next_id += 1
    if len({item["key"] for item in entries.values()}) != len(entries):
        raise ValueError("Duplicate source key")
    registry = Encoded(objects)
    scene[REGISTRY] = registry.text
    return objects, [entries[obj]["key"] for obj in slots], entries, registry


def check_slots(scene, expected, roots):
    from .records import OWNERS
    owners = scene.get(OWNERS, {})
    if (len(set(expected)) != len(expected) or len(expected) != len(roots)
            or any(owners.get(key) != obj for key, obj in zip(expected, roots))):
        raise Error("blender", "slot_mismatch", "Rigid body cache slots changed.",
                    "Rebake with the current collection order.")
