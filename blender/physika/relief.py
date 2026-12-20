# SPDX-License-Identifier: GPL-3.0-or-later
"""Native, render-only fracture surfaces."""
import bpy
import numpy as np


def attribute_names(source):
    # UV layers and generic attributes share a namespace on every shard.
    def unique(name):
        while name in source.uv_layers:
            name += "_"
        return name
    return unique("physika_rest"), unique("physika_skin"), unique("physika_neighbour")


def attributes(mesh, points, faces, names, degree):
    rest = mesh.attributes.new(names[0], 'FLOAT_VECTOR', 'POINT')
    rest.data.foreach_set('vector', np.asarray(points, dtype=np.float32).ravel())
    skin = mesh.attributes.new(names[1], 'FLOAT', 'FACE')
    skin.data.foreach_set('value', (faces[:, 0] >= 0).astype(np.float32))
    if degree:
        index = mesh.attributes.new(names[2], 'INT', 'FACE')
        index.data.foreach_set('value', np.maximum(0, -faces[:, 0]))


def group(span, names, degree):
    tree = bpy.data.node_groups.new('Fracture surface', 'GeometryNodeTree')
    for direction in ('INPUT', 'OUTPUT'):
        tree.interface.new_socket(name='Geometry', in_out=direction, socket_type='NodeSocketGeometry')

    def node(kind, x, y, **props):
        n = tree.nodes.new(kind)
        n.location = (x, y)
        for key, value in props.items():
            setattr(n, key, value)
        return n

    link = tree.links.new
    source = node('NodeGroupInput', 0, 300)
    # Keep the native hull in the viewport. Store each detailed mesh on
    # an unlinked object referenced by the modifier, in shard-local space.
    tree.interface.new_socket(name="Surface", in_out='INPUT', socket_type='NodeSocketObject')
    mesh = node('GeometryNodeObjectInfo', 600, 300, transform_space='ORIGINAL')
    link(source.outputs["Surface"], mesh.inputs[0])
    output = mesh.outputs["Geometry"]

    if degree:
        # A closed transmissive interface refracts even at zero separation.
        # Sample transforms only, never another evaluated shard mesh.
        index = node('GeometryNodeInputNamedAttribute', 1380, -80, data_type='INT')
        index.inputs['Name'].default_value = names[2]
        joined = node('GeometryNodeIndexSwitch', 2400, 0, data_type='BOOLEAN')
        joined.index_switch_items.clear()
        joined.index_switch_items.new()  # 0 is the outer skin
        link(index.outputs[0], joined.inputs[0])
        for i in range(degree):
            y = -400 - 500 * i
            obj = tree.interface.new_socket(name=f'Neighbour {i+1}', in_out='INPUT',
                                            socket_type='NodeSocketObject')
            delta = tree.interface.new_socket(name=f'Offset {i+1}', in_out='INPUT',
                                              socket_type='NodeSocketVector')
            delta.force_non_field = True
            info = node('GeometryNodeObjectInfo', 1360, y, transform_space='RELATIVE')
            link(source.outputs[obj.name], info.inputs[0])
            # Compare the same rest midpoint on both shards. For relative
            # pose (R,t) and half-offset h the separation is |t - h - R h|.
            rotated = node('FunctionNodeRotateVector', 1560, y)
            link(source.outputs[delta.name], rotated.inputs['Vector'])
            link(info.outputs['Rotation'], rotated.inputs['Rotation'])
            offset = node('ShaderNodeVectorMath', 1560, y - 190, operation='SUBTRACT')
            link(info.outputs['Location'], offset.inputs[0])
            link(source.outputs[delta.name], offset.inputs[1])
            distance = node('ShaderNodeVectorMath', 1770, y, operation='DISTANCE')
            link(offset.outputs[0], distance.inputs[0])
            link(rotated.outputs[0], distance.inputs[1])
            angle = node('FunctionNodeRotationToAxisAngle', 1770, y - 230)
            link(info.outputs['Rotation'], angle.inputs[0])
            motion = node('ShaderNodeMath', 1970, y, operation='MULTIPLY_ADD')
            link(angle.outputs['Angle'], motion.inputs[0])
            motion.inputs[1].default_value = max(span)
            link(distance.outputs['Value'], motion.inputs[2])
            closed = node('ShaderNodeMath', 2170, y, operation='LESS_THAN')
            link(motion.outputs[0], closed.inputs[0])
            closed.inputs[1].default_value = max(span) * 1e-5
            joined.index_switch_items.new()
            link(closed.outputs[0], joined.inputs[i + 2])
        remove = node('GeometryNodeDeleteGeometry', 2610, 300, domain='FACE')
        link(output, remove.inputs[0])
        link(joined.outputs[0], remove.inputs['Selection'])
        output = remove.outputs[0]
    link(output, node('NodeGroupOutput', 2880, 300).inputs[0])
    return tree


def bind(group, collection, neighbours, objects, pieces, meshes):
    # Keep dependency depth independent of the number of shards. Render
    # children read rigid parents, which never point back to a modifier.
    inputs = group.interface.items_tree
    for i, body in objects.items():
        surface = body
        if neighbours:
            body.hide_render = True
            surface = bpy.data.objects.new("Glass surface", body.data)
            surface.parent = body
            surface.hide_viewport = True
            surface.hide_select = True
            collection.objects.link(surface)
        mod = surface.modifiers.new("Fracture surface", 'NODES')
        mod.node_group = group
        mod.show_viewport = bool(neighbours)
        key = inputs["Surface"].identifier
        detail = bpy.data.objects.new("Cut mesh", meshes[i])
        if hasattr(mod, "properties"):
            getattr(mod.properties.inputs, key).value = detail
        else:
            mod[key] = detail
        for slot, j in enumerate(neighbours.get(i, ()), 1):
            neighbour = inputs[f"Neighbour {slot}"].identifier
            offset = inputs[f"Offset {slot}"].identifier
            delta = tuple((pieces[j][1] - pieces[i][1]) * .5)
            if hasattr(mod, "properties"):
                getattr(mod.properties.inputs, neighbour).value = objects[j]
                getattr(mod.properties.inputs, offset).value = delta
            else:
                mod[neighbour] = objects[j]
                mod[offset][:] = delta
