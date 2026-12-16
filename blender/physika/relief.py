# SPDX-License-Identifier: GPL-3.0-or-later
"""Native, render-only fracture surfaces."""
import bpy


def match(pieces, bonds, neighbours):
    """Copy one tessellation across each common patch, including holes."""
    lookup = {i: {tuple(p): j for j, p in enumerate(points)}
              for i, (_, _, points, _) in pieces.items()}
    remaining = {i: sum(t < 0 for t, *_ in faces) for i, (_, _, _, faces) in pieces.items()}
    for a, b, _ in bonds:
        left, right = lookup[a], lookup[b]
        common = left.keys() & right.keys()
        if len(common) < 3:
            continue
        remap = {left[p]: right[p] for p in common}
        ids = set(remap.values())
        src, dst = pieces[a][3], pieces[b][3]
        reverse = [(-1, remap[x], remap[z], remap[y]) for t, x, y, z in src
                   if t < 0 and x in remap and y in remap and z in remap]
        slots = [k for k, (t, x, y, z) in enumerate(dst)
                 if t < 0 and x in ids and y in ids and z in ids]
        if len(reverse) == len(slots) and boundary(reverse) == boundary(dst[k] for k in slots):
            if neighbours:
                neighbours[a].append(b)
                neighbours[b].append(a)
                for k, (t, x, y, z) in enumerate(src):
                    if t < 0 and x in remap and y in remap and z in remap:
                        src[k] = (-len(neighbours[a]), x, y, z)
                reverse = [(-len(neighbours[b]), x, y, z) for _, x, y, z in reverse]
            remaining[a] -= len(slots)
            remaining[b] -= len(slots)
            for k, tri in zip(slots, reverse):
                dst[k] = tri
    # A T-junction or different clipping boundary cannot be safely displaced.
    # Reject before creating Blender data to keep the intact surface closed.
    if any(remaining.values()):
        raise ValueError("Cut boundaries disagree. Change the fracture seed or simplify the source mesh")


def boundary(faces):
    edges = set()
    for _, a, b, c in faces:
        for x, y in ((a, b), (b, c), (c, a)):
            if (y, x) in edges:
                edges.remove((y, x))
            else:
                edges.add((x, y))
    return edges


def attribute_names(source):
    # UV layers and generic attributes share a namespace on every shard.
    def unique(name):
        while name in source.uv_layers:
            name += "_"
        return name
    return unique("physika_rest"), unique("physika_skin"), unique("physika_neighbour")


def attributes(mesh, points, faces, names, degree):
    rest = mesh.attributes.new(names[0], 'FLOAT_VECTOR', 'POINT')
    rest.data.foreach_set('vector', [x for p in points for x in p])
    skin = mesh.attributes.new(names[1], 'FLOAT', 'FACE')
    skin.data.foreach_set('value', [float(t >= 0) for t, *_ in faces])
    if degree:
        index = mesh.attributes.new(names[2], 'INT', 'FACE')
        index.data.foreach_set('value', [max(0, -t) for t, *_ in faces])


def group(material, profile, centre, span, size, level, relief, names, degree, original):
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
    subdiv = node('GeometryNodeSubdivideMesh', 220, 300)
    subdiv.inputs['Level'].default_value = level
    link(source.outputs[0], subdiv.inputs[0])
    move = node('GeometryNodeSetPosition', 1150, 300)
    link(subdiv.outputs[0], move.inputs[0])

    # Face floats average onto points, so even one exterior incident face pins a point.
    skin = node('GeometryNodeInputNamedAttribute', 550, 300, data_type='FLOAT')
    skin.inputs['Name'].default_value = names[1]
    inside = node('ShaderNodeMath', 800, 300, operation='LESS_THAN')
    link(skin.outputs[0], inside.inputs[0])
    inside.inputs[1].default_value = 1e-6
    link(inside.outputs[0], move.inputs['Selection'])

    rest = node('GeometryNodeInputNamedAttribute', 0, -120, data_type='FLOAT_VECTOR')
    rest.inputs['Name'].default_value = names[0]
    # Evaluate in the common rest frame. Neither shard normals nor local
    # object coordinates agree across a cut.
    def field(operation, x, y, *args, vector=False):
        n = node('ShaderNodeVectorMath' if vector else 'ShaderNodeMath', x, y, operation=operation)
        for i, arg in enumerate(args):
            socket = n.inputs['Scale'] if operation == 'SCALE' and i == 1 else n.inputs[i]
            if isinstance(arg, bpy.types.NodeSocket):
                link(arg, socket)
            else:
                socket.default_value = arg
        return n.outputs['Value' if operation == 'LENGTH' else 0]

    def along(axis, amount, other=0.):
        return tuple(amount if i == axis else other for i in range(3))

    axis = span.index(max(span))
    coords = rest.outputs[0]
    if material == 'glass':
        axis = span.index(min(span))
        coords = field('SUBTRACT', -850, -150, coords, centre, vector=True)
        # Stretch hackle along the crack propagation direction by sampling
        # the direction of the ray and the depth through the pane.
        planar = field('MULTIPLY', -650, -400, coords, along(axis, 0., 1.), vector=True)
        # A finite focal depth keeps the field continuous on the centre line.
        focus = field('ADD', -500, -150, planar, along(axis, .35 * size), vector=True)
        ray = field('NORMALIZE', -450, -400, focus, vector=True)
        direction = field('SCALE', -250, -400, ray, size, vector=True)
        depth = field('SUBTRACT', -250, -650, coords, planar, vector=True)
        sample = field('ADD', 0, -450, direction, depth, vector=True)
    else:
        sample = field('MULTIPLY', 220, -120, coords, along(axis, 1 / profile['grain'], 1.), vector=True)
    noise = node('ShaderNodeTexNoise', 450, -120)
    noise.inputs['Scale'].default_value = profile['frequency'] / size
    noise.inputs['Detail'].default_value = 3
    noise.inputs['Roughness'].default_value = profile['roughness']
    link(sample, noise.inputs['Vector'])
    variation = field('SUBTRACT', 670, -120, noise.outputs['Color'], (.5,) * 3, vector=True)
    if material == 'wood':
        # Neighbouring bundles pull out different distances. A steep but
        # continuous transition keeps opposite tessellations coincident.
        fibre = field('SUBTRACT', 660, -400, noise.outputs['Fac'], .5)
        steep = field('MULTIPLY', 850, -400, fibre, 12.)
        pull = field('TANH', 1040, -400, steep)
        ends = field('SCALE', 1230, -400, along(axis, .85), pull, vector=True)
        variation = field('ADD', 1430, -160, variation, ends, vector=True)
    elif material == 'glass':
        # Spherical fronts start at the centre of one pane surface.
        # Sharpen the crests and confine the fine striations to their wake.
        origin = along(axis, span[axis] * .5)
        delta = field('SUBTRACT', -650, -930, coords, origin, vector=True)
        radius = field('LENGTH', -450, -930, delta, vector=True)
        phase = field('MULTIPLY', -250, -930, radius, 6.5 / size)
        wave = field('SINE', 0, -930, phase)
        crest = field('ABSOLUTE', 200, -930, wave)
        falloff = field('SUBTRACT', 400, -930, 1., crest)
        ridge = field('MULTIPLY', 600, -930, falloff, falloff)
        tangent = field('CROSS_PRODUCT', 650, -650, ray, along(axis, 1.), vector=True)
        marks = field('ADD', 850, -650, tangent, variation, vector=True)
        variation = field('SCALE', 1050, -650, marks, ridge, vector=True)
    offset = field('SCALE', 1650, -120, variation, size * profile['depth'] * relief, vector=True)
    # An interior point can be closer to the outer skin than the requested
    # displacement. Both sides must use the same distance in cutter space.
    base = node('GeometryNodeObjectInfo', 1050, -1050, transform_space='ORIGINAL')
    base.inputs['Object'].default_value = original
    scaled = node('GeometryNodeTransform', 1250, -1050)
    scaled.inputs['Scale'].default_value = original.matrix_world.to_scale()
    link(base.outputs['Geometry'], scaled.inputs['Geometry'])
    proximity = node('GeometryNodeProximity', 1450, -1050, target_element='FACES')
    link(scaled.outputs['Geometry'], proximity.inputs[0])
    link(rest.outputs[0], proximity.inputs['Sample Position'])
    length = field('LENGTH', 1650, -700, offset, vector=True)
    # Keep the offset strictly inside the skin and taper it continuously.
    limit = field('ADD', 1850, -700, proximity.outputs['Distance'], length)
    weight = field('DIVIDE', 2050, -700, proximity.outputs['Distance'], limit)
    bounded = field('SCALE', 2250, -600, offset, weight, vector=True)
    link(bounded, move.inputs['Offset'])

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
        link(move.outputs[0], remove.inputs[0])
        link(joined.outputs[0], remove.inputs['Selection'])
        output = remove
    else:
        output = move
    link(output.outputs[0], node('NodeGroupOutput', output.location.x + 230, 300).inputs[0])
    return tree


def bind_neighbours(group, collection, neighbours, objects, pieces):
    # Keep dependency depth independent of the number of shards. Render
    # children read rigid parents, which never point back to a modifier.
    inputs = group.interface.items_tree
    for i, adjacent in neighbours.items():
        body = objects[i]
        body.hide_render = True
        surface = bpy.data.objects.new("Glass surface", body.data)
        surface.parent = body
        surface.hide_viewport = True
        surface.hide_select = True
        collection.objects.link(surface)
        mod = surface.modifiers.new("Fracture surface", 'NODES')
        mod.node_group = group
        for slot, j in enumerate(adjacent, 1):
            neighbour = inputs[f"Neighbour {slot}"].identifier
            offset = inputs[f"Offset {slot}"].identifier
            delta = (pieces[j][1] - pieces[i][1]) * .5
            if hasattr(mod, "properties"):
                getattr(mod.properties.inputs, neighbour).value = objects[j]
                getattr(mod.properties.inputs, offset).value = delta
            else:
                mod[neighbour] = objects[j]
                mod[offset][:] = delta
