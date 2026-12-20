# SPDX-License-Identifier: GPL-3.0-or-later
"""Cycles volume shading for SI extinction, kelvin and centred velocity."""
import bpy

COLORS = {
    "debris_dust": (.61, .53, .44),
    "concrete_dust": (.68, .61, .52),
    "wood_dust": (.55, .32, .14),
    "glass_dust": (.78, .85, .87),
    "demolition_dust": (.61, .53, .44),
    "steam": (1., 1., 1.),
}


def configure(data):
    # Blender defaults to "velocity". Assigning it before sequence load reports a missing grid.
    data.velocity_unit = 'SECOND'
    data.velocity_scale = 1


def shader(material, albedo, fire, voxel):
    material.use_nodes = True
    material.cycles.volume_interpolation = 'CUBIC'
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    group = tree.nodes.new("ShaderNodeGroup")
    group.location = (-280, 0)
    group.width = 220
    nodes = group.node_tree = bpy.data.node_groups.new("Physika Volume", "ShaderNodeTree")
    nodes["physika_volume"] = True
    for name, kind in (("Albedo", "Color"), ("Extinction", "Float"), ("Emission", "Float")):
        nodes.interface.new_socket(name=name, in_out='INPUT', socket_type="NodeSocket" + kind)
    nodes.interface.new_socket(name="Volume", in_out='OUTPUT', socket_type="NodeSocketShader")
    group.inputs["Albedo"].default_value = (*albedo, 1)
    group.inputs["Extinction"].default_value = 1
    group.inputs["Emission"].default_value = float(fire)
    tree.links.new(group.outputs[0], output.inputs["Volume"])

    def node(kind, x, y):
        n = nodes.nodes.new(kind)
        n.location = (x, y)
        return n

    def attribute(name, y):
        attr = node("ShaderNodeAttribute", -2150, y)
        attr.attribute_name = name
        return attr.outputs["Fac"]

    link = nodes.links.new
    controls = node("NodeGroupInput", -2150, 240)
    volume = node("ShaderNodeVolumePrincipled", -250, 200)
    link(controls.outputs["Albedo"], volume.inputs["Color"])
    volume.inputs["Anisotropy"].default_value = .2
    volume.inputs["Density Attribute"].default_value = ""
    def math(op, a, b, x, y, clamp=False):
        n = node("ShaderNodeMath", x, y)
        n.operation = op
        n.use_clamp = clamp
        for socket, value in zip(n.inputs, (a, b)):
            if isinstance(value, float):
                socket.default_value = value
            else:
                link(value, socket)
        return n.outputs[0]

    density = attribute("density", 0)
    extinction = controls.outputs["Extinction"]
    sigma = math('MULTIPLY', density, extinction, -1920, 0)
    if fire:
        # The one-cell layer narrows after cubic interpolation. Integrate
        # the same optical depth across a normal ray as spacing changes.
        front = attribute("front", -600)
        sheet = math('MULTIPLY', front, front, -1920, -600, True)
        area = math('MULTIPLY', sheet, 1. / voxel, -1700, -600)
        layer = math('MULTIPLY', area, .12, -1480, -600)
        layer = math('MULTIPLY', layer, extinction, -1260, -600)

        # Approximate the steep visible tail of soot radiation below
        # 2000 K. Cycles already applies T^4 to blackbody intensity.
        kelvin = attribute("temperature", -300)
        ratio = math('MULTIPLY', kelvin, 1. / 2000., -1920, -300, True)
        visible = math('POWER', ratio, 8., -1700, -300)
        absorbed = math('SUBTRACT', 1., controls.outputs["Albedo"], -1920, 220, True)
        absorption = math('MULTIPLY', sigma, absorbed, -1700, 0)
        soot = math('MULTIPLY', absorption, visible, -1480, -100)
        thermal = math('ADD', soot, layer, -1040, -180)
        sigma = math('ADD', sigma, layer, -1040, 120)
        gain = controls.outputs["Emission"]
        intensity = math('MULTIPLY', thermal, gain, -810, -180)
        link(intensity, volume.inputs["Blackbody Intensity"])
        volume.inputs["Temperature"].default_value = 1
        volume.inputs["Temperature Attribute"].default_value = "temperature"

        # A weak blue chemiluminescent component survives without soot.
        gas = math('MULTIPLY', area, .001, -1040, -600)
        strength = math('MULTIPLY', gas, gain, -810, -600)
        volume.inputs["Emission Color"].default_value = (.025, .08, .23, 1)
        link(strength, volume.inputs["Emission Strength"])
    link(sigma, volume.inputs["Density"])
    link(volume.outputs[0], node("NodeGroupOutput", 80, 200).inputs["Volume"])
    return group
