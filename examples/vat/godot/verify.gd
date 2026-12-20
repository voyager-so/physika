# Draw one probe per slot. Keep the playback math and replace projection with
# a pixel grid. Red means outside tolerance, green means inside, black is missing.
extends RefCounted

func check(player, reference):
    var src = player.body.mesh.surface_get_arrays(0)
    var count := int(player.info.count)
    var width := int(player.info.width)
    var rows := int(player.info.rows)
    var vertices := PackedVector3Array()
    var uv := PackedVector2Array()
    vertices.resize(count)
    uv.resize(count)
    for j in src[Mesh.ARRAY_VERTEX].size():
        var coord = src[Mesh.ARRAY_TEX_UV][j]
        var i := int(coord.x * width) + width * int(coord.y * rows)
        if uv[i] == Vector2.ZERO:
            vertices[i] = src[Mesh.ARRAY_VERTEX][j]
            uv[i] = coord
    var arrays := []
    arrays.resize(Mesh.ARRAY_MAX)
    arrays[Mesh.ARRAY_VERTEX] = vertices
    arrays[Mesh.ARRAY_TEX_UV] = uv
    var mesh := ArrayMesh.new()
    mesh.add_surface_from_arrays(Mesh.PRIMITIVE_POINTS, arrays)
    player.body.mesh = mesh
    var shader := Shader.new()
    var code = player.material.shader.code.replace("cull_disabled", "unshaded")
    shader.code = code.replace("void vertex()", """
uniform sampler2D reference : filter_nearest;
varying float error;
void vertex()""").replace("NORMAL = soft ? q.xyz : rotate_q(q, NORMAL);", """
    ivec2 pixel = ivec2(VERTEX_ID % 256, VERTEX_ID / 256);
    error = distance(VERTEX, texelFetch(reference, pixel, 0).xyz);
    POSITION = vec4((vec2(pixel) + 0.5) / 128.0 - 1.0, 0.5, 1.0);
    POINT_SIZE = 1.0;
""") + """
void fragment() {
    ALBEDO = error <= 0.0001 ? vec3(0,1,0) : vec3(1,0,0);
}"""
    player.material.shader = shader
    var viewport = player.get_viewport()
    for k in [0, int(player.info.frames / 2), int(player.info.frames) - 1]:
        var bytes := FileAccess.get_file_as_bytes(reference.path_join(str(k) + ".bin"))
        var image := Image.create_from_data(256, 256, false, Image.FORMAT_RGBAF, bytes)
        player.material.set_shader_parameter("reference", ImageTexture.create_from_image(image))
        player.material.set_shader_parameter("frame", k)
        await RenderingServer.frame_post_draw
        var result = viewport.get_texture().get_image()
        var passed := 0
        for y in result.get_height():
            for x in result.get_width():
                if result.get_pixel(x, y).g > 0.95:
                    passed += 1
        print("Frame ", k, " within 0.1 mm: ", passed, "/", count)
        if passed != count:
            player.get_tree().quit(1)
            return
    player.get_tree().quit()
