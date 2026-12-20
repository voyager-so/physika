extends Node3D

var material := ShaderMaterial.new()
var body := MeshInstance3D.new()
var elapsed := 0.0
var info: Dictionary

func _ready():
    var args := OS.get_cmdline_user_args()
    if args.is_empty():
        push_error("Pass an absolute .vat directory after --")
        get_tree().quit(1)
        return
    var folder := args[0]
    info = JSON.parse_string(FileAccess.get_file_as_string(folder.path_join("vat.json")))
    var doc := GLTFDocument.new()
    var state := GLTFState.new()
    if doc.append_from_file(folder.path_join("mesh.glb"), state) != OK:
        get_tree().quit(1)
        return
    # Preserve float positions and lookup UVs across the entire demolition.
    var mesh := ArrayMesh.new()
    var source = state.get_meshes()[0].mesh
    mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, source.get_surface_arrays(0))
    body.mesh = mesh
    material.shader = preload("res://vat.gdshader")
    for key in ["position", "direction"]:
        var image := Image.load_from_file(folder.path_join(key + ".exr"))
        if not image or image.get_format() != Image.FORMAT_RGBAF:
            push_error("Expected full float EXR")
            get_tree().quit(1)
            return
        material.set_shader_parameter(key + "s", ImageTexture.create_from_image(image))
    material.set_shader_parameter("rows", int(info.rows))
    material.set_shader_parameter("soft", info.soft)
    body.material_override = material
    var low := Vector3(info.min[0], info.min[1], info.min[2])
    var high := Vector3(info.max[0], info.max[1], info.max[2])
    body.custom_aabb = AABB(low, high - low).grow(0.01)
    add_child(body)
    var rest := body.mesh.get_aabb()
    if not info.soft:
        var a = info.rest_min
        var b = info.rest_max
        var start := Vector3(a[0], a[1], a[2])
        rest = AABB(start, Vector3(b[0], b[1], b[2]) - start)
    var center := rest.get_center()
    var distance := maxf(rest.size.y * 1.5, 4.0)
    $Camera.position = center + Vector3(0.65, 0.35, 1) * distance
    $Camera.look_at(center)
    if args.size() > 1:
        set_process(false)
        await preload("res://verify.gd").new().check(self, args[1])

func _process(delta):
    material.set_shader_parameter("frame", int(elapsed * info.fps) % int(info.frames))
    elapsed += delta
