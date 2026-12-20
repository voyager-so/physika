extends ColorRect

var elapsed := 0.0
var fps := 0.0
var verifying := false

func _ready():
    var args := OS.get_cmdline_user_args()
    if args.is_empty():
        push_error("Pass -- /absolute/path/to/atlas [verify]")
        get_tree().quit(1)
        return
    var folder := args[0]
    var meta = JSON.parse_string(FileAccess.get_file_as_string(folder.path_join("flipbook.json")))
    material = ShaderMaterial.new()
    material.shader = preload("res://flipbook.gdshader")
    for key in ["beauty", "motion"]:
        var img := Image.load_from_file(folder.path_join(key + ".png"))
        material.set_shader_parameter(key, ImageTexture.create_from_image(img))
    material.set_shader_parameter("grid", Vector2(meta.grid[0], meta.grid[1]))
    material.set_shader_parameter("frames", meta.frames)
    material.set_shader_parameter("looping", meta.loop)
    material.set_shader_parameter("motion_scale", meta.motion_scale)
    fps = meta.fps
    verifying = args.has("verify")
    if verifying:
        await verify(meta)

func _process(delta):
    if not verifying and fps > 0:
        elapsed += delta
        material.set_shader_parameter("frame", elapsed * fps)

func sample_at(f: float) -> Image:
    material.set_shader_parameter("frame", f)
    await RenderingServer.frame_post_draw
    return get_viewport().get_texture().get_image()

func verify(meta):
    # Render both sides of every boundary, including the wrap or final hold.
    get_viewport().transparent_bg = true
    var peak := 0.0
    var jump := 0.0
    var warp := 0.0
    for i in range(1, int(meta.frames) + 1):
        var left := await sample_at(i - 0.0001)
        var right := await sample_at(i + 0.0001)
        var mid := await sample_at(i - 0.5)
        material.set_shader_parameter("motion_scale", 0.0)
        var plain := await sample_at(i - 0.5)
        material.set_shader_parameter("motion_scale", meta.motion_scale)
        for y in range(0, mid.get_height(), 2):
            for x in range(0, mid.get_width(), 2):
                peak = maxf(peak, mid.get_pixel(x,y).a)
                var diff := (left.get_pixel(x,y) - right.get_pixel(x,y))
                jump = maxf(jump, maxf(maxf(absf(diff.r), absf(diff.g)), maxf(absf(diff.b), absf(diff.a))))
                warp = maxf(warp, absf(mid.get_pixel(x,y).a - plain.get_pixel(x,y).a))
    print("frames=", meta.frames, " peak=", peak, " boundary jump=", jump, " motion effect=", warp)
    get_tree().quit(0 if peak > 0 and jump < 0.03 and warp > 0 else 1)
