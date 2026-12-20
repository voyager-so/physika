# SPDX-License-Identifier: MIT
extends Node3D

func _ready():
	var document := GLTFDocument.new()
	var state := GLTFState.new()
	if document.append_from_file("res://wall.glb", state) != OK:
		push_error("Run bake.py first")
		get_tree().quit(1)
		return
	var scene := document.generate_scene(state, 24)
	add_child(scene)
	var players := scene.find_children("*", "AnimationPlayer", true, false)
	if players.is_empty() or not players[0].has_animation("Physika"):
		get_tree().quit(1)
		return
	var player = players[0]
	player.play("Physika")
	if "--check" in OS.get_cmdline_user_args():
		get_tree().quit(check(scene, player))

func check(scene, player):
	var frames = JSON.parse_string(FileAccess.get_file_as_string("res://poses.json"))
	if not frames or player.current_animation_length < (frames.size() - 1) / 24.0 - 0.0001:
		return 1
	var distance := 0.0
	var angle := 0.0
	for frame in frames.size():
		player.seek(frame / 24.0, true)
		for label in frames[frame]:
			var body = scene.find_child(label, true, false)
			if not body:
				push_error("Missing " + label)
				return 1
			var v = frames[frame][label]
			var p := Vector3(v[0], v[2], -v[1])
			var q := Quaternion(v[3], v[5], -v[4], v[6]).normalized()
			distance = maxf(distance, p.distance_to(body.position))
			var delta = q.inverse() * body.quaternion
			angle = maxf(angle, 2 * atan2(Vector3(delta.x, delta.y, delta.z).length(), abs(delta.w)))
	print("Max position error (m) ", distance, ", max rotation error (rad) ", angle)
	return int(distance > 0.001 or angle > 0.001)
