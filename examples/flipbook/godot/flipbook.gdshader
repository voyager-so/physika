shader_type canvas_item;
render_mode unshaded, blend_premul_alpha;

uniform sampler2D beauty : filter_linear, repeat_disable;
uniform sampler2D motion : filter_linear, repeat_disable;
uniform vec2 grid;
uniform float frames;
uniform float frame;
uniform float motion_scale;
uniform bool looping;
uniform bool particle_age = false;
varying float playhead;

void vertex() {
    playhead = particle_age ? INSTANCE_CUSTOM.y * frames : frame;
}

vec2 atlas(float index, vec2 uv) {
    vec2 tile = vec2(mod(index, grid.x), floor(index / grid.x));
    vec2 edge = 0.5 * grid / vec2(textureSize(beauty, 0));
    return (tile + clamp(uv, edge, 1.0 - edge)) / grid;
}

vec4 warp(float index, vec2 uv, float dt) {
    vec2 v = (texture(motion, atlas(index, uv)).rg * 255.0 - 128.0) / 127.0;
    return texture(beauty, atlas(index, uv - dt * motion_scale * v * vec2(1.0, -1.0)));
}

void fragment() {
    float f = looping ? mod(playhead, frames) : clamp(playhead, 0.0, frames - 1.0);
    float a = floor(f);
    float b = looping ? mod(a + 1.0, frames) : min(a + 1.0, frames - 1.0);
    float t = fract(f);
    COLOR = mix(warp(a, UV, t), warp(b, UV, t - 1.0), t);
}
