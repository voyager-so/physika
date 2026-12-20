shader_type spatial;
render_mode cull_disabled;

uniform sampler2D positions : filter_nearest, repeat_disable;
uniform sampler2D directions : filter_nearest, repeat_disable;
uniform int rows;
uniform int frame;
uniform bool soft;

vec3 rotate_q(vec4 q, vec3 v) {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

void vertex() {
    ivec2 rest = ivec2(UV * vec2(float(textureSize(positions, 0).x), float(rows)));
    ivec2 at = rest + ivec2(0, rows * frame);
    vec4 p = texelFetch(positions, at, 0);
    vec4 q = texelFetch(directions, at, 0);
    VERTEX = soft ? p.xyz : p.xyz + p.w * rotate_q(q, VERTEX);
    NORMAL = soft ? q.xyz : rotate_q(q, NORMAL);
}
