// Niagara sprite material Custom expression, float4 output.
float f = Loop > 0.5 ? fmod(Frame, Frames) : min(Frame, Frames - 1);
float a = floor(f);
float b = Loop > 0.5 ? fmod(a + 1, Frames) : min(a + 1, Frames - 1);
float2 edge = 0.5 / Tile;
float4 result = 0;
[unroll] for (int i = 0; i < 2; ++i) {
    float index = i == 0 ? a : b;
    float2 cell = float2(fmod(index, Grid.x), floor(index / Grid.x));
    float2 p = (cell + clamp(UV, edge, 1-edge)) / Grid;
    float2 v = (Texture2DSample(Motion, MotionSampler, p).rg * 255 - 128) * (Scale / 127);
    v.y = -v.y;
    float dt = frac(f) - i;
    p = (cell + clamp(UV - dt*v, edge, 1-edge)) / Grid;
    result += Texture2DSample(Beauty, BeautySampler, p) * (1 - abs(dt));
}
return result;
