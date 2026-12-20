// URP Shader Graph Custom Function (File, Float), glTFast object space.
#ifndef PHYSIKA_VAT_INCLUDED
#define PHYSIKA_VAT_INCLUDED
float3 PhysikaRotate(float4 q, float3 v)
{
    return v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

void PhysikaVAT_float(UnityTexture2D Positions, UnityTexture2D Directions,
    float3 Rest, float3 RestNormal, float2 UV, float Seconds, float FPS,
    float Frames, float Soft, out float3 Position, out float3 Normal)
{
    float frame = floor(fmod(Seconds * FPS, Frames));
    float2 at = float2(UV.x, 1 - (frame + 1 - UV.y) / Frames);
    float4 p = Positions.tex.SampleLevel(Positions.samplerstate, at, 0);
    float4 q = Directions.tex.SampleLevel(Directions.samplerstate, at, 0);
    float3 mirror = float3(-1, 1, 1);
    float3 offset = PhysikaRotate(q, Rest * mirror);
    Position = mirror * (p.xyz + (Soft > 0.5 ? 0 : p.w * offset));
    Normal = mirror * (Soft > 0.5 ? q.xyz : PhysikaRotate(q, RestNormal * mirror));
}
#endif
