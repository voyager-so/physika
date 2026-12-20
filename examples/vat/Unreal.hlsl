// UE Material Function Custom node. Local space is (-Z, X, Y) in cm.
float frame = floor(fmod(Seconds * FPS, Frames));
float2 at = float2(UV.x, (frame + UV.y) / Frames);
float4 p = Texture2DSampleLevel(Positions, PositionsSampler, at, 0);
float4 q = Texture2DSampleLevel(Directions, DirectionsSampler, at, 0);
float3 local = float3(Rest.y, Rest.z, -Rest.x) * 0.01;
float3 n = float3(RestNormal.y, RestNormal.z, -RestNormal.x);
float3 offset = local + 2 * cross(q.xyz, cross(q.xyz, local) + q.w * local);
float3 pos = p.xyz + (Soft > 0.5 ? 0 : p.w * offset);
n = Soft > 0.5 ? q.xyz : n + 2 * cross(q.xyz, cross(q.xyz, n) + q.w * n);
AnimatedNormal = float3(-n.z, n.x, n.y);
return float3(-pos.z, pos.x, pos.y) * 100 - Rest;
