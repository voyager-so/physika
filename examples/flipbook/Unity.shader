Shader "Physika/Flipbook" {
    Properties {
        _Beauty ("Beauty", 2D) = "black" {}
        _Motion ("Motion", 2D) = "gray" {}
        _Grid ("Columns, Rows", Vector) = (8,8,0,0)
        _Frames ("Frames", Float) = 64
        _Scale ("Motion scale", Float) = 0
        [Toggle] _Loop ("Loop", Float) = 0
    }
    SubShader {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" }
        Blend One OneMinusSrcAlpha
        ZWrite Off
        Cull Off
        Pass {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"
            sampler2D _Beauty, _Motion;
            float4 _Grid, _Beauty_TexelSize;
            float _Scale, _Frames, _Loop;
            struct Particle {
                float4 position : POSITION;
                float4 color : COLOR;
                float3 uvAge : TEXCOORD0;
            };
            struct Varyings {
                float4 position : SV_POSITION;
                float4 color : COLOR;
                float3 uvAge : TEXCOORD0;
            };
            Varyings vert(Particle p) {
                Varyings o;
                o.position = UnityObjectToClipPos(p.position);
                o.color = p.color;
                o.uvAge = p.uvAge;
                return o;
            }
            float4 sampleTile(float index, float2 uv, float dt) {
                float2 cell = float2(fmod(index, _Grid.x), _Grid.y - 1 - floor(index / _Grid.x));
                float2 edge = 0.5 * _Grid.xy * abs(_Beauty_TexelSize.xy);
                float2 p = (cell + clamp(uv, edge, 1-edge)) / _Grid.xy;
                float2 v = (tex2D(_Motion, p).rg * 255 - 128) * (_Scale / 127);
                return tex2D(_Beauty, (cell + clamp(uv - dt*v, edge, 1-edge)) / _Grid.xy);
            }
            float4 frag(Varyings i) : SV_Target {
                float f = i.uvAge.z * _Frames;
                f = _Loop ? fmod(f, _Frames) : min(f, _Frames-1);
                float a = floor(f);
                float b = _Loop ? fmod(a+1, _Frames) : min(a+1, _Frames-1);
                float t = frac(f);
                float4 c = lerp(sampleTile(a,i.uvAge.xy,t), sampleTile(b,i.uvAge.xy,t-1), t);
                return c * float4(i.color.rgb, 1) * i.color.a;
            }
            ENDCG
        }
    }
}
