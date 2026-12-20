// SPDX-License-Identifier: MIT OR Apache-2.0
[[vk::binding(0,0)]] RWStructuredBuffer<uint> words;
[shader("compute")]
[numthreads(1,1,1)]
void increment(uint3 id : SV_DispatchThreadID) { words[id.x] += 1; }
