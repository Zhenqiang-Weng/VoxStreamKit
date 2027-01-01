
    uint lane = thread_index_in_simdgroup;
    uint group = simdgroup_index_in_threadgroup;
    uint head = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint cap = keys_shape[2], n = q_shape[2];
    uint end = plan[1] - n + row + 1 - (row < plan[2] ? plan[3] : 0u);
    const device half4 *Q = reinterpret_cast<const device half4*>(
        q + head * q_strides[1] + row * 128);
    const device half4 *K = reinterpret_cast<const device half4*>(keys);
    const device half4 *V = reinterpret_cast<const device half4*>(values);
    float4 query = float4(Q[lane]) * 0.08838834764831845f;
    float4 acc = 0.0f;
    float peak = -1e30f, norm = 0.0f;
    for (uint i = group; i < end; i += 32) {
        uint physical = plan[0] + i;
        if (physical >= cap) physical -= cap;
        uint base = ((head/2)*cap + physical)*32 + lane;
        float score = simd_sum(dot(query, float4(K[base])));
        float next = max(peak, score);
        float a = metal::fast::exp(peak - next);
        float b = metal::fast::exp(score - next);
        acc = acc * a + float4(V[base]) * b;
        norm = norm * a + b;
        peak = next;
    }
    threadgroup float4 partial[32*33];
    threadgroup float2 stats[32];
    partial[33*group + lane] = acc;
    if (!lane) stats[group] = float2(peak, norm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 s = stats[lane];
    float weight = metal::fast::exp(s.x - simd_max(s.x));
    float inverse = 1.0f / simd_sum(s.y * weight);
    float4 total = simd_sum(partial[33*lane + group] * weight);
    if (!lane) {
        device half4 *Y = reinterpret_cast<device half4*>(out);
        Y[(head*n + row)*32 + group] = half4(total * inverse);
    }
