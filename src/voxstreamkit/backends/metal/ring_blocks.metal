
    uint lane = thread_index_in_simdgroup;
    uint row = ((lane >> 4) << 2) | ((lane >> 1) & 3);
    uint col = ((lane >> 2) & 2) | (lane & 1);
    uint head = threadgroup_position_in_grid.x;
    uint tile = threadgroup_position_in_grid.y * 8;
    uint n = q_shape[2], cap = keys_shape[2];
    uint t = min(tile + row, n - 1);
    uint end = plan[1] - n + t + 1 - (t < plan[2] ? plan[3] : 0u);
    uint hi = min(tile + 8, n);
    uint stop = plan[1] - n + hi - (hi <= plan[2] ? plan[3] : 0u);
    const device half2 *Q = reinterpret_cast<const device half2*>(
        q + head * q_strides[1] + t * 128);
    const device half *K = keys + (head / 2) * cap * 128;
    const device half2 *V = reinterpret_cast<const device half2*>(
        values + (head / 2) * cap * 128);
    simdgroup_half8x8 query[16];
    simdgroup_float8x8 acc[16];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 16; ++d) {
        half2 pair = Q[4*d + col];
        query[d].thread_elements()[0] = pair.x;
        query[d].thread_elements()[1] = pair.y;
        acc[d] = simdgroup_float8x8(0.0f);
    }
    float peak = -1e30f, denom = 0.0f;
    for (uint start = 0; start < stop; start += 16) {
        simdgroup_float8x8 dots[2];
        uint addr[2];
        float2 logits[2];
        float next = peak;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            // Origin and capacity are aligned to eight, including after a grow.
            addr[j] = (plan[0] + start + j*8) % cap;
            dots[j] = simdgroup_float8x8(0.0f);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 16; ++d) {
                simdgroup_half8x8 key;
                simdgroup_load(key, K + addr[j]*128 + d*8, 128, ulong2(0), true);
                simdgroup_multiply_accumulate(dots[j], query[d], key, dots[j]);
            }
            uint index = start + j*8 + col*2;
            float2 z = float2(dots[j].thread_elements()[0], dots[j].thread_elements()[1]);
            // log2(e) / sqrt(head dimension)
            z *= 0.1275174308246f;
            logits[j] = select(float2(-1e30f), z, uint2(index,index+1) < end);
            next = max(next, max(logits[j].x, logits[j].y));
        }
        next = max(next, simd_shuffle_xor(next, 1));
        next = max(next, simd_shuffle_xor(next, 8));
        float rescale = metal::fast::exp2(peak - next);
        float sum = 0.0f;
        simdgroup_half8x8 weights[2];
        for (uint j = 0; j < 2; ++j) {
            float2 p = metal::fast::exp2(logits[j] - next);
            sum += p.x + p.y;
            weights[j].thread_elements()[0] = half(p.x);
            weights[j].thread_elements()[1] = half(p.y);
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        denom = denom * rescale + sum;
        peak = next;
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16; ++d) {
            acc[d].thread_elements()[0] *= rescale;
            acc[d].thread_elements()[1] *= rescale;
            for (uint j = 0; j < 2; ++j) {
                bool valid = start + j*8 + row < stop;
                half2 v = valid ? V[(addr[j]+row)*64 + d*4 + col] : half2(0);
                simdgroup_half8x8 value;
                value.thread_elements()[0] = v.x;
                value.thread_elements()[1] = v.y;
                simdgroup_multiply_accumulate(acc[d], weights[j], value, acc[d]);
            }
        }
    }
    if (tile + row >= n) return;
    device half2 *Y = reinterpret_cast<device half2*>(out) + (head*n + t)*64;
    for (uint d = 0; d < 16; ++d) {
        Y[d*4 + col] = half2(acc[d].thread_elements()[0] / denom,
                             acc[d].thread_elements()[1] / denom);
    }
