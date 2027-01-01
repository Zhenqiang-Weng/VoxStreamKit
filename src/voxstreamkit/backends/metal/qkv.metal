
    uint h = thread_position_in_grid.x / 32;
    uint t = thread_position_in_grid.y;
    uint n = packed_shape[1];
    uint d = 4 * thread_index_in_simdgroup;
    uint m = slots_shape[0];
    int row = slots[2*t];
    float position = float(slots[2*t+1]);
    bool past = row < 0;
    if (past && h < 16) return;  // Reused tokens don't issue queries.
    uint src = past ? ((h%8)*(m-n) + uint(~row))*128 + d : (32*uint(row)+h)*128 + d;
    if (h >= 24) {
        uint dst = ((h - 24) * m + t) * 128 + d;
        for (uint i = 0; i < 4; ++i) values[dst+i] = past ? old_v[src+i] : packed[src+i];
        return;
    }

    half x[4];
    if (past) {
        // Already normalized and rotated. Apply just the change in audio length.
        for (uint i = 0; i < 4; ++i) x[i] = old_k[src+i];
    } else {
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            x[i] = packed[src+i];
            sum += float(x[i]) * float(x[i]);
        }
        float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1e-6f);
        for (uint i = 0; i < 4; ++i) {
            half w = h < 16 ? qw[d+i] : kw[d+i];
            x[i] = half(float(x[i]) * inv) * w;
        }
    }
    uint dst = (h < 16 ? h*n + uint(row) : (h-16)*m + t) * 128 + d;
    for (uint i = 0; i < 4; ++i) {
        float u = float(x[i]);
        float other = simd_shuffle_xor(u, 16);
        // log2(1_000_000) as float, with the same frequency ramp as fast.rope.
        float angle = position * metal::exp2(-float((d+i)%64) * (19.931568569324174f / 64));
        float c = metal::fast::cos(angle), s = metal::fast::sin(angle);
        half result = half(d < 64 ? u*c - other*s : other*s + u*c);
        if (h < 16) queries[dst+i] = result;
        else keys[dst+i] = result;
    }
