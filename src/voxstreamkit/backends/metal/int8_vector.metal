
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tile = threadgroup_position_in_grid.x;
    uint row = ((lane >> 4) << 2) | ((lane >> 1) & 3);
    uint pair = ((lane >> 2) & 2) | (lane & 1);
    const device uchar4 *W = reinterpret_cast<const device uchar4*>(w);
    const device half4 *S = reinterpret_cast<const device half4*>(scales);
    const device half4 *B = reinterpret_cast<const device half4*>(biases);
    device half2 *Y = reinterpret_cast<device half2*>(out);
    float4 acc[M];
    for (uint i = 0; i < M; ++i) acc[i] = 0.0f;
    for (uint g = sg; g < K/64; g += SG) {
        uint block = tile*(K/64) + g;
        half4 scale = S[block*4 + pair];
        half4 bias = B[block*4 + pair];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 8; ++k) {
            half4 v = fma(half4(W[(block*8 + k)*32 + lane]), scale, bias);
            for (uint i = 0; i < M; ++i)
                acc[i] += float4(v) * float(x[i*K+g*64+k*8+row]);
        }
    }
    threadgroup float4 partial[SG*4*M];
    for (uint i = 0; i < M; ++i) {
        float4 r = acc[i];
        r += simd_shuffle_xor(r, 2);
        r += simd_shuffle_xor(r, 4);
        r += simd_shuffle_xor(r, 16);
        if (row == 0) partial[(sg*M+i)*4+pair] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint j = thread_index_in_threadgroup;
    if (j < 4*M) {
        float4 r = 0.0f;
        for (uint s = 0; s < SG; ++s) r += partial[s*M*4+j];
        uint dst = (j/4)*(N/2) + tile*8 + j%4;
        Y[dst] = half2(r.xy);
        Y[dst+4] = half2(r.zw);
    }
