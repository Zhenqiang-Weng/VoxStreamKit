
    // TM counts 8-row fragments. TN counts adjacent 16-column blocks
    // in the shared INT8 layout. Each (row, column) accumulates K in order.
    uint lane = thread_index_in_simdgroup;
    uint row = ((lane >> 4) << 2) | ((lane >> 1) & 3);
    uint pair = ((lane >> 2) & 2) | (lane & 1);
    uint M = x_shape[1];
    uint tile = thread_position_in_grid.x / 32 * TN;
    uint m = thread_position_in_grid.y * (8*TM) + row;
    uint col = tile * 8 + pair;
    const device half2 *X = reinterpret_cast<const device half2*>(x);
    const device uchar4 *W = reinterpret_cast<const device uchar4*>(w);
    const device half4 *S = reinterpret_cast<const device half4*>(scales);
    const device half4 *B = reinterpret_cast<const device half4*>(biases);
    device half2 *Y = reinterpret_cast<device half2*>(out);

    simdgroup_float8x8 acc[TM][2*TN];
    uint base[TM];
    for (uint i = 0; i < TM; ++i) {
        // Invalid bottom rows still participate in the SIMD instructions.
        base[i] = min(m + i*8, M-1) * (K/2) + pair;
        for (uint j = 0; j < 2*TN; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    }
    for (uint g = 0; g < K/64; ++g) {
        uint block = tile*(K/64) + g;
        half4 scale[TN], bias[TN];
        for (uint j = 0; j < TN; ++j) {
            uint index = (block + j*(K/64))*4 + pair;
            scale[j] = S[index];
            bias[j] = B[index];
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 8; ++k) {
            simdgroup_half8x8 a[TM], b[2*TN];
            for (uint i = 0; i < TM; ++i) {
                half2 v = X[base[i] + g*32 + k*4];
                a[i].thread_elements()[0] = v.x;
                a[i].thread_elements()[1] = v.y;
            }
            for (uint j = 0; j < TN; ++j) {
                uint index = ((block + j*(K/64))*8 + k)*32 + lane;
                half4 v = fma(half4(W[index]), scale[j], bias[j]);
                b[2*j].thread_elements()[0] = v.x;
                b[2*j].thread_elements()[1] = v.y;
                b[2*j+1].thread_elements()[0] = v.z;
                b[2*j+1].thread_elements()[1] = v.w;
            }
            for (uint i = 0; i < TM; ++i)
                for (uint j = 0; j < 2*TN; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
    for (uint i = 0; i < TM; ++i) {
        if (m + 8*i >= M) continue;
        for (uint j = 0; j < 2*TN; ++j) {
            Y[(m + 8*i)*(N/2) + col + 4*j] = half2(
                acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
        }
    }
