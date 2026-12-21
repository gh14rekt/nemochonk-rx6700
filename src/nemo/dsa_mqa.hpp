#pragma once

// Included inside nemo::dsa_detail. Only sparse rows: all tiles
// are full, and merge consumes the same per-head partials as attend<true>.
const int mqa_heads = [] {
    const char* s = std::getenv("NEMO_DSA_MQA");
    if (s && (s[0] == '2' || s[0] == '4') && !s[1]) return s[0] - '0';
    return 1;
}();

template<int group>
__global__ __launch_bounds__(64) void attend_mqa(const float* q, const float* cache,
                                                 const int* ids, float* partial) {
    static_assert(heads % group == 0 && dim == 256 && tile == 32 && top % tile == 0 && top > tile);
    constexpr int tiles = top/tile, rounds = tile/4;
    const int row = blockIdx.z, part = blockIdx.y, h0 = blockIdx.x * group;
    const int lane = threadIdx.x, d = (lane & 15)*4;
    ids += row*top + part*tile + (lane >> 4);
    q += (row*heads + h0)*dim;
    partial += ((row*heads + h0)*tiles + part)*stride;

    // Four 16-lane dots per head. Interleave independent heads, never
    // channels within a dot or keys within a value accumulation.
    int offsets[rounds];
    float p[rounds][group], mx[group];
#pragma unroll
    for (int h = 0; h < group; ++h) mx[h] = -3.402823466e38f;
#pragma unroll
    for (int r = 0; r < rounds; ++r) {
        offsets[r] = ids[4*r]*kv_stride + d/2*pair_slots;
        float dot[group] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const H4 k = load4(cache + offsets[r] + 32*j*pair_slots);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const float key = float(k[z]);
#pragma unroll
                for (int h = 0; h < group; ++h) dot[h] += q[h*dim+d+64*j+z] * key;
            }
        }
#pragma unroll
        for (int h = 0; h < group; ++h) {
            p[r][h] = sum<16>(dot[h]) * 0.0625f;
            mx[h] = fmaxf(mx[h], p[r][h]);
        }
    }
#pragma unroll
    for (int h = 0; h < group; ++h) {
        float m = mx[h];
        m = fmaxf(m, nemo_wave::exchange(m, 16, 64));
        m = fmaxf(m, nemo_wave::exchange(m, 32, 64));
        float mass = 0;
#pragma unroll
        for (int r = 0; r < rounds; ++r) {
            p[r][h] = expf(p[r][h] - m);
            mass += p[r][h];
        }
        mass += nemo_wave::exchange(mass, 16, 64);
        mass += nemo_wave::exchange(mass, 32, 64);
        if (!lane) {
            partial[h*tiles*stride+dim] = m;
            partial[h*tiles*stride+dim+1] = mass;
        }
    }

    // Keep only four output channels per head live through the eight
    // gathers. Each gathered vector is loaded and widened once per wave.
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        float acc[group][4] = {};
#pragma unroll
        for (int r = 0; r < rounds; ++r) {
            const H4 v = load4(cache + offsets[r] + (dim/2 + 32*j)*pair_slots);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const float value = float(v[z]);
#pragma unroll
                for (int h = 0; h < group; ++h) acc[h][z] += p[r][h] * value;
            }
        }
#pragma unroll
        for (int h = 0; h < group; ++h) {
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                float a = acc[h][z];
                a += nemo_wave::exchange(a, 16, 64);
                a += nemo_wave::exchange(a, 32, 64);
                if (lane < 16) partial[h*tiles*stride+d+64*j+z] = a;
            }
        }
    }
}
