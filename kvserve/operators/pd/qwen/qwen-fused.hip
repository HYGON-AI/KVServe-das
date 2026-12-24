// Qwen TP4: one local FP8 head of width 256, four 64-token pages per group.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
constexpr int Width = 256;
constexpr int Tokens = 256;
constexpr int Page = 64;
constexpr int Lanes = 32;
constexpr int Stripes = Width / Lanes;

__device__ __forceinline__ uint16_t bf_bits(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return static_cast<uint16_t>((bits >> 16) | 0x40u);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float bf_value(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float bf_round(float value) {
    return bf_value(bf_bits(value));
}

template<bool ChannelMajor>
__device__ __forceinline__ int64_t physical(int64_t page, int token, int channel) {
    return page * (Page * Width) +
           (ChannelMajor ? channel * Page + token : token * Width + channel);
}

__device__ __forceinline__ void butterfly(float (&values)[Stripes], int lane) {
    #pragma unroll
    for (int stripe = 0; stripe < Stripes; ++stripe) {
        float value = values[stripe];
        #pragma unroll
        for (int step = 1; step < Lanes; step *= 2) {
            const float partner = __shfl_xor(value, step, Lanes);
            value = bf_round(lane & step ? partner - value : value + partner);
        }
        values[stripe] = value;
    }
    #pragma unroll
    for (int step = 1; step < Stripes; step *= 2) {
        #pragma unroll
        for (int index = 0; index < Stripes; ++index) {
            if ((index & step) == 0) {
                float a = values[index], b = values[index + step];
                values[index] = bf_round(a + b);
                values[index + step] = bf_round(a - b);
            }
        }
    }
    #pragma unroll
    for (int stripe = 0; stripe < Stripes; ++stripe)
        values[stripe] = bf_round(values[stripe] * 0.0625f);
}

template<bool ChannelMajor>
__device__ __forceinline__ void forward(const uint8_t* cache, const int64_t* pages,
        const uint16_t* signs, const uint16_t* fp8_bf16, int token, int lane,
        float (&values)[Stripes]) {
    int64_t page = pages[token / Page];
    #pragma unroll
    for (int stripe = 0; stripe < Stripes; ++stripe) {
        int d = lane + stripe * Lanes;
        uint8_t byte = cache[physical<ChannelMajor>(page, token % Page, d)];
        values[stripe] = bf_round(bf_value(fp8_bf16[byte]) * bf_value(signs[d]));
    }
    butterfly(values, lane);
}

__device__ __forceinline__ float store_scale(
        uint16_t* minimum, uint16_t* scales, int index, float lo, float hi, int levels) {
    const float scale = bf_round(fmaxf(bf_round(hi - lo), bf_round(1e-5f)) / float(levels - 1));
    minimum[index] = bf_bits(lo);
    scales[index] = bf_bits(scale);
    return scale;
}

__device__ __forceinline__ uint8_t code(float value, float lo, float scale, int levels) {
    const float ratio = bf_round(bf_round(value - lo) / scale);
    // Keep the legacy low-precision bound, but a byte cannot represent 256.
    return static_cast<uint8_t>(min(min(levels, 255), max(0, __float2int_rn(ratio))));
}

template<bool ChannelMajor>
__global__ __launch_bounds__(512) void pack_key(
        const int64_t* pointers, const int64_t* pages, const uint16_t* signs,
        const int* precision, const uint16_t* fp8_bf16,
        uint8_t* codes, uint16_t* minimum, uint16_t* scales, int groups) {
    constexpr int Rows = 512 / Lanes;
    constexpr int Repeats = Tokens / Rows;
    int layer = blockIdx.x / groups;
    int group = blockIdx.x % groups;
    const auto* cache = reinterpret_cast<const uint8_t*>(pointers[layer]);
    pages += group * (Tokens / Page);
    signs += layer * Width;
    const int levels = precision[layer];
    int lane = threadIdx.x % Lanes, row = threadIdx.x / Lanes;
    __shared__ float lows[Rows][Width], highs[Rows][Width];
    __shared__ float final_lo[Width], final_scale[Width];
    uint32_t values_packed[Repeats][Stripes / 2];
    float lo[Stripes], hi[Stripes];
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        lo[d] = INFINITY;
        hi[d] = -INFINITY;
    }
    #pragma unroll
    for (int i = 0; i < Repeats; ++i) {
        float values[Stripes];
        forward<ChannelMajor>(cache, pages, signs, fp8_bf16, row + i * Rows, lane, values);
        #pragma unroll
        for (int d = 0; d < Stripes; ++d) {
            lo[d] = fminf(lo[d], values[d]);
            hi[d] = fmaxf(hi[d], values[d]);
        }
        #pragma unroll
        for (int d = 0; d < Stripes / 2; ++d)
            values_packed[i][d] = uint32_t(bf_bits(values[2*d])) |
                                  (uint32_t(bf_bits(values[2*d + 1])) << 16);
    }
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        int col = lane + d * Lanes;
        lows[row][col] = lo[d];
        highs[row][col] = hi[d];
    }
    __syncthreads();
    if (threadIdx.x < Width) {
        int d = threadIdx.x;
        float a = INFINITY, b = -INFINITY;
        #pragma unroll
        for (int i = 0; i < Rows; ++i) {
            a = fminf(a, lows[i][d]);
            b = fmaxf(b, highs[i][d]);
        }
        final_lo[d] = a;
        final_scale[d] = store_scale(minimum, scales, blockIdx.x * Width + d, a, b, levels);
    }
    __syncthreads();
    codes += blockIdx.x * Tokens * Width;
    #pragma unroll
    for (int i = 0; i < Repeats; ++i) {
        int token = row + i * Rows;
        #pragma unroll
        for (int d = 0; d < Stripes; ++d) {
            int col = lane + d * Lanes;
            uint16_t bits = values_packed[i][d / 2] >> ((d % 2) * 16);
            codes[token * Width + col] = code(bf_value(bits), final_lo[col], final_scale[col], levels);
        }
    }
}

template<bool ChannelMajor>
__global__ __launch_bounds__(128) void pack_value(
        const int64_t* pointers, const int64_t* pages, const uint16_t* signs,
        const int* precision, const uint16_t* fp8_bf16,
        uint8_t* codes, uint16_t* minimum, uint16_t* scales, int groups) {
    int record = blockIdx.x * 4 + threadIdx.x / Lanes;
    int token = record % Tokens, lg = record / Tokens, layer = lg / groups, group = lg % groups;
    int lane = threadIdx.x % Lanes;
    float values[Stripes], lo = INFINITY, hi = -INFINITY;
    forward<ChannelMajor>(reinterpret_cast<const uint8_t*>(pointers[layer]),
                          pages + group * (Tokens / Page), signs + layer * Width,
                          fp8_bf16, token, lane, values);
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        lo = fminf(lo, values[d]);
        hi = fmaxf(hi, values[d]);
    }
    #pragma unroll
    for (int step = 1; step < Lanes; step *= 2) {
        lo = fminf(lo, __shfl_xor(lo, step, Lanes));
        hi = fmaxf(hi, __shfl_xor(hi, step, Lanes));
    }
    const int levels = precision[layer];
    uint32_t stats = 0;
    if (lane == 0) {
        const float scale = bf_round(fmaxf(bf_round(hi - lo), bf_round(1e-5f)) / float(levels - 1));
        const uint16_t low = bf_bits(lo), step = bf_bits(scale);
        minimum[record] = low;
        scales[record] = step;
        stats = uint32_t(low) | (uint32_t(step) << 16);
    }
    stats = __shfl(stats, 0, Lanes);
    lo = bf_value(static_cast<uint16_t>(stats));
    const float scale = bf_value(static_cast<uint16_t>(stats >> 16));
    #pragma unroll
    for (int d = 0; d < Stripes; ++d)
        codes[record * Width + lane + d * Lanes] = code(values[d], lo, scale, levels);
}

template<bool ChannelMajor, bool Key>
__global__ __launch_bounds__(128) void restore(
        const int64_t* pointers, const int64_t* pages, const uint16_t* signs,
        const uint8_t* bf16_fp8, const uint8_t* codes,
        const uint16_t* minimum, const uint16_t* scales, int groups) {
    int record = blockIdx.x * 4 + threadIdx.x / Lanes;
    int token = record % Tokens, lg = record / Tokens, layer = lg / groups, group = lg % groups;
    int lane = threadIdx.x % Lanes;
    float values[Stripes];
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        int col = lane + d * Lanes;
        int stat = Key ? lg * Width + col : record;
        float value = float(codes[record * Width + col]);
        values[d] = bf_round(bf_round(value * bf_value(scales[stat])) + bf_value(minimum[stat]));
    }
    butterfly(values, lane);
    auto* cache = reinterpret_cast<uint8_t*>(pointers[layer]);
    int64_t page = pages[group * (Tokens / Page) + token / Page];
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        int col = lane + d * Lanes;
        uint16_t bits = bf_bits(values[d] * bf_value(signs[layer * Width + col]));
        cache[physical<ChannelMajor>(page, token % Page, col)] = bf16_fp8[bits];
    }
}
}

extern "C" int qwen_pack(const int64_t* pointers, const int64_t* pages,
        const uint16_t* signs, const int* precision, const uint16_t* fp8_bf16,
        uint8_t* codes, uint16_t* minimum, uint16_t* scales,
        int layers, int groups, int key, int channel_major, hipStream_t stream) {
    // The adapter validates the per-layer device precision table at initialization.
    if (layers != 12 || groups <= 0 || !precision) return -1;
    int lg = layers * groups;
    if (key && channel_major)
        pack_key<true><<<lg,512,0,stream>>>(pointers,pages,signs,precision,fp8_bf16,codes,minimum,scales,groups);
    else if (key)
        pack_key<false><<<lg,512,0,stream>>>(pointers,pages,signs,precision,fp8_bf16,codes,minimum,scales,groups);
    else if (channel_major)
        pack_value<true><<<lg * 64,128,0,stream>>>(pointers,pages,signs,precision,fp8_bf16,codes,minimum,scales,groups);
    else
        pack_value<false><<<lg * 64,128,0,stream>>>(pointers,pages,signs,precision,fp8_bf16,codes,minimum,scales,groups);
    return hipGetLastError();
}

extern "C" int qwen_restore(const int64_t* pointers, const int64_t* pages,
        const uint16_t* signs, const uint8_t* bf16_fp8, const uint8_t* codes,
        const uint16_t* minimum, const uint16_t* scales,
        int layers, int groups, int key, int channel_major, hipStream_t stream) {
    if (layers != 12 || groups <= 0) return -1;
    int grid = layers * groups * 64;
    if (key && channel_major)
        restore<true,true><<<grid,128,0,stream>>>(pointers,pages,signs,bf16_fp8,codes,minimum,scales,groups);
    else if (key)
        restore<false,true><<<grid,128,0,stream>>>(pointers,pages,signs,bf16_fp8,codes,minimum,scales,groups);
    else if (channel_major)
        restore<true,false><<<grid,128,0,stream>>>(pointers,pages,signs,bf16_fp8,codes,minimum,scales,groups);
    else
        restore<false,false><<<grid,128,0,stream>>>(pointers,pages,signs,bf16_fp8,codes,minimum,scales,groups);
    return hipGetLastError();
}
