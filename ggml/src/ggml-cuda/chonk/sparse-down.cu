#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "sparse-down.cuh"
#include <cuda_bf16.h>

// One warp reads 32 consecutive 17-byte blocks. Shared memory exchanges
// the row and group axes before writing consecutive output channels.
template<bool reverse>
static __global__ void cache_fill_mxfp4_neuron_major(const unsigned char * src, unsigned char * dst,
        int groups, int f, int n, const int * fills) {
    const int i = blockIdx.z;
    const int from = fills ? fills[n+i] : i;
    if (from < 0) return;
    const int to = fills ? fills[i] : i;
    const size_t bytes = size_t(groups)*f*17;
    src += bytes*from;
    dst += bytes*to;
    __shared__ unsigned char tile[32][32*17+1];
    const int x = threadIdx.x;
    const int g0 = blockIdx.x*32, f0 = blockIdx.y*32;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        if (bool(pass) == reverse) {
            for (int r = threadIdx.y; r < 32 && r+f0 < f; r += 8) {
                const int offset = ((r+f0)*groups+g0)*17;
                for (int j = x; j < 544 && g0*17+j < groups*17; j += 32) {
                    if (reverse) dst[offset+j] = tile[r][j];
                    else tile[r][j] = src[offset+j];
                }
            }
        } else if (f0+x < f) {
            for (int j = threadIdx.y; j < 544 && g0*17+j < groups*17; j += 8) {
                const int g = g0+j/17, p = j%17;
                const int offset = (p ? groups+16*g+p-1 : g)*f+f0+x;
                if (reverse) tile[x][j] = src[offset];
                else dst[offset] = tile[x][j];
            }
        }
        __syncthreads();
    }
}

void sparse_down_pack(const void * src, void * dst, int h, int f, int n,
                      const int * fills, bool reverse, cudaStream_t stream) {
    const dim3 grid((h+1023)/1024, (f+31)/32, n);
    const dim3 block(32, 8);
    auto s = static_cast<const unsigned char *>(src);
    auto d = static_cast<unsigned char *>(dst);
    if (reverse) cache_fill_mxfp4_neuron_major<true><<<grid,block,0,stream>>>(s,d,h/32,f,n,fills);
    else cache_fill_mxfp4_neuron_major<false><<<grid,block,0,stream>>>(s,d,h/32,f,n,fills);
}

static __device__ float read_x(sparse_down_args a, int i) {
    return a.bx ? __bfloat162float(static_cast<const __nv_bfloat16 *>(a.x)[i]) : static_cast<const float *>(a.x)[i];
}

// Use IEEE FMAs throughout to preserve subnormals under -use_fast_math.
// For magnitudes 2..7 each increment advances half a binary exponent.
static __device__ __forceinline__ float decode_e2m1(unsigned c) {
    const unsigned mag = c & 7u;
    const unsigned bits = mag < 2 ? mag * 0x3f000000u : 0x3f000000u + (mag << 22);
    return __uint_as_float(bits | ((c & 8u) << 28));
}

static __device__ unsigned load_pair(const unsigned char * plane, int f, int width) {
    if (!(width & 1)) return f < width ? __ldg(reinterpret_cast<const unsigned short *>(plane+f)) : 0;
    // Odd plane strides alternate alignment. Tail lanes must still take part in shuffles.
    return (f < width ? __ldg(plane+f) : 0) | (f+1 < width ? unsigned(__ldg(plane+f+1)) << 8 : 0);
}

template<int M>
static __global__ void mmvq_mxfp4_sparse_down(sparse_down_args a) {
    const int lane = threadIdx.x, warp = threadIdx.y, f = blockIdx.x*64+lane*2;
    const int r = blockIdx.y/a.k, k = blockIdx.y%a.k;
    const int slot = a.ids[r*a.id_stride+k];
    const bool valid = unsigned(slot) < unsigned(a.slots);
    // Rank repeated IDs within each token so even duplicate routes are written once.
    int rank = 0;
    for (int j = 0; j < k; ++j) rank += a.ids[r*a.id_stride+j] == slot;
    int rows[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        int row = -1, left = rank;
        if (m == r) row = k;
        else if (valid) {
            for (int j = 0; j < a.k; ++j) {
                if (a.ids[m*a.id_stride+j] == slot && left-- == 0) { row = j; break; }
            }
            if (m < r && row >= 0) return;
        }
        rows[m] = row;
    }
    constexpr unsigned full = 0xffffffffu;
    float acc[M][2] = {};
    const int groups = a.h/32;
    if (valid) {
        const auto bank = a.bank + size_t(slot)*groups*a.f*17;
        for (int g = warp; g < groups; g += 8) {
            float x[M] = {};
            unsigned active = 0;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (rows[m] >= 0) {
                    x[m] = read_x(a,m*a.x2+rows[m]*a.x1+g*32+lane);
                    active |= __float_as_uint(x[m]);
                }
            }
            const unsigned bits = __ballot_sync(full, active << 1);
            unsigned mask = (bits | (bits >> 16)) & 0xffffu;
            if (!mask) continue;

            const unsigned scales = load_pair(bank+g*a.f,f,a.f);
            float sum[M][2] = {};
            while (mask) {
                // Issue both reads before decoding. Keep the original low/high
                // accumulation order and never fetch an inactive tail plane.
                const int p0 = __ffs(mask)-1;
                mask &= mask-1;
                const bool paired = mask != 0;
                const int p1 = __ffs(mask)-1;
                mask &= mask-1;
                const auto planes = bank+(groups+16*g)*a.f;
                const unsigned q0 = load_pair(planes+p0*a.f,f,a.f);
                const unsigned q1 = paired ? load_pair(planes+p1*a.f,f,a.f) : 0;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (i && !paired) break;
                    const int p = i ? p1 : p0;
                    const unsigned q = i ? q1 : q0;
                    float lo[2], hi[2];
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        lo[j] = decode_e2m1(q >> (8*j));
                        hi[j] = decode_e2m1(q >> (8*j+4));
                    }
                    #pragma unroll
                    for (int m = 0; m < M; ++m) if (rows[m] >= 0) {
                        const float xl = __shfl_sync(full,x[m],p);
                        const float xh = __shfl_sync(full,x[m],p+16);
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            sum[m][j] = __fmaf_ieee_rn(lo[j],xl,sum[m][j]);
                            sum[m][j] = __fmaf_ieee_rn(hi[j],xh,sum[m][j]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned e = (scales >> (8*j)) & 255;
                // Full E8M0 scale, including 2^-127 and the 2^128 factor
                // represented as two factors for e=255.
                const float scale = __uint_as_float(e == 0 ? 0x400000u : min(e,254u) << 23);
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float v = e == 255 ? __fmaf_ieee_rn(2.f,sum[m][j],0.f) : sum[m][j];
                    acc[m][j] = __fmaf_ieee_rn(scale,v,acc[m][j]);
                }
            }
        }
    }
    __shared__ float partial[M][2][8][32];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) partial[m][j][warp][lane] = acc[m][j];
    }
    __syncthreads();
    if (warp != 0 || f >= a.f) return;
    #pragma unroll
    for (int m = 0; m < M; ++m) if (rows[m] >= 0) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) if (f+j < a.f) {
            float total = partial[m][j][0][lane];
            #pragma unroll
            for (int w = 1; w < 8; ++w) total = __fmaf_ieee_rn(1.f,partial[m][j][w][lane],total);
            const int i = m*a.y2+rows[m]*a.y1+f+j;
            if (a.by) static_cast<__nv_bfloat16 *>(a.y)[i] = __float2bfloat16(total);
            else static_cast<float *>(a.y)[i] = total;
        }
    }
}

void sparse_down_launch(sparse_down_args a, cudaStream_t stream) {
    const dim3 grid((a.f+63)/64,a.k*a.m), block(32,8);
    switch (a.m) {
        case 1: mmvq_mxfp4_sparse_down<1><<<grid,block,0,stream>>>(a); break;
        case 2: mmvq_mxfp4_sparse_down<2><<<grid,block,0,stream>>>(a); break;
        case 3: mmvq_mxfp4_sparse_down<3><<<grid,block,0,stream>>>(a); break;
        case 4: mmvq_mxfp4_sparse_down<4><<<grid,block,0,stream>>>(a); break;
    }
}
#endif
