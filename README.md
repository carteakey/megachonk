# megachonk

Ada Lovelace (`sm_89`) inference fork of [`V3sr/chonk.cpp`](https://github.com/V3sr/chonk.cpp) (`v2.0.0`, built on `ggml-org/llama.cpp` `80ca635e`) tuned for **Mistral NemoChonk Nano 95B-A7B Preview (`MXFP4_MOE`)** on an RTX 4070 12 GB + 64 GB DDR5 host.

Upstream documentation is preserved in [`UPSTREAM_README.md`](UPSTREAM_README.md). The previous `v1.2.2`-based branch is preserved at tag [`v1.2.2-ada`](https://github.com/carteakey/megachonk/tree/v1.2.2-ada).

## What is on `megachonk-v20-ada`

Layered cleanly on top of `V3sr/chonk.cpp v2.0.0` (`2f2ac13` on `llama.cpp 80ca635e`):

1. **NemoChonk sparse-attention `n_kv_max` cap (`ggml-org/llama.cpp#35176` / [`V3sr/chonk.cpp#14`](https://github.com/V3sr/chonk.cpp/pull/14)):**
   - Passes `indexer_top_k` as `n_kv_max` so 128K context stays bounded in Flash Attention compute and VRAM.
2. **RAM-safe partial `CUDA_Host` MoE pinning with unified budget ([`V3sr/chonk.cpp#15`](https://github.com/V3sr/chonk.cpp/pull/15)):**
   - Env controls: `LLAMA_MOE_PIN_RESERVE_MIB` (e.g. `6144` to always keep `>= 6 GiB` host RAM free), `LLAMA_MOE_PIN_LAYERS`, `LLAMA_MOE_PIN_ORDER=front|back`.
   - Unified atomic byte budget across both model loader and MoE cache pinning so 64 GB hosts never double-budget or fall off the `8 t/s` `O_DIRECT` cliff.
   - Splits pinned (`in_graph=1`) and mmap (`in_graph=0`) layers into separate cache groups and enables `LLAMA_MOE_PREFILL_STREAM=1` across mixed partial-pin groups.
3. **On-demand GPU vision (`V3sr/chonk.cpp#13` + `#35356` fit fix):**
   - `--mmproj-on-demand` streams the 3.14 GiB BF16 vision encoder from host RAM to GPU only during image encoding (~2 s per 512x512 image vs ~50 s on CPU) and releases VRAM immediately after.
   - Fixes `--moe-cache-fit` to skip reserving resident `mmproj` VRAM (`3,219 MiB`) when `--mmproj-on-demand` is active, recovering `~930` MoE cache slots (`171 -> 1,101` slots on 12 GB).
4. **Upstream `ggml-org/llama.cpp` CUDA & MoE cherry-picks:**
   - `#35314` — `mm-small-k` GEMM kernel for thin-K projections (`+4.6%` decode, `+8.1%` `pp4096`, improved KLD)
   - `#33995` — Flash Attention MMA indexed-bias Q-head grouping
   - `#34667` — `rms_norm_f32` `__launch_bounds__`
   - `#35356` — `mmproj` VRAM accounting in `--moe-cache-fit`
   - `#35301` — startup MoE cache warmup with SLRU/S3-FIFO accounting

## Measured RTX 4070 12 GB Results (`NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE`, `q8_0` KV, `MemorySwapMax=0`)

### 128K Long-Context Production Stack (`-c 131072 -b 4096 -ub 2048 --moe-cache-fit`, `BORROW=0`)

| Profile | Startup | `pp4096` | `pp16k` | Steady decode | Peak VRAM | Min free RAM | Quality (4,088-pos KLD vs f16) |
|---|---:|---:|---:|---:|---:|---:|---|
| Former 128K (`v1.2.2`, `-ub 512`, `24/28` pin) | `25.1 s` | `324 t/s` | `333 t/s` | `41.8 t/s` | `11,377 MiB` | `10,266 MiB` | `0.002889` / `98.29%` |
| **MegaChonk v2.0 128K (`-ub 2048`, `-fitt 512`)** | **`29.5 s`** | **`671.8 t/s`** | **`791.5 t/s`** | **`42.33 t/s`** (peak `44.25`) | `11,605 MiB` | `5,534–9,000+ MiB` | **`0.002763` / `98.043%`** |
| **MegaChonk v2.0 128K Vision (`--mmproj-on-demand`, `-fitt 768`)** | **`36.7 s`** | **`2.18 s` / 512px PNG** | — | **`39.55 t/s`** | `11,383 MiB` | `7,522 MiB` | shared text path (`0.002763`) |

> KLD is identical to 6 decimal places across full-pin (`--load-mode none`) and B1-fixed partial-pin (`--load-mode auto`, `24/28`): `0.002763 ± 0.000109` / `98.043 ± 0.217%` top-1 (beating stock `v2.0.0`'s `0.002872` / `97.896%`).

### 6K Burst Ceiling (`-c 6144`, `v1.2.2-ada` + `BORROW=1`, `2,075` MoE slots)

- `27.8 s` startup, **`51.59 t/s`** steady decode (`54.41 t/s` peak), **`1,029.4 t/s`** `pp2048`, **`1,209.8 t/s`** `pp4096`.
- Note on 12 GB RTX 4070: `CHONK_TURBO=1` and the `1.80 GiB` MTP draft model both regressed decode on 12 GB by starving the MoE VRAM cache (`-15%` to `-44%`).

## Build (Ada `sm_89`)

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --target llama-server llama-perplexity -j
```
