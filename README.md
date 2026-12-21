# megachonk

Ada Lovelace (`sm_89`) inference fork of [`V3sr/chonk.cpp`](https://github.com/V3sr/chonk.cpp) (`v1.2.2`, built on `ggml-org/llama.cpp`) tuned for **Mistral NemoChonk Nano 95B-A7B Preview (`MXFP4_MOE`)** on an RTX 4070 12 GB + 64 GB DDR5 host.

Upstream documentation is preserved in [`UPSTREAM_README.md`](UPSTREAM_README.md).

## What is on `megachonk-ada`

Layered cleanly on top of `V3sr/chonk.cpp v1.2.2`:

1. **Upstream `ggml-org/llama.cpp` CUDA & NemoChonk cherry-picks:**
   - `#35314` — `mm-small-k` GEMM kernel for thin-K projections (`+4.6%` decode, `+8.1%` `pp4096`)
   - `#34768` — few-row MMQ for MXFP4
   - `#33995` — Flash Attention MMA indexed-bias Q-head grouping
   - `#34667` — `rms_norm_f32` `__launch_bounds__`
   - `#35206` — NemoChonk recurrent-state rollback support
   - `#35356` — `mmproj` VRAM accounting in `--moe-cache-fit`
   - `#35301` — startup MoE cache warmup
2. **RAM-safe partial `CUDA_Host` MoE layer pinning & split-group in-graph cache:**
   - Env controls: `LLAMA_MOE_PIN_RESERVE_MIB` (e.g. `6144` to always leave `>= 6 GiB` host RAM free), `LLAMA_MOE_PIN_LAYERS`, `LLAMA_MOE_PIN_ORDER=front|back`.
   - Splits pinned and mmap MoE layers into separate cache groups so pinned layers keep full GPU `in_graph=1` lookup/fill while unpinned layers degrade gracefully over OS page cache (`LLAMA_MOE_CACHE_DIRECT_IO=0`), avoiding the `8 t/s` `O_DIRECT` cliff (`39–43 t/s` with `26.5 GiB` RAM free).
3. **Compute-buffer borrowing + streaming prefill on split `--cpu-moe` graphs:**
   - `LLAMA_MOE_CACHE_BORROW=1` enables compute-buffer borrowing (`+631` slots across 9 layers) alongside `LLAMA_MOE_PREFILL_STREAM=1` on single-GPU `--cpu-moe` graphs (`n_splits_pp > 1`), relying on `borrow_prepare()`'s exact `(buffer, data, buf_size)` guard instead of wiping borrowed banks on every KV-pad graph re-layout.

## Measured RTX 4070 12 GB Results (`NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE`, `q8_0` KV, `MemorySwapMax=0`)

| Metric | Live `chonk + #35314` | **MegaChonk (`megachonk-ada`)** | Delta |
|---|---:|---:|---:|
| Startup time | `39.2 s` | **`27.8 s`** | **`-29%`** |
| Short decode (`q0..q6`, `6/6` exact) | `48.9–54.0 t/s` | **`49.6–54.3 t/s`** | faster across all 7 |
| Steady decode (`4×384`) | `51.83 t/s` (peak `54.49`) | **`51.59 t/s`** (peak **`54.41`**) | parity (`2,075` slots) |
| `pp512` median | `325.0 t/s` | **`328.3 t/s`** | `+1.0%` |
| `pp2048` median | `826.1 t/s` | **`1,029.4 t/s`** (peak `1,044`) | **`+24.6%`** |
| `pp4096` median (`4,325` tok) | `918.2 t/s` | **`1,209.8 t/s`** (peak `1,210`) | **`+31.8%`** |
| Partial-pin (`16/28` pinned, `26.5 GiB` free RAM) | `8.3 t/s` (`O_DIRECT` cliff) | **`39.3–43.0 t/s`**, `827 t/s` `pp4096` | **`~4.7×` decode** |
| 4,088-pos KLD vs `llama.cpp` f16 (full & partial pin) | `0.002763`, `98.043%` top-1 | **`0.002763`, `98.043%` top-1** | identical to 6 decimals |

## Build (Ada `sm_89`)

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --target llama-server llama-perplexity -j
```
