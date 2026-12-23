# MegaChonk

Runs **Mistral NemoChonk Nano 95B-A7B Preview** on a 12 GB graphics card with 64 GB of RAM, in the 4-bit MXFP4 format, at 128K context.

This is a fork of [V3sr/chonk.cpp](https://github.com/V3sr/chonk.cpp) v2.1.0, which is itself built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (`80ca635e`). Most of the hard work is theirs. What's added here makes the model fit and behave on a PC with 64 GB of RAM. llama.cpp's own readme is in [`UPSTREAM_README.md`](UPSTREAM_README.md).

Background: [Running NemoChonk 95B on a 12 GB GPU](https://carteakey.dev/blog/local-inference/nemochonk-95b-on-an-rtx-4070/).

## Results

RTX 4070 12 GB, i5-12600K, 64 GB DDR5-5200, `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE` (49.7 GiB), 128K context, `q8_0` KV.

| | |
|---|---:|
| Writing, short prompts | 49 to 52 t/s |
| Writing with a 122K prompt loaded | 43 t/s |
| Reading a 14K prompt | 1,125 to 1,174 t/s |
| Reading a 122K prompt | 701 t/s |
| New question after the same long system prompt | starts in about 0.23 s |
| Hidden codes found in a 122K prompt | 8 of 8 |
| Same next word as plain llama.cpp (f16 KV) | 98.1% to 98.2% |
| Mean KLD against plain llama.cpp | 0.0029 to 0.0033 |
| Peak GPU memory | 11.6 GB |

One PC, short runs. Speed, quality and recall were measured one commit before the current head (`faf0e49`); the last commit only changes how the server splits prompts. Raw logs: [l3ms, 2026-12-23](https://github.com/carteakey/l3ms/tree/main/logs/results/megachonk-v2.1.0-20261223).

**Free RAM decides the speed.** Have about 49 GB available before you start. With less, part of the model is read from disk again and again. In one test, re-reading a 40K chat took 199 s when RAM was short and 43 s when it wasn't.

## What this fork adds

- **Partial pinning.** chonk.cpp is fastest with every expert locked in RAM, which leaves a 64 GB PC with almost nothing. This pins as many layers as fit and keeps a reserve free ([chonk.cpp #15](https://github.com/V3sr/chonk.cpp/pull/15), in review).
- **Streaming prefill with partial pinning.** Long prompts still go through the GPU in bulk when only some layers are pinned.
- **Images without the permanent GPU cost.** The slot count no longer reserves room for an image encoder that is loaded on demand.
- **CPU/PCIe split settings** for experts that aren't on the GPU, with worker threads that sleep when idle. 39.2 to 46.2 t/s in a paired test. It uses approximate CPU math, which is included in the KLD above. Not tested with images.
- **A NemoChonk chat parser** (`LLAMA_NEMOCHONK_PARSER=1`) that fixes `tool_choice=none` and tools combined with a JSON schema.
- **A checkpoint before the last user message,** so a long system prompt isn't read again for every new question.
- **llama.cpp patches by their own authors,** picked early: [#35314](https://github.com/ggml-org/llama.cpp/pull/35314), [#33995](https://github.com/ggml-org/llama.cpp/pull/33995), [#34667](https://github.com/ggml-org/llama.cpp/pull/34667), [#35356](https://github.com/ggml-org/llama.cpp/pull/35356), [#35301](https://github.com/ggml-org/llama.cpp/pull/35301).

DFlash 2 drafting is ported too, but it gave no gain on 12 GB: the drafter takes GPU memory the experts need more.

## Build

For RTX 40-series cards (`sm_89`). For another generation, change `CMAKE_CUDA_ARCHITECTURES`.

```bash
git clone https://github.com/carteakey/megachonk && cd megachonk
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --target llama-server -j
```

## Run

Get the `MXFP4_MOE` files from [AtomicChat/NemoChonk-Nano-95B-A7B-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF).

These are the text settings behind the numbers above, for 12 GB of GPU memory and 64 GB of RAM:

```bash
export LLAMA_NEMOCHONK_GDP3=compact LLAMA_NEMOCHONK_MOE_PREFETCH=1 LLAMA_NEMOCHONK_PARSER=1
export LLAMA_CHONK_MOE_PREFETCH=1 LLAMA_CHONK_GRAPH_CACHE=1
export LLAMA_MOE_CACHE_FILL_CTAS=4 LLAMA_MOE_CACHE_MAX_IN_GRAPH=8 LLAMA_MOE_CACHE_WARMUP=1
export LLAMA_MOE_CACHE_BORROW=0 LLAMA_MOE_CACHE_DIRECT_IO=0
export LLAMA_MOE_PREFILL_STREAM=1 LLAMA_MOE_PREFILL_STREAM_SELECTIVE=1
export LLAMA_MOE_PREFILL_STREAM_LOOKAHEAD=1 LLAMA_MOE_PREFILL_STAGE_OVERLAP=1
export LLAMA_MOE_PIN_RESERVE_MIB=6144   # RAM to keep free
# CPU/PCIe split, text only
export LLAMA_CHONK_CPU_COLD_MISS=1 LLAMA_CHONK_CPU_COLD_THREADS=4 LLAMA_CHONK_CPU_COLD_PIN=0
export LLAMA_CHONK_CPU_COLD_ALLOW_APPROX=1 LLAMA_CHONK_CPU_COLD_MAX_PER_LAYER=10
export LLAMA_CHONK_CPU_COLD_MAX_ROWS=1 LLAMA_CHONK_CPU_COLD_MAX_CRF=1000
export CHONK_DUAL_PIPE_CPU_FRAC=0.5

build/bin/llama-server \
  -m NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf \
  --load-mode auto -ngl 99 --fit off -fa on -ctk q8_0 -ctv q8_0 \
  -c 131072 -np 1 -b 4096 -ub 2048 --cache-ram 0 \
  --cpu-moe -ot 'token_embd\.weight=CPU' \
  --moe-cache-fit -fitt 512 --moe-cache-cpu-share 0.00 \
  -t 10 -tb 16 --no-warmup --reasoning-effort low \
  --jinja --chat-template-file models/templates/mistralai-NemoChonk.jinja --no-chat-input-special
```

For images, add `--mmproj MMPROJ_FILE.gguf --mmproj-on-demand`, use `-fitt 768` and `LLAMA_MOE_PIN_RESERVE_MIB=9444`, and leave out the CPU/PCIe split lines.

The launcher I use every day is [`nemochonk-chonk-serve.sh`](https://github.com/carteakey/l3ms/blob/main/maintenance/nemochonk-chonk-serve.sh).

## Branches

| Branch | What it is |
|---|---|
| `megachonk-v2.1.0-ada` | Current, on chonk.cpp v2.1.0 |
| `megachonk-v21-p0` | Previous build, on chonk.cpp v2.0.0 |
| `megachonk-v20-ada` | v2.0.0, first 128K release |
| `megachonk-ada` | v1.2.2 |

## License

MIT, same as llama.cpp and chonk.cpp.
