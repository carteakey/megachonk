# Command line and server: chonk additions

## Arguments

They work with `llama-server`, `llama-cli` and `llama-completion`.

| Argument | Explanation |
| -------- | ----------- |
| `-ctkidx, --cache-type-k-idx TYPE` | data type of the QSA indexer key cache (qwen4exp only, other models follow --cache-type-k)<br/>allowed values: auto, f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1<br/>auto: q8_0 when --cache-type-k is below 8 bits per weight, else the same type as --cache-type-k<br/>(default: auto)<br/>(env: LLAMA_ARG_CACHE_TYPE_K_IDX) |
| `--moe-cache-bias F` | NON-EXACT: during generation, replace a selected expert that is not in the MoE cache by a cached one if the log-probability gap of the router is at most F, capped at 0.10. an exact check every 256 tokens turns it off for the rest of the request if the output drifts (default: 0.0, exact)<br/>(env: LLAMA_ARG_MOE_CACHE_BIAS) |
| `--moe-cache-bias-layers LIST` | layers that --moe-cache-bias applies to, e.g. 2- or 4-10,12, or all or none (default: 2-)<br/>(env: LLAMA_ARG_MOE_CACHE_BIAS_LAYERS) |

## Endpoints

### GET `/chonk_stats`: Counters of the MoE cache, the prefill and the waves

Always enabled, read-only, JSON. With `--api-key` it needs the key, like `/metrics`. In *router mode* the query param `?model={model_id}` has to be set.

The counters are read between two decodes, so a request during a long prompt is answered after the current batch. While the model is unloaded by `--sleep-idle-seconds`, the response has the last counters before that and `"sleeping": true`. The counters of the MoE cache and the prefill start again from 0 when the model is loaded again.

- `moe_cache`: size in MiB, slots, lookups, hits, misses and the MiB copied to the device
- `prefill`: single-sweep prompts and the bulk prefill of large batches
- `decode`: steps with generated tokens
- `waves`: what each step decoded: only generated tokens (`decode`), only prompts (`prefill`) or both (`mixed`), and the wave policy, see [chonk-prefill.md](../chonk-prefill.md)
- `moe_cache_stats`: the object that `LLAMA_MOE_CACHE_STATS=1` prints to stderr as `MOE_CACHE_STATS` at exit, `null` without a MoE cache. Get it before ending the server with `TerminateProcess`, which skips that output. `tokens` in it is only counted if `moe_cache_stats_tokens_counted` is true (`LLAMA_MOE_CACHE_STATS=1`).
