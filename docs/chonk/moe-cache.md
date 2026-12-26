# MoE cache: chonk additions

See [moe-cache.md](../moe-cache.md) for the cache itself.

## Substituting cached experts (NON-EXACT)

`--moe-cache-bias F` changes the output of the model. It is off by default (0), and then the graph has no extra node. With `F > 0`, after the exact top-k of a decode call, a picked expert that is not in the cache can be replaced by a cached one if the log-probability gap of the router is at most `F`, never more than 0.10. The mixture weights are the unmodified router probabilities. The prompt, layers 0 and 1 (`--moe-cache-bias-layers`) and the first pick of each token (the first two with 256 experts or more) stay exact, and a token replaces at most one expert per layer. The residency is read once per graph, before its first lookup, so it does not depend on when a copy ends.

Two guards limit the drift. In each layer, a moving average of the router mass lost lowers the gap allowed, to 0 at 1%. And every 256 generated tokens the call runs a second time without substitution. The exact result is kept, and the request stays exact from there if the KL divergence of the check is above 0.10 or the mean of the last 8 checks is above 0.005. A request that ends before 256 generated tokens is not checked. The server logs `NON-EXACT ROUTING` with the swaps, the divergence and the latch for each request.

The guards can be changed with the environment variables `LLAMA_MOE_CACHE_BIAS_PROTECT_TOP`, `_MAX_SWAPS`, `_EWMA_BUDGET`, `_EWMA_ALPHA`, `_ENTROPY_MIN` and `_SHADOW_EVERY` (1 to 256, 1 checks every token). `LLAMA_CHONK_ROUTE_BIAS` is used if `--moe-cache-bias` is not given.
