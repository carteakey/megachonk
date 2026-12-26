# Prefill and wave options

All of these are environment variables, off by default, and only on with the value `1`. The first four need `CHONK_PP_SINGLE_SWEEP=1` and only change prompts that the single sweep accepts. The line `single_sweep rows=...` in the log shows what was used.

## CHONK_SWEEP_SHARED_OVERLAP

Runs the shared expert of each routed layer on a second CUDA stream while the main stream runs the routed experts of the whole window. The side stream has its own output buffer (one row of the hidden size per token), scratch arena, cuBLAS and cuBLASLt handles. CUDA events order it after the mixer and before the results are added to the residual streams.

It needs the grouped sweep and quantized shared expert weights. The memory is only taken from what the planned window leaves free; if it does not fit, the log says so and the sweep runs as without the option. In the log, `shared_overlap=1` means that it was used, `shared_side_ms` is the time on the side stream, and `moe_window_ms` is the wall time of the routed and shared experts together, to compare with and without the option.

## CHONK_SWEEP_FULL_TAIL

Without it, the last 4 tokens of a prompt are never part of the sweep: the server ends the batch there to save a context checkpoint, and the sweep keeps 4 rows for the decode that computes the output. After a sweep the expert cache is empty, so these 4 tokens cost as much as many normal steps.

With it, the sweep takes all tokens, and the output is computed from the last row. The server does not save the checkpoint 4 tokens before the end of a swept prompt, so regenerating the same prompt has to start from an earlier checkpoint. Contexts that return embeddings keep the 4 rows.

The last tokens are computed in a batch of a different size than before, so the logits can differ by rounding.

## CHONK_MULTI_SLOT_SWEEP

Without it, only a context with one sequence can use the sweep. With it, a batch that is one whole prompt of one sequence can use it in a context with several, if that sequence has no state yet and its cells are contiguous. Batches with rows of several sequences, or that continue a prompt, use the normal decode. Use it with `CHONK_PHASE_PURE_WAVES=1`, otherwise the server mixes the prompt with the tokens of the other slots.

## CHONK_SWEEP_UNIFIED

Without it, a context with more than 3 rollback snapshots (speculative decoding with long drafts) or with `-ub` above 2048 cannot use the sweep. With it, both can:

- the tiles have at most 2048 rows, also with `-ub 4096`. Ordinary decodes keep the `-ub` of the context.
- the tiles write only the live recurrent state, not the snapshots. No tile leaves a rollback, as with any ubatch longer than the snapshots reach. The tokens behind the sweep write their snapshots as usual. It works with up to 126 snapshots.

The other limits of the sweep stay. The prompt has to arrive in one batch, so `-b` has to be at least the prompt length. The window also needs free VRAM: a server that fills it with cached experts (`-fitt`) has to leave enough, otherwise the log says `single_sweep declined` or the sweep takes a smaller window.

## CHONK_PHASE_PURE_WAVES

Each step of the server decodes either generated tokens or prompts:

- a decode wave has at most 64 rows. If there are more slots, none waits for more than 2 decode waves in a row.
- a prefill wave has only prompt rows, and no ubatch of 65 to 127 rows. The prompt with the fewest tokens left goes first, each second of waiting counts as 4096 tokens less. Other prompts join only with the same number of rows.
- while slots generate, prefill waves take at most 35% of the recent wall time and never follow each other directly. A prompt that waited for more than 2 seconds can exceed the 35%.
- while prompts with at most 512 tokens left wait, 8 of the 64 rows are kept for them. Each adds one row to a decode wave without drafts. These are the only prompt rows in a decode wave.

It applies when all active requests are plain completions. With multimodal models, LoRA adapters, embeddings, `n > 1` and similar requests, the default scheduler is used. `GET /chonk_stats` has the counters.
