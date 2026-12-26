# Experimental two-bit target head

Set `CHONK_LM_HEAD_2BIT_SCREEN=1` before starting llama-server or llama-cli.
Unset means the stock graph. Use a pure greedy completion, for example
`--temp 0 --repeat-penalty 1`, with no token suppression or logit bias.
The shared server request handler must recognize the sampler as an unbiased
argmax and successfully attach its private, token-only GPU chain. A table
allocation log confirms that the CUDA hook was reached.

## Compatibility

- Only one target sampler, covering every output, with 1-4 input tokens and
  1-4 output columns. The sampler receives the winning ID. There is no
  public sparse logits API. Raw logits, all-logits requests, logprobs,
  grammar, sampling with top-k or min-p, active penalties, bias, LoRA,
  embedding graphs and the MTP draft proxy retain their usual heads.
  A filter that only precedes greedy and preserves its winner is eligible
  under the existing server argmax check.
- The final node must be a direct full-vocabulary output matrix multiply
  or the recognized Gemma 4 positive scale-tanh-scale softcap around one.
  For that softcap keep scores reaching half the smaller of the cap and
  the positive lower cutoff, falling back near zero or below. This keeps
  all possible saturated ties. Other postprocessing, explicit input or
  weight scale tensors and output biases are excluded.
- Ampere or later CUDA, contiguous immutable weights in Q6_K, Q8_0,
  Q4_K, Q5_K, F16 or BF16 and contiguous F32 hidden states. Width is a
  multiple of 32 up to 16384, subject to the source block size. Vocabulary
  is 65536-16777216. Other shapes, secondary streams and the GB10 MMVQ
  dispatch retain the regular dense path.

## Selection and costs

The first eligible eager call allocates the table and workspace together.
GGML CUDA converts up to 512 rows at a time to F32 in the workspace.
A device kernel packs four 32-bit words and two FP16 parameters per group
of 64. A partial final group is padded. Per row the cache stores two floats
for residual RMS and an upper bound on weight norm. At 262144 by 3072 the
codes take 192 MiB, metadata takes 48 MiB and row statistics take 2 MiB,
totaling 253755392 bytes. The workspace is about 6.04 MiB including the
activation quantizer, selection and packed input. Staging and the upper
endpoints share storage. Allocation leaves 192 MiB free. A failed entry
logs once and stays dense until the weight changes or the context is destroyed.

A cold capture uses the stock dense path. After eager warmup, capture and
replay reuse fixed addresses and stream-ordered initialization. Each graph
retains its table and scratch until replacement or destruction. No host
readback or stream synchronization is needed to build or run the head.

Each CTA screens 128 rows. Codes and scales are transposed within
512-row batches, so a warp reads consecutive uint4 codes and half2
metadata. Each thread loads one group of 64 weights once for all output
columns. The screen stages up to 48 groups of signed 8-bit activations
per column in shared memory, including their float scales and sums.
DP4A computes the integer part of each affine group dot. The original
activation remains unchanged for the native rescore.

For greedy selection, each CTA reduces the maximum coarse score and
maximum lower endpoint per column. Only the F32 upper endpoints go to
scratch (1 MiB per column at V=262144). A row can win only if its upper
endpoint reaches the maximum lower endpoint, assuming valid intervals.
The softcap case relaxes this cutoff as described above. A single scan
takes the union across columns and uses ballots and one reservation per
nonempty block. The former TOPK setting is ignored. Ranks below the
winner are no longer guaranteed.

The default `CHONK_LM_HEAD_2BIT_MARGIN=exact` uses Cauchy-Schwarz.
For original weights W, packed weights W2 and packed activations x8,
the decomposition is `W.x - W2.x8 = (W-W2).x + W2.(x-x8)`.
Use `sqrt(K) * RMS(error)` for the residual norm and the triangle
inequality for the W2 norm. Activation packing also measures the actual
norm of x-x8. Additional allowances for native activation conversion
and accumulation are engineering bounds that require device validation.

For an empirical comparison set `CHONK_LM_HEAD_2BIT_MARGIN=sigma`
and optionally `CHONK_LM_HEAD_2BIT_SIGMA=6.0` (default 6). This replaces
the first residual multiplier with sigma. Aligned errors can exceed this
margin and change the token. No calibration is implied. Unknown modes
and invalid or nonpositive sigma values use exact mode.

The union across columns is limited to 1024 IDs. The collector initializes
all logits to negative infinity. The device selects all rows on overflow,
empty selection, invalid norms or unsafe magnitudes. Otherwise it loads
original weights directly by candidate ID. MMVQ and MMVF use 1024 blocks
and a grid-stride loop for overflow. MMF and MMQ-few use their original
tiles with mapped input and output rows and return early on unused tiles.
Conservative intervals can make dense fallback common, especially on
uncorrelated inputs. This path can be slower than dense.

Set `CHONK_LM_HEAD_2BIT_STATS=1` before startup for a capture log and one
summary at cache teardown. The optional diagnostic kernel updates mapped
host memory. It counts executions, executions from graphs, dense fallbacks
and total rows admitted on sparse calls. Disable it for timings. A capture
log alone does not establish replay or sparse execution.

## Verification

Run `test-chonk-lmhead` on CPU. On an authorized CUDA device, enable the
screen and run `test-chonk-cuda --only lmhead2bit --bench` in separate
processes for exact and sigma margins. Keep CUDA graphs enabled.
The normal backend path alternates stock and marked MUL_MAT. A separate
explicit capture of the warmed head replays one executable per shape on
planted, random, forced nonzero overflow, zero tie and planted inputs.
The overflow input has 2048 identical winning rows. The test poisons the
destination before each replay, compares the entire output to the marked
path, checks each returned score against stock and requires matching top
IDs and zero winning error. Quantized planted cases also compare against
forced MMVQ. Stock can use a different kernel at four columns.

Wall-clock timings use synchronized averages after warmup, excluding table
construction. A separate eager 25-repeat CUDA event run reports screen
(including initialization), collect, rescore or dense fallback, and total
time. Effective GB/s divides table bytes by screen time. It is not a DRAM
counter. Report row counts and margin mode with timings. Synthetic fixtures
do not establish model-level parity or throughput.
