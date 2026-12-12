# Qwen3.8 and Qwen4 recipes

Covers `qwen38` (`Qwen3.8-Flash-Next`), `qwen4_35b` (`Qwen4-35B-A3B`), and
`qwen38_dense` (`Qwen3.8-27B`). All three share `SamplingDefaults(temperature=1.0,
top_p=0.95, top_k=20, min_p=0.0)` and vision support (`--image-concurrency`
defaults to `min(4, max_concurrency)`; `--language-model-only` omits vision).

## `qwen38` (`qwen3.8-flash`) and `qwen4_35b` (`qwen4-35b-a3b`, `qwen4-35b-a3b-mxfp8`, `qwen4-35b-a3b-hybrid`)

- **Checkpoints:**
  - `qwen3.8-flash` -> `nvidia/Qwen3.8-Flash-Next-FP4-Local` (95.3 GiB stored /
    68.5 GiB device, TP1/2/4, 262,144-token context, 64-token pages).
  - `qwen4-35b-a3b` -> `local-inference-lab/Qwen4-35B-A3B-NVFP4` (42.5 GiB
    stored / 23.4 GiB device, TP1/2/4, 1,048,576-token context, 64-token pages):
    calibrated NVFP4 routed experts, MXFP8 GDN/QSA projections, calibrated FP8
    KV scales, BF16 MTP/vision/shared experts, and `FP8_E4M3_GLOBAL` PLE table
    (19.1 GiB on disk).
  - `qwen4-35b-a3b-mxfp8` -> `eidonix/Qwen4-35B-A3B-MXFP8` (56.6 GiB stored /
    37.5 GiB device, SM120/SM121 only): all 40 routed MoE layers and layers 4–39
    dense projections in MXFP8, BF16 layers 0–3 dense projections and QSA
    indexers, calibrated FP8 KV scales, and `FP8_E4M3_GLOBAL` PLE table.
  - `qwen4-35b-a3b-hybrid` -> `eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid`
    (38.4 GiB stored / 27.7 GiB device, SM120/SM121 only): 12 routed MoE layers
    (`1,4,5,6,8,10–16`) in MXFP8, 28 routed MoE layers in calibrated NVFP4,
    layers 4–39 dense projections in MXFP8, BF16 layers 0–3 dense projections
    and QSA indexers, calibrated FP8 KV scales, and `NVFP4_E4M3_GLOBAL` PLE
    table.
  - Single-GPU DGX Spark (SM121) export examples (re-verification against
    current main dependencies is pending; TP2/TP4, SM120, and SM103 are not yet
    hardware-validated):
    `ignition export qwen4-35b-a3b-mxfp8 --gpus 0 --max-concurrency 4 --prefill-chunk-size 2048 --mtp-expert-quantization nvfp4`
    and
    `ignition export qwen4-35b-a3b-hybrid --gpus 0 --max-concurrency 4 --prefill-chunk-size 2048 --force-moe-decode-a16 --mtp-expert-quantization nvfp4`.
- **Precision and PLE tables:** FP8 E4M3 KV pages with BF16 QSA selector keys.
  Checkpoints may store `lm_head` in BF16 or checkpoint-native MXFP8
  (`quant_algo: "MXFP8"` with `group_size: 32` or `weight_block_size: [1, 32]`);
  native MXFP8 vocabulary heads are
  loaded directly and shared across target decoding, prompt logprobs, prefix
  resume, MTP (without synthesizing an NVFP4 draft head), and DFlash2
  (`--draft-head-quantization` requires BF16 checkpoint `lm_head`).
  Qwen PLE n-gram tables (26.8 GiB for Flash Next) store once in the core and
  deliver indirectly into GPU row buffers before layer 1; Helios reads from disk
  by default (sharing reader and row cache across local GPUs) or from host RAM
  with `flare run --embedding-table-storage ram`. Each vision feature slot holds
  16,384 BF16 vectors of width 2,560 (`80 MiB` per rank; `320 MiB` for 4 slots).
- **Speculation:** Default MTP uses 5 drafts, a 128-token target capacity and a
  budget of 64 packed graphs excluding width-one graphs. Offload-only export
  defaults to 4 requests and 8 target tokens. Without an explicit graph budget,
  offload uses rectangular verification at concurrency 4 or below and the
  canonical packed catalog above 4. `--speculative-method dflash2` selects
  `incoai/Qwen3.8-Flash-Next-DFlash2@a22a1744` (8-token block, up to 7 drafts,
  taps averaged hyperconnection layers 5/15/25/35/45, five 2,048-token draft
  rings); rejects `--mixed-prefill` and YaRN contexts `> 262,144`.
  `--online-mxfp8` and `--draft-head-quantization nvfp4|mxfp8` require
  `--speculative-method dflash2`; `--mtp-expert-quantization nvfp4` requires
  `--speculative-method mtp`. `--online-mxfp8` defaults to
  `--online-mxfp8-scope draft` (converting eligible BF16 DFlash2 draft
  projections while leaving target and `lm_head` weights at checkpoint
  precision); pass `--online-mxfp8-scope all` to also convert eligible BF16
  target projections (`in_proj_b`/`in_proj_a` packed into `in_proj_qkvzba` with
  32-row alignment padding, `indexer.index_qk_proj`, `shared_expert`
  `gate_up`/`down_proj`, and `lm_head`; `lm_head` uses `activation_mode="auto"`
  so b12x may select A16 or quantized activations automatically unless
  `--native-dense-activations` forces quantized W8A8, and `shared_expert`
  `down_proj` can also use fused MXFP8 activation quantization from 29 rows on
  eligible shapes; replicated row-shard copies for `shared_expert` and
  `in_proj_ba` remain SM120-only). Independently of
  `--online-mxfp8`, BF16 MoE `gate.weight` and `shared_expert_gate.weight` pack
  with 15 zero pad rows into one `[E + 16, H]` `router_and_gate` projection per
  layer.
- **Recipe-specific options (`Qwen38Parameters`):**
  - `--mixed-prefill`: captures mixed prompt/decode graphs (disabled by default;
    incompatible with `--force-moe-decode-a16`, `--enable-offload`, and
    `dflash2`).
  - `--force-moe-decode-a16`: packs NVFP4 target routed experts as W4A16 for
    decode/verification while keeping calibrated A4 prefill; requires SM120/SM121,
    rank-local intermediate width divisible by 64 (TP1/2), and at least one
    NVFP4 routed-expert layer (all-MXFP8 checkpoints fail closed; hybrid
    checkpoints keep MXFP8 routed layers on A8).
  - `--expert-scale-compression csf`: losslessly compresses NVFP4 routed-expert
    scales on SM120/SM121 with shared per-rank scratch. Works alongside
    `--enable-offload` on W4A4 NVFP4 paths by keeping compressed CSF scales
    resident in VRAM and offloading 2-tensor FP4 expert slabs (using zero-copy
    direct-pool kernels when rank-local intermediate width is divisible by 128
    and staged per-layer CSF scale expansion otherwise); incompatible with
    `--force-moe-decode-a16` when offload is active.
  - `--enable-offload` (`--offload-only`, `--offload-predictor`): exports a
    unified fixed-residency + 3-tier MoE offload core on SM120/SM121; requires
    uniform routed-expert quantization across decoder layers (hybrid
    NVFP4/MXFP8 checkpoints fail closed before loading).
  - `--shard-hyperconnections`: partitions the 320-wide hyperconnection
    bottleneck across TP2/TP4 (rounds partial gate logits to BF16 before
    reduction, changing rounding vs replicated default; incompatible with
    `--steering-sidecar`).
  - `--steering-sidecar PATH`: removes up to two orthonormal directions from
    attention outputs scaled per request by `core_parameters.steering_scale` in
    `[0, 1]`.
- **YaRN context scaling (`qwen3.8-flash`):** Copy or link the snapshot into a
  local directory and add `"rope_type": "yarn"`, `"factor"` (up to `4.0` for
  `1,048,576` tokens, 64-aligned), and `"original_max_position_embeddings":
  262144` under `text_config.rope_parameters` (`mrope_interleaved: true`,
  `mrope_section: [11, 11, 10]`, `rope_theta: 10000000`,
  `partial_rotary_factor: 0.25`). YaRN frequencies are static across all prompt
  lengths; planning rejects YaRN on SM103 and rejects DFlash2 above 262,144
  tokens.
- **RoCE overlap note:** Single-host PCIe paths overlap QSA index
  projection/selection with QKV/norm/RoPE/KV-write; multi-host RoCE TP2 and TP4
  run group-split sharded QSA serially on the single captured stream.
- **Opt-in target vocabulary head quantization:** `--target-head-quantization mxfp8`
  converts a BF16 `lm_head` to block-scaled MXFP8 while loading without enabling
  full `--online-mxfp8 --online-mxfp8-scope all`, saving 595,968,000 bytes
  divided by `world_size` on `qwen3.8-flash` and 476,774,400 bytes divided by
  `world_size` on `qwen4-35b-a3b` (E4M3 values plus row-major and MMA-swizzled
  UE8M0 scales). Checkpoints whose `lm_head` is already checkpoint-native MXFP8
  reject `--target-head-quantization`. Target projections and shared DFlash2
  heads without `--draft-head-quantization` use `activation_mode="auto"`, while
  classic MTP continues drafting through its NVFP4 proposal head at `"a16"` and
  uses the MXFP8 target head for verification; a separate
  `--draft-head-quantization` head retains A16 execution and is reused when both
  flags select `mxfp8`. Pre-`#211` end-to-end GPU qualification covered
  `qwen3.8-flash` with DFlash2 on SM121; post-`#211` SM121 end-to-end
  export/serving re-verification and remaining targets (`qwen4-35b-a3b`, classic
  MTP, `--prompt-logprobs`, SM120/SM103) are tracked in
  [docs/TODO.txt](../TODO.txt).
- **Qualification:** `qwen3.8-flash` is qualified end to end at TP1 and TP2;
  `qwen4-35b-a3b` SM121 TP1 default-on fused PLE + packed `router_and_gate` and
  opt-in `--speculative-method dflash2 --online-mxfp8 --online-mxfp8-scope all`
  exported-core serving + `--reuse-weights` reload are verified on GB10; TP4,
  `qwen4-35b-a3b` RoCE sharded QSA, SM120 TP2 A4 prefill, and checkpoint-native
  MXFP8 `lm_head` GPU export and serving remain open in
  [docs/TODO.txt](../TODO.txt).

## `qwen38_dense` (`qwen3.8-27b`, `qwen3.8-27b-qad`)

- **Checkpoints (TP1, 262,144-token context, 128-token pages):**
  - `qwen3.8-27b`: `nvidia/Qwen3.8-27B-NVFP4` (20.4 GiB stored / 22.4 GiB
    device) — tensor-scaled FP8 attention, NVFP4 MLP and vocabulary head.
  - `qwen3.8-27b-qad`: `local-inference-lab/Qwen3.8-27B-NVFP4-QAD` (23.8 GiB
    stored / 25.9 GiB device) — NVFP4 MLPs, MXFP8 GDN projections, BF16
    attention/vocabulary head, FP32 norms. `--online-mxfp8` converts eligible
    BF16 target/DFlash2 projections; `--draft-head-quantization nvfp4|mxfp8`
    builds a separate proposal head while retaining the BF16 target head.
- **Speculation (`incoai/Qwen3.8-27B-DFlash2`):** BF16 draft tapping target
  layers 5/19/33/47/61 before final norm, sharing target embedding/head;
  defaults to 7 drafts (max 15 via `--mtp-draft-tokens`), 128 physical target
  rows, 64-graph budget, and five 2,048-token FP8 draft KV rings per
  continuation. Supports `ignition bench qwen3.8-27b` (and `--prefill`),
  opt-in `--packed-prefill` (with or without DFlash2), and opt-in width-1
  `--mixed-prefill` (text or vision; requires `--no-mtp` because DFlash2 needs
  separate prefill and verification graphs).
- **Vision & 32 GiB GPU budgeting:** Captures 256/1,024/4,096/16,384-patch
  graphs into `160 MiB`/slot BF16 feature buffers (image token `248056`;
  3-axis `[11, 11, 10]` interleaved mRoPE offsets stored in continuation rows).
  The default 4-slot DFlash2 image plan exceeds 31 GiB free on a 32 GiB RTX 5090;
  use `--image-concurrency 1 --max-concurrency 4 --prefill-chunk-size 2048` on
  32 GiB GPUs, or `--language-model-only` for text-only cores (no image
  frontend or 3-axis positions; rejected with `--image-concurrency` or on
  `ignition bench`).
- **Qualification:** `qwen3.8-27b` image + DFlash2 export and serving are
  qualified on GB10 (SM121) and RTX 5090 (SM120, 1 image slot / concurrency 4 /
  chunk 2048). `qwen3.8-27b-qad` image qualification and biased BF16 vision
  projections on SM103 are tracked in [docs/TODO.txt](../TODO.txt).
