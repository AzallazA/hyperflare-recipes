# Nemotron 3.5 recipes (`nemotron_h`)

Both checkpoints share `NemotronH_Omni_Reasoning_V3`, 262,144-token context,
128-token pages, C-RADIO still-image vision (video is not prepared),
`SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1, min_p=0.0)`,
default concurrency 32 (max 64), 4,096-token prefill chunks, `--prompt-logprobs`,
and LiLiCorr speculation (7 drafts default, packed 128-row target cap, 64-graph
budget). Supports `ignition bench nemotron-bolt-24gb` at TP1.

- **Checkpoints:**
  - `nemotron-bolt-24gb`: `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`
    (22.4 GiB stored / 23.3 GiB device, TP1 SM120/SM121; pairs with
    `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr`).
  - `nemotron-3.5-super-vl-nvfp4`:
    `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (69.8 GiB stored /
    69.4 GiB device, TP1 or TP2; skips the 1.65 GiB MTP tensors and video
    embedder, loading backbone, C-RADIO with `vision_final_layernorm`, and
    LiLiCorr draft).
- **Checkpoint weight formats:** Supports BF16, `IQ2_XXS`, `Q8_0`, `NVFP4`,
  `W4A16_NVFP4` (including row-wise dequantization of `W4A16_NVFP4` G16
  embeddings to BF16), and packed pseudorandom-quantized (`NRV1` G128,
  `NRV2` G16/G32/G64/G128, `NRV3` G16/G32/G128) dense and routed-expert weights,
  with `hf_quant_config.json` fallback when `config.json` omits
  `quantization_config`, split Mamba input projections (`z_proj`, `x_proj`,
  `B_proj`, `C_proj`, `dt_proj`), and row-wise dequantization of `FP8_WO`
  C-RADIO vision weights to BF16. Dense `NRV2` G128 shared experts stay on A16
  unless calibrated `input_scale` tensors are present. Synthetic NRV2 geometry
  substitution for kernel/latency benchmarking is exposed programmatically via
  `PreparationConfig(nrv2_mock_mode="hybrid"|"a16"|"a4")` rather than as a
  public catalog alias.
- **Execution and state:** Mamba-2 prefill uses b12x packed selective scan;
  decode and verification use FlashInfer state updates. Continuation rows retain
  BF16 recurrent state, convolution history, partial KV pages (FP8 E4M3 or
  block-16 `nvfp4_4o6k` under `--kv-cache-dtype nvfp4`), and LiLiCorr
  context/rollback records. Routing excludes padded target rows via valid-token
  counts. Shared experts overlap routing and routed experts through 64 rows
  (serial above 64 rows, with deferred launch through 8 tokens), and LiLiCorr's
  separately scaled NVFP4 gate/up projections overlap (`--no-stream-overlap`
  serializes both).
- **Flags (`NemotronHParameters`):** `--kv-cache-dtype fp8|nvfp4` (default
  `fp8`; `nvfp4` stores paged attention K/V in SM120/SM121 block-16
  `nvfp4_4o6k` four-plane layout, shrinking KV page bytes by 43.75% for
  +77.8% KV page capacity), `--expert-scale-compression csf` (on
  `nemotron-3.5-super-vl-nvfp4`, compresses ungated ReLU-squared NVFP4 A4
  routed-expert block scales and shares expansion scratch across routed layers;
  planning keeps the native weight budget; rejected on `nemotron-bolt-24gb`),
  `--no-stream-overlap`,
  `--native-dense-activations`, `--online-mxfp8` (requires LiLiCorr
  speculation; quantizes unquantized BF16 LiLiCorr draft-body projections to
  MXFP8), and `--draft-body-quantization mxfp8|nvfp4` (requires LiLiCorr
  speculation; quantizes unquantized BF16 draft-body projections independently
  of target and proposal-head precision, and rejects `nvfp4` when combined with
  `--online-mxfp8`).
