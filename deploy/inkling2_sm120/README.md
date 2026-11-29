# Inkling 2 Small on SM120

Use `docker.io/lmsysorg/sglang@sha256:e053b8831b8cbd7e8dfd32e00c542ce0ab932b7568c6df1815c67946f27c71e4` (linux/amd64). Its SGLang checkout is `888fd08012199b28e89bdee100497439c473fbf9`, tree `5066ea9cf2ce646749aa63c507bac8de3f7a1b2f`. The overlay uses the complete `python/sglang` tree at the deployment commit, including the JIT sources. It does not reinstall dependencies, rebuild AOT wheels, write into the image checkout, patch the router, or publish an endpoint. Keep the image's `tml-renderers==0.4.2`; the current renderer API in 0.5.x is not compatible with this source.

Checkpoint: Thinking Machines `thinkingmachines/Inkling-2-Small` (mixed NVFP4/MXFP8), [Hugging Face revision `885d78bfca61a7e9a498e33cfa7ad35850533b8c`](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c) / ModelScope revision `e5c86730e192c7bb39811cabdad82cdbbd66894e`. Supply a verified, complete, local snapshot on a read-only mount. Do not substitute the pure MXFP8 model.

## Launch from a pinned bundle

Build the tarball from a trusted checkout using a **full Git commit SHA**, not a moving branch name:

```sh
git archive --format=tar "$OVERLAY_COMMIT" LICENSE python/sglang deploy/inkling2_sm120 \
  | gzip -n > inkling2-sm120-overlay.tar.gz
sha256sum inkling2-sm120-overlay.tar.gz
```

Inside the digest-pinned image, verify the tarball SHA-256 against the publisher's independent pin before extracting to an empty directory. The single entry point checks the base HEAD/tree and the resolved Python package path, and replaces any previous `PYTHONPATH` overlay:

```sh
bash deploy/inkling2_sm120/run.sh --check
bash deploy/inkling2_sm120/run.sh /path/to/verified-checkpoint
```

Defaults: 8 GPUs, TP8/EP8, no MoE all-to-all, NCCL, FA4, BF16 dense/KV, both CUDA Graph paths, DSpark width 8 as pinned by the checkpoint, 384K context and shared KV pool, 2 active requests, 1,024-token prefill chunks, and loopback only. These are the known-good pre-overlay 384K profile defaults, not a claim that a 1M profile is GPU-qualified. To test 1M, set both `INKLING_CONTEXT_LENGTH` and `INKLING_MAX_TOTAL_TOKENS` to `1048576` and verify allocation/graph readiness on the target. The launcher also accepts `INKLING_MAX_RUNNING_REQUESTS`, `INKLING_CHUNKED_PREFILL_SIZE`, `INKLING_MEM_FRACTION_STATIC`, and `INKLING_PORT`.

With an actual KV capacity of at least 1,048,576, no dLLM, and DSpark (no extra prompt reserve), the scheduler's `max_req_input_len` is 1,048,570 and `max_req_len` is 1,048,576. Near the boundary, count **tokenized and framed** prompt tokens; to exercise the last positions, use prompts below the effective limit and enough output budget to finish by length, not by early EOS. Do not infer boundary coverage from a longer requested budget alone. The request table leaves decode-ahead space for the width-8 speculative window; the Inkling2 MTP overlay protects the fixed-size draft RoPE table, and the existing scheduler caps externally emitted tokens.

## Source changes

| Deployment commit | Source | What changed |
|---|---|---|
| `2217adc28e4aa16ce77ff99b9e533851361fadfd` | [sgl-project/sglang PR #53446](https://github.com/sgl-project/sglang/pull/53446), `150ea6743a227c372ad33a928040e306c693e01c` | Route to the existing Triton sort when the CUDA route kernel exceeds the device's shared-memory limit. |
| `cc0e90c771c8b6648e57c489d2233a779d881e61` | `deploy/k3-overlay-v9-fullset-20260905`, `bb836c59d582acf4e3984fa15e8e53a81979be1b` | Repeat cumulative input/cache usage on the final Anthropic Messages `message_delta`. |
| `ce0fa638138b5160f4c09906668a4e1c3f5ccb17` | Adapted from `deploy/deepseek-v4.1-flash-overlay`, `edca9a398dcc80be2421125c3b581b1d6d5f629c` | Bound Inkling2 draft RoPE lookups, preserving legitimate positions, KV slots, accept/commit rules and CUDA graph shapes. |
| `ee0fe3b06ad73fa42335ed918b6c9b1c656e2b48` | Adapted from `fix/anthropic-exif-orientation`, `964e18a21fe2ce363bb694136006bfcc3a05d867` | Apply EXIF orientation before patchifying tagged JPEG bytes; leave untagged JPEG and non-JPEG pixels unchanged. |

The DeepSeek SM120 sparse-MLA token-slot shim is not used by FA4. The selected-token logprob Tensor/list normalization and emitted output-length caps already exist in this base. Inkling2 uses token-level tool parsing; the DeepSeek text parser guard is not used on this stack. Inkling2 target verify does not re-run multimodal embedding, so the old DeepSeek multimodal prefix fix is not needed. A separate Responses-to-Chat relay keeps its own release and contract, independent of this worker overlay.
