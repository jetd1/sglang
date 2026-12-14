# DeepSeek V4.1 Flash 1214 — B300 Fast deployment overlay

**B300 Fast only.** This bundle combines the 1214 common source at
`8bc5bddf6765cc0743aa52cc1cfe8118d51913b2` with the low-ratio prefill
files from `753de61181a658c4da6dde30835c837cb8ce2761`. For PRO use the
separate common bundle, never this archive or its installed tree digest.

This directory is the deployment source, independent of the repository's generic
`python/` tree. This revision carries **DeepSeek-V4.1-Flash-1214 token-boundary
adaptation**, based on the validated complete-overlay commit
`c3c16e83f5ec02108e8f50bb32d7e7f88b8d4094`. Its earlier fixes derive from the
`dd3618209ea01705d07f36ecf56b24a2f536743c` and `04d1bda93308b4aeb6d0c625033f650da6b3be16`
source trees. Package the candidate from its own worktree branch and pin an immutable
commit; changing the shared deployment branch is a separate recorded action. The 1214
revision is a CPU-verified candidate, not a deployed-model acceptance. Four frozen single-GPU synthetic
prefill cases satisfy their numerical criteria; the request-budget change has
real-function CPU regressions only. Isolated full-model/long-task gates remain
unpassed. Do **not** `pip install` this checkout, put its generic `python/` on
the serving `PYTHONPATH`, or use an older DeepSeek branch as a replacement for
this runtime.

## Baseline and contents

- Runtime image: `docker.io/lmsysorg/sglang@sha256:3dbc313030a6ef2c5d7de8ecf48e9aece722694a82182cb618cc82b588816349`.
- Platform manifest: `sha256:c4ca651192e57e91989b5176c3665148131b9a171e53861dee87f5e57cef25b5` (`linux/amd64`).
- Image config: `sha256:a4cfe088e1c40c1f10b08e716ace45f62c82e050ffaef983fd783ca52f3d870c`.
- Complete package source layer: `sha256:52f078c87b74c74ff1f1a469469a62031ce00c710700b2f5c278ad791961ab08`, 12,544,141 compressed bytes.
- Layer prefix: `sgl-workspace/sglang/python/sglang/`.
- The image's Git/build/overlay commit labels are **unknown**. The layer, not a
  guessed Git commit, is the exact baseline. The later compile layer adds only
  `.pyc` files, not replacement source.

`runtime-overlay/sglang/` contains the entire recovered package: 4,752 image files,
three new Fast modules and the internal `.clang-format` symlink, including headers, kernels,
assets and third-party notices. Common fixes are already in that tree.
`profiles/` contains complete replacement files for the optional sm120 changes.
No native binary, model weight, production request, response, observer, or new
sampling/tie-break experiment is added by this overlay.

`manifest.json` records every baseline file hash, symlink, executable-file list,
final common file hash and profile file hash. The baseline tree digest is SHA256
of sorted UTF-8 `relative_path + NUL + hex_sha256 + LF` records for regular files;
symlinks are recorded separately. Keep all license and attribution files.

The historical `2bb25dc18bc27321fb116bbefcaddaf13c1c1754` tree is **not** this
baseline; only part of it matched the image. In particular, this package retains
the actual image's draft worker, rather than replacing it with the older fork
copy. The old CPFS overlay did not contain guards at these batch boundaries;
the identity of the previously reported private incident fix remains unknown.
This is not a claim that the issue was never fixed before.

## Changes relative to the immutable image

| Location | Change | Origin / scope |
| --- | --- | --- |
| `srt/managers/scheduler_components/batch_result_processor.py` | Convert selected-token logprob rows only when they are Tensors, in both prefill and decode | Reuses the existing normalization convention and CPU regression from `c3e375fe6a8e7c5932f563a8ae81cdff030d548c`; all other consumer bytes retained |
| `srt/function_call/function_call_parser.py` | Bound held streaming text, flush it and latch parsing off after the guard fires | Existing B300 v5 / PRO6K v6 parser guard, byte-identical between those captured deployments |
| `srt/environ.py` | Declare `SGLANG_TOOL_CALL_BUFFER_LIMIT` | Existing guard, no upstream fields removed |
| `profiles/sm120/kernels/ops/attention/flash_mla_sm120.py` | Extra-pool footer reblock and separate buffer; preserve token-slot indices and candidate counts | Inherited page-layout adaptation plus a minimal candidate correction: remove incorrect index expansion and length multiplication; no numerical/quality acceptance claimed |
| `profiles/sm120-shim/srt/layers/attention/deepseek_v4_backend.py` | Strict decode-indexer metadata shim | Existing optional shim; only selected with explicit `--sm120-shim on` |
| `srt/speculative/dspark_components/dspark_planner.py` | `row_verify_budgets` bounds each request's verify width by the last legal position and remaining generation tokens; capped rows' padding columns replay the anchor column | DSPARK request-budget candidate on `04d1bda9`; addresses the CPU-proved window/RoPE boundary (issue class #33454), GPU parity unverified |
| `srt/speculative/dspark_components/dspark_worker_v2.py` | Budget-capped rows run the live window through a ragged layout on the eager path; folding is disabled for capped steps | Same candidate; no full-width graph replay for capped rows |
| `srt/speculative/dspark_components/dspark_verify.py` / `srt/speculative/dflash_info.py` | `allow_cuda_graph` gates the target-verify graph on budget-capped steps | Same candidate; plumbing only |
| `srt/managers/scheduler.py` | Overlap loop drains the pending result before a budget-limited window and filters finished rows, so zero-budget rows finish instead of verifying a bonus token | Same candidate; `_needs_dspark_budget_sync` engages only within `2 * draft_token_num` of a request's budget |
| `srt/entrypoints/openai/encoding_dsv41.py` | Retain control-token spans through rendering, fast-tokenizer encoding, tool/result images and assistant grounding | Adapt the official 1214 `_Prompt`/`tokenize_prompt` while preserving the existing public encoder signature, reasoning-history policy and numeric effort; explicit low/high/xhigh/max now mean 50/75/75/100 as in the reference |
| `srt/entrypoints/openai/serving_chat.py` | Consume those spans in the serving path and map OpenAI effort aliases | `medium`/`minimal`/`none` normalization keeps the separately configured `SGLANG_DSV41_REASONING_EFFORT=max` fallback; image and continuation boundary handling does not reorder data |
| `srt/entrypoints/openai/chat_encoding.py` | Use the same boundary-aware tokenization in the shared standalone encoder | Keeps the public `encode_simple_chat` token-ID contract; no recipe or other new dependency |
| `srt/parser/reasoning_parser.py` | Initialize continued DSV41 responses from the selected thinking mode | Literal `<think>` markers in the assistant prefix must not override the mode after span-aware tokenization; other models are unchanged |

The B300 Fast tree modifies **14 image files**: nine inherited from `c3`,
four for the 1214 protocol and `srt/layers/attention/deepseek_v4_backend.py`.
It adds three modules under `srt/layers/attention`: `dsv4/candidate_blocks.py`,
`dsv4/dense_prefill_indexer.py` and `mqa_logits_utils.py`. The installer checks
these against `new_runtime_files` separately; they are absent from the image
baseline and required after installation. Eager FP4 prefill uses bounded
query tiles and compact candidate blocks, not a new native ABI. The Torch
fallback shares the block format; decode/verify masks are unchanged.

The logprob regression proves a consumer contract defect, not the identity of
the live failing batch's list rows and **not** the cause or cure of PRO6K output
quality differences. The inherited decode-indexer shim is unchanged. The sm120
candidate corrects a separate source/native token-slot/count contract, not the
logprob defect: FlashInfer 0.6.18 consumes linear token slots and candidate counts,
while footer reblocking preserves those units. Expanding a slot by the page
split ratio or multiplying its length changes the gathered keys. The footer
splitter and its independent extra buffer remain necessary and are retained.
This changes only the sm120 profile; the complete common/B300 source is unchanged.

## Runtime compatibility and profiles

Keep **all installed wheels and native libraries from the pinned image**. Its
build history specifies Python 3.12 / CUDA 13.0.3, and the bundled kernel source
identifies `0.4.6.post1`; these are provenance, not permission to reinstall an
arbitrary matching wheel. No native build or ABI upgrade is part of this change.
An image reference supplied to the installer is a deployment assertion, not an
in-container proof of the running OCI digest. The deployment controller must pin
and verify the actual image ID as well.

Select `--profile b300` in the Fast entrypoint. Isolation is by **bundle**,
not a device check. All profiles in this archive install the three Fast modules;
`sm120 --sm120-shim off` would also install the Fast backend, while `on`
replaces it with the frozen shim backend. The sm120 options below describe
installer compatibility only, not deployment targets for this package.

| Profile | Common tree | Extra-pool patch | Decode-indexer shim |
| --- | --- | --- | --- |
| `b300` | Complete | No | No |
| `sm120 --sm120-shim off` | Complete | Yes | No |
| `sm120 --sm120-shim on` | Complete | Yes | Yes |

PRO5000 and PRO6000 share the sm120 source profile, not automatically the same
serving settings. PRO5000 live compatibility has **not** been verified. The
captured PRO6K experimental deployment explicitly skipped the shim. Preserve
that choice unless a separately approved experiment changes it; there is no
implicit shim default.

TP/EP, memory fraction, context, DSPARK, cache policy, parser selection, model
paths, effort fallback and resource settings remain in `jetd1/llm-deploy`.
The overlay does not alter `/v1/messages`, reasoning/default semantics, request
parameters, model weights or routing. Those source files are retained and
included in whole-package verification.

## One installation order

Run only during an approved container startup, **before any serving process or
SGLang import**. Never install into a running worker. Existing cache setup,
weight checks and serving arguments remain the deployment entrypoint's job.

1. Pin the runtime image and overlay Git commit; distribute the complete bundle.
2. Replace the old parser/environ copy and sm120 append/rewrite steps with this
   installer. Do **not** run old CM patches after it, or prepend an old source
   tree through `PYTHONPATH`.
3. Install the complete common tree, followed by the selected sm120 overrides.
   The installer first validates the entire package against baseline/final
   hashes, rejecting an unknown file, changed draft, stale source or wrong
   image assertion before writing. Identical repeated installation is allowed;
   changing an already-installed architecture profile is rejected when its
   bytes do not match the new profile. Use a fresh container for profile changes.
4. Run final `verify` with exactly the same options, then immediately `exec` the
   original server command. Do not import SGLang or apply another patch between
   verification and `exec`.
5. Record overlay commit, bundle SHA256, manifest SHA256, profile/shim choice,
   actual image ID and installation report with the deployment record.

Example (paths are discovered or supplied, never baked into source):

```bash
set -euo pipefail
: "${OVERLAY_DIR:?complete extracted bundle directory}"
: "${RUNTIME_IMAGE_DIGEST:?digest pinned by the deployment}"
PKG=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("sglang").origin).parent)')
python3 "$OVERLAY_DIR/overlay.py" install --package-root "$PKG" \
  --image-digest "$RUNTIME_IMAGE_DIGEST" --profile b300
python3 "$OVERLAY_DIR/overlay.py" verify --package-root "$PKG" \
  --image-digest "$RUNTIME_IMAGE_DIGEST" --profile b300
# Immediately exec the existing, approved server command here.
```

For sm120, replace `--profile b300` in **both** commands with
`--profile sm120 --sm120-shim off` (or explicitly `on`). The installer emits a
JSON report with version, manifest SHA, source layer, image assertion and changed
file hashes. It does not start a server or modify environment defaults.

## Package and CPU validation

From this directory, using Python 3.12 and an unused output filename:

```bash
python3 overlay.py pack --output deepseek-overlay.tar.gz
sha256sum deepseek-overlay.tar.gz manifest.json
```

The bundle contains the complete runtime tree, profiles, manifest, installer,
licenses and focused tests. File order, ownership, timestamps and gzip metadata
are deterministic; an existing output file is never overwritten.

Run the focused regression against the complete common tree, with the pinned
runtime's test dependencies or a separately recorded CPU environment:

```bash
PYTHONPATH=runtime-overlay python3 -m pytest -q tests/test_logprob_rows.py tests/test_overlay.py tests/test_sm120_extra_slots.py tests/test_dspark_request_budget.py tests/test_encoding_dsv41.py tests/test_dense_prefill.py
```

`tests/test_dense_prefill_gpu.py` requires native B300 execution. A CPU skip
is not evidence of kernel, TP8, full-model, or long-context acceptance.

The selected-token regression uses the real producer, output object and both
normalization helpers. It covers mixed optional rows, all-Tensor rows, already
materialized lists, order, selected-token indices and list-row identity. It
fails on the unmodified image consumer. Installer tests cover fail-before-write,
profile selection and full-bundle reproducibility/completeness.

The candidate's additional CPU regression executes the actual prefill adapter
function from this profile with real torch index/length operations. Only the
GPU page-copy and native attention boundary are replaced; it is not a handwritten
translation of the index formula. PBS128/256, absent/present candidate lengths,
negative padding and a final legal pool slot fail in four subcases before the
minimal change and pass after it. It also checks the independent extra buffer key.
Candidate deployment tests: 8 passed, 19 subtests passed. CPU boundary tests do
not execute the splitter kernels or native attention. A first numerical probe
attempt expired before usable container/output evidence, so its infrastructure
failure supplies no GPU correctness result. A separately approved child process
then completed the frozen four-case single-GPU numerical comparison described
below. Full-model and long-task gates remain pending; no candidate server or
production deployment is implied.

Single-GPU synthetic validation on 2026-11-07 used the pinned image's PyTorch
2.13.0+cu130 / CUDA13.0, FlashInfer0.6.18 and AOT binary SHA
`a17d69ee8024686be65cbfcc22e0f01a35475ec1eb8cc04fe6bc8170ccd07764`.
Q65/H8/D512, mainPBS128/topk128, extraPBS128 or256/topk512, negative padding,
per-query lengths and absent/present attention sink were held fixed, with
seed20261107 and atol=rtol0.05 declared before execution. All original and
rewritten indices were allocation-safe. Each case called the original adapter
and minimal candidate once, eight native calls total, with an independent
FP32 reference dequantizing and gathering the original packed source pages.

| Case | Candidate vs intended max abs | Original vs intended max abs | Original vs rewritten-input reference max abs |
| --- | ---: | ---: | ---: |
| PBS128 / no sink | 0.004896 | 0.765049 | 0.004430 |
| PBS128 / sink | 0.002666 | 0.630166 | 0.001552 |
| PBS256 / no sink | 0.007381 | 0.995464 | 0.004722 |
| PBS256 / sink | 0.002713 | 0.850774 | 0.002841 |

All candidate/intended and original/rewritten-reference elements satisfied the
frozen tolerance; all four original/intended outputs failed it. The tested
candidate prefill function AST matches this profile's function. Complete probe
wall time was4.6113s, including its initialization and first kernel compilation;
Torch allocator peak650657792B excludes driver/native allocations. Timing is
not a benchmark: original/candidate call order and compilation history differ.
The original service's process identity, health, zero request/queue gauges and
all GPU memory readings were checked restored afterward. Its GPU was used by
the probe and is not an untouched-scene control.

This establishes the numerical token-slot/count mismatch and correction for
these synthetic inputs, not that every CUDA path, distributed execution, real
activation distribution or historical long-task quality issue is repaired.
No CPU out-of-bounds fixture was sent to the GPU. Raw synthetic inputs, per-mode
outputs and references were saved before advancing; result SHA256 is
`247f172bafd80815b8fa50d719dd150e45a90fc1e12a53c9bfba5ae23ad625a4`.

The baseline's earlier offline verification on 2026-11-07 used Python 3.12.3 / PyTorch 2.15.0+cpu,
with CUDA unavailable (not the pinned image's GPU environment):

- Unmodified image consumer: 10 failing selected-token subcases, with the
  expected `AttributeError: 'list' object has no attribute 'tolist'`.
- Complete overlay tests: 7 passed, 15 subtests passed, including the reviewed
  extra-model-symlink rejection (verified red before the installer fix).
- Neighboring hidden-state, speculative-grammar, fast-input/chunk-stitching
  logprob and output-streamer fixtures from `2bb25dc18bc27321fb116bbefcaddaf13c1c1754`:
  19 passed, 7 CUDA-only skips, 14 subtests passed against this complete runtime.
- `compileall` of SRT, kernels and profiles passed. New installer/tests pass Ruff
  checks/formatting. Full-import `git diff --check` reports inherited whitespace
  in seven byte-identical image files; those bytes are intentionally retained.
- Independent source/runtime and packaging reviews completed; one installer P2
  (extra symlink not rejected) was reproduced, fixed and re-reviewed closed.

The request-budget regression exercises the actual `alloc_verify_window`,
`row_verify_budgets`, worker `_forward_decode`, `event_loop_overlap`, accept
cap, `run_non_compact`, `_run_ragged`, `_forward_prepared_verify`,
`DFlashVerifyInput.prepare_for_verify`, decode-graph `can_run_graph` and
`ModelRunner._forward_raw` functions; `ForwardBatch.init_new`, native model
execution and the graph runners' capture buffers are the only seams. Boundary
rows (remaining 1/3 of 6) fail before the fix with out-of-window positions
`[P..P+5]` crossing the RoPE table; mixed budgets `[1,6]` exceed the
single-row layout grid; the static fast path hits an undefined
`allow_cuda_graph`; a disabled graph is still replayed by `_forward_raw`; and
a simulated 6-accept commits past a 1-token budget. After the fix, positions
stay `< context_len`, padding columns replay the anchor column, the budget
ragged layout verifies the live window only (grid `bs*W`), the eager pin is
threaded through every layer and honored by the graph runner, the overlap
loop drains then filters finished rows, and full-budget batches keep the
unmodified fast path. All subtests were red on the unmodified source and
green after the change (19 passed, 26 subtests in the whole suite). GPU
parity, distributed runs, CUDA graph capture and production crash causality
are **not** verified; the five historical PRO arms' `vectorized_gather`
asserts remain unproven against this single root cause until a GPU-model
gate runs. The simulated-accept cutoff uses the real AcceptGreedy/Finalize/
BuildOutTokens kernels on CPU.

CPU tests do not validate CUDA D2H, kernel execution, GPU memory, distributed
scheduling, DSPARK serving, long-input quality or native Messages end-to-end.
Before production rollout, separately validate the approved single-worker
experiment, then drain/switch/check one B300 arm at a time; stop on failure.

## Rollback

Keep the previous image digest, original entrypoint/CM, environment and exact
serving configuration in `llm-deploy`. Roll back through a separately approved
container replacement using those original artifacts, not by mixing old source
files into an already-running process or changing only one Python file. The
installer deliberately provides no in-process undo. New startup loses GPU/KV/RNG
state; retain experiment evidence before a controlled restart.
