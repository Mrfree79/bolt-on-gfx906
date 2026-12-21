# NewRig — A Self-Hosted LLM Brain on Mixed AMD Vega GPUs

*A workstation running a local LLM agent stack on two AMD datacenter Vega cards — no CUDA, no cloud
inference. This is the public write-up: the AI core (brain, routing shim, subagent, embeddings) and the
measured performance behind it. Numbers are measured on the machine, dated, and labelled with the config
they were taken on; nothing is estimated.*

---

## The box

| | |
|---|---|
| CPU | Intel Core **i9-7980XE** — 18 cores / 36 threads, 2.6 GHz base, 4.4 GHz boost |
| RAM | **32 GiB** |
| GPU 0 | **AMD Instinct MI25** — Vega 10, **gfx900**, **16 GiB** |
| GPU 1 | **AMD Radeon Pro Vega II (≈MI50)** — Vega 20, **gfx906**, **32 GiB** |
| Storage | **1.8 TB HDD** holding all model weights + the container store |

The hard constraint is **32 GiB of system RAM against models whose weights are 29–43 GB**. That single
fact drives most of the configuration below. The GPUs are driven through **ROCm/HIP** (gfx906 brain) and
**Vulkan/RADV** (the gfx900 subagent) — never CUDA. A card is always identified by **chip + PCI
address**, because HIP and DRM indices don't line up with each other.

---

## The AI core

Three llama.cpp servers plus a small routing shim:

- **Brain** — the main model, on the 32 GiB gfx906 card.
- **Shim** — a loopback reverse-proxy the agent talks to; it forwards to the brain and routes subagents
  elsewhere.
- **Subagent server** — a smaller model on the 16 GiB gfx900 card, over Vulkan.
- **Embeddings** — a text-embedding model, also on the 16 GiB card.

### The brain — how it's launched

- **Model:** `NVIDIA-Nemotron-3.5-Bolt-74B-A9B` (abliterated **AD-IQ2_XS** quant) — a 74B hybrid
  Mamba/MoE that activates ~9B per token.
- **Binary:** a **gfx906-specific llama.cpp fork** ("furnace") built for Vega 20, run with
  `GGML_CUDA_REPACK=0`.
- **Served on** a single slot (one user, full context), API-key gated.

The handful of load-bearing flags, and why each matters:

| Flag | Why it matters |
|---|---|
| `--load-mode none` | The 29 GB file would mmap into 32 GB RAM and page-fault/swap-thrash forever; this streams tensors straight to VRAM instead. |
| `-ctk f16 -ctv f16` | f16 KV cache — the big deep-context decode win (see below); keeps decode flat instead of collapsing. |
| `-ub 2048` | Micro-batch size tuned for gfx906 prefill throughput. |
| `--parallel 1` | One slot, so the full context belongs to a single conversation (no KV split). |
| `--ctx-size 262144` | 256 K token context — the hybrid architecture keeps a growing KV only on the attention layers, so this fits. |

### The shim

A ~500-line Python reverse-proxy bound to **loopback only**. The agent (Claude Code) sends every request
to the shim; the shim:

- maps the request to the brain and **injects the API key** on the way through,
- runs the brain **thinking-off** on the chat path,
- **routes subagent calls to the subagent server** instead of the brain (with an input-token cap sized to
  that card's smaller KV pool), so background subagents never evict the main conversation's cache,
- logs one JSON line per request (arrival + outcome: stage, status, bytes, elapsed).

Because llama.cpp ignores the client's model-name field and serves whatever is loaded, the upstream can
be swapped without touching the client.

### The subagent server

Claude Code's Explore/Task subagents run on **Qwen3.6-35B-A3B (IQ3_XXS)** on the **MI25 (gfx900) over
Vulkan/RADV**, 128 K context, single slot. It's launched by a wrapper that resolves the card's render
node by its **stable PCI address** at start (render-node numbers can shuffle across reboots) and pins
Vulkan to that one device. A **text-embedding model (nomic-embed-text)** shares the same card.

---

## Performance — measured

> Method: single-slot, warm unless noted. "Probe" = idle server via raw `/completion`
> (`temp 0 / top_k 1`, discarded warmup first), prefill/decode read from llama.cpp's own `timings`.

### Live production config — furnace binary + f16 KV

The two choices that define the live profile are the **gfx906 furnace binary** and the **f16 KV cache**.

**f16 KV — the deep-context decode behaviour (the defining property).** `-ctk/-ctv f16` vs `q8_0`, same
model/flags, idle probe (2026-11-12, on the then-current b11833 binary):

| depth | prefill (q8 → **f16**) | decode (q8 → **f16**) | decode change |
|---|---|---|---|
| 2 k | 355.9 → **312.4** | 34.5 → **31.4** | −9% (f16 marginally slower where attention is noise) |
| 100 k | 293.6 → **293.7** | 14.8 → **32.2** | **+117% (2.2×)** |
| 150 k | 262.8 → **262.9** | 11.4 → **30.1** | **+164% (2.6×)** |

**The signature of the live config: decode holds ~30–32 tok/s all the way to 150 K** instead of
collapsing to ~11. Cost: **+0.93 GB VRAM**, and **byte-identical output** to q8 at `temp 0`.

**Furnace binary — shallow/mid prefill & decode** (live server, production-match flags, repack off;
2026-12-07):

| depth | prefill tok/s | decode tok/s |
|---|---|---|
| 2 k | 369.2 | 38.28 |
| 40 k | 367.7 | 36.69 |

**Honest caveat:** the two wins were benched independently — f16 KV on the b11833 binary, the furnace
binary on q8 KV — and the combination was adopted on those two results rather than re-benched as a pair.
No single run measures furnace + f16 together; each table is accurate for the change it isolates.

### Why f16 wins at depth — decode op-time profile (rocprofv3)

Per-op kernel-time split of decode, 2 K vs 100 K context:

| Bucket | 2 k | 100 k | O(ctx)? |
|---|---|---|---|
| **Attention (flash-attn)** | 3.2% | **58.0%** (224 → 7579 ms, 33.9×) | **YES** |
| MoE experts + quant matvec | 69.9% | 27.7% | no |
| Elementwise / norm / copy | 10.6% | 5.6% | no |
| Router / top-k (F32) | 6.7% | 3.6% | no |
| Mamba scan (fixed-size state) | 5.4% | 2.9% | no |
| Activation quantize | 4.2% | 2.3% | no |

Flash-attn is the **only** term that grows with context; everything else is flat in absolute time. At
depth the card is **attention/KV-bound, not expert-bound**, and the gfx906 flash-attn kernel pays a
per-step q8 KV dequant cost. Running f16 KV removes that cost — which is exactly why f16 buys 2.2–2.6×
decode at deep context and is marginally slower at 2 K (where attention is only 3% of the work).

### How I got here — the historical baseline (b11833 binary, q8_0 KV)

Before those two changes, the brain ran the b11833 binary with q8_0 KV. That is the baseline everything
was measured against:

| ctx depth | prefill tok/s | decode tok/s |
|---|---|---|
| ~2 k | 355.9 | 34.52 |
| 36 k | ~323 | 23.6 |
| 58 k | ~307 | 19.5 |
| 100 k | 293.6 | 14.79 |
| 150 k | 262.8 | 11.40 |

Note the **decode collapse at depth (34.5 → 11.4)** — that's the problem f16 KV solved. The binary A/B
(furnace vs b11833, 2026-12-07) showed **prefill par, decode +6.8–7.6%**; the whole early furnace
regression turned out to be one env var — repack-ON halves prefill on this quant, `GGML_CUDA_REPACK=0`
recovers it.

---

## Worked example — the stack driving a real tool call

A real orientation session from tonight, just after the rollback brought the brain back up on `:1243`.
A fresh Claude Code session was asked to orient itself on the machine, and ran a normal agentic
tool-loop to do it. The envelopes below are **real lines from the shim's request log** (method, sizes,
timing, outcome); the shim records request *envelopes*, not message bodies, so the individual tool-call
JSON is **not** stored on disk — the actions are described from the session, not invented:

```text
# First turn after the reload — a cold warmup penalty on the very first request:
{"ev":"recv","path":"/v1/messages","clen":103948,"t":"03:09:45"}
{"ev":"done","path":"/v1/messages","stage":"ok","bytes":9185,"ms":56325,"t":"03:10:41"}   # 56 s cold

# …a run of quick tool-call turns (each ~3–6 s)…

# Final turn — the brain writes the orientation summary (~129 KB output, 30 s):
{"ev":"recv","path":"/v1/messages","clen":109541,"t":"03:12:12"}
{"ev":"done","path":"/v1/messages","stage":"ok","bytes":129044,"ms":30459,"t":"03:12:43"}
```

Between those envelopes the brain drove the loop itself. Over the turn it **read `~/CLAUDE.md`**,
**read `docs/index.md`**, ran **`curl` health checks against the local service endpoints `:1243` /
`:1250` / `:5678`**, **checked free RAM**, **listed the workspace directory**, and then **wrote the
orientation summary** — the final 129 KB / 30 s generation above. The first request paid a 56 s cold
warmup (the server runs `--no-warmup`); every subsequent tool round-trip through the loopback shim
returned in single-digit seconds. The point: the brain both **emits** valid tool calls and **consumes**
their results across a multi-step task, unattended.

---

## A model I tried and dropped — Qwen3-Next-80B

For one day I trialled a **Qwen3-Next-80B-A3B IQ4_XS (42.6 GB)** brain spanning **both** cards over
Vulkan, then rolled back. The bench looked competitive:

- **f16 KV / 96 K ctx:** 4 k 559.9/41.37 · 16 k 712.3/40.68 · 64 k 422.9/34.48 (prefill/decode tok/s)
- **q8_0 KV / 256 K ctx (both cards ~100% VRAM):** 4 k 541.4/40.72 · 16 k 635.3/38.69 · 64 k 328.7/30.73

But throughput wasn't the problem — **behaviour** was. In live use:

- **Decode sagged to ~28 tok/s at ~80 K context** — deeper than any bench depth, i.e. worse exactly where
  real agent sessions live.
- **A single file-rename task emitted 20,460 tokens of output that never reached disk** — the rename was
  lost and **zero files were modified**. It looked productive and did nothing.
- **It fabricated an entire "top 3 AMD ROCm projects" document** — inventing repo names, star counts and
  install commands, **all confirmed false against the GitHub API** and purged afterward.
- First load into VRAM required `--load-mode none` — without it the 42.6 GB file thrashed swap on the
  32 GB host and never finished loading.

It's parked. The Nemotron Bolt brain is the live model.

---

## Credits — everything here that isn't the operator's own

This build stands on other people's work. In particular:

- **NVIDIA** — the base model, **NVIDIA-Nemotron-3.5-Bolt-74B-A9B** (hybrid Mamba/MoE).
- **AtomicChat** — the **abliterated AD-IQ2_XS quant** of the Nemotron Bolt model that is the live brain.
- **sixvolts** — the **gfx906 "furnace" llama.cpp fork** (`branch gfx906-perf`) that is the live brain
  binary, giving gfx906 its prefill-par / decode-+7% result.
- **mixa3607 and the llama.cpp team** — the **gfx906 image/build lineage** this stack's AMD llama.cpp
  images descend from.
- **The llama.cpp project (ggml-org / Georgi Gerganov and contributors)** — the inference engine behind
  every LLM server here (brain, subagent, embeddings), including the Vulkan build `b11829`.
- **The Mesa / RADV developers** — the open Vulkan driver that lets a single process drive both Vega
  generations (gfx900 + gfx906), which is the only way the two-card configurations work.
- **AMD ROCm/HIP** — the compute stack for the gfx906 brain and the embedding server.
- **Alibaba's Qwen team** — the **Qwen3.6-35B-A3B** subagent base model (and the Qwen3-Next-80B base used
  in the parked trial).
- **nomic-ai** — **nomic-embed-text-v1.5**, the embedding model.
- **mradermacher** and **huihui-ai** — the GGUF quant and abliteration lineage used in the parked
  Qwen3-Next trial.
- **Podman** — the rootless container runtime the whole stack runs under.
