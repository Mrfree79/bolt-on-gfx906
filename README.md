# A Self-Hosted LLM Stack on Mixed AMD Vega GPUs

Everything below runs on two AMD Vega cards (no CUDA, no cloud inference), and every number is measured on the machine, dated, and labelled with the config it came from. This is a build guide: with a comparable gfx906 card you should be able to stand the same stack up.

---

## The box (prerequisites)

| | |
|---|---|
| CPU | Intel Core **i9-7980XE**, 18 cores / 36 threads, 2.6 GHz base, 4.4 GHz boost |
| RAM | **32 GiB** |
| GPU 0 | **AMD Instinct MI25**, Vega 10, **gfx900**, **16 GiB** |
| GPU 1 | **AMD Radeon Pro Vega II (≈MI50)**, Vega 20, **gfx906**, **32 GiB** |
| Storage | **1.8 TB HDD** holding all model weights + the container store |

The hard constraint is **32 GiB of system RAM against models whose weights are 29-43 GB**. That single fact drives most of the configuration below. The GPUs are driven through **ROCm/HIP** (gfx906 brain) and **Vulkan/RADV** (the gfx900 subagent), never CUDA. A card is always identified by **chip + PCI address**, because HIP and DRM indices don't line up with each other.

You need: a working amdgpu kernel driver (`/dev/kfd` and `/dev/dri` present), ROCm userspace for the gfx906 build, and Mesa RADV for the Vulkan one. The minimum useful build is one gfx906 card with 32 GB VRAM for the brain. The second (gfx900) card is only for the subagent and embeddings; skip it if you have one card.

---

## The stack, in one picture

- **Brain**: the main model, on the 32 GiB gfx906 card, served by a llama.cpp server.
- **Shim**: a loopback reverse-proxy the agent talks to; it forwards to the brain and routes subagents elsewhere.
- **Subagent server**: a smaller model on the 16 GiB gfx900 card, over Vulkan.
- **Embeddings**: a text-embedding model, also on the 16 GiB card (optional).

---

## Build it

### 1. Rootless Podman

Everything runs as rootless Podman user services, so no step needs root at runtime.

```bash
sudo apt install podman            # or your distro's package
loginctl enable-linger "$USER"     # so user services survive logout
podman info | grep -i rootless     # confirm rootless
```

Give the container access to the GPUs with `--device=/dev/kfd --device=/dev/dri --group-add keep-groups` (shown in the run commands below). Put the image/graph store on a disk with room: the GGUFs are tens of GB each.

### 2. Get the brain model (GGUF)

The brain is **`NVIDIA-Nemotron-3.5-Bolt-74B-A9B`** (NVIDIA's base), run as the **AtomicChat abliterated `AD-IQ2_XS`** quant: a 74B hybrid Mamba/MoE that activates ~9B per token, ~29 GB on disk, which fits a 32 GB card with f16 KV.

AtomicChat publishes GGUF quants on Hugging Face: <https://huggingface.co/AtomicChat>. *(Placeholder note: I could not independently confirm the exact repo path for the Bolt-74B-A9B `AD-IQ2_XS` file by search at the time of writing. Locate the `AD-IQ2_XS` GGUF under AtomicChat's profile, or substitute any gfx906-loadable IQ2_XS GGUF of the model.)*

Download the single `*-AD-IQ2_XS.gguf` file to your models directory.

### 3. Get or build the gfx906 "furnace" binary

The brain binary is a **gfx906-specific llama.cpp fork**, `sixvolts/llamacpp-gfx906-furnace`, branch **`gfx906-perf`** (fork HEAD `9e48825`, upstream base commit `af5c58347`, roughly llama.cpp b12300+). *(Placeholder note: I could not confirm a public URL for that exact fork by search. If you can't find it, any current gfx906 HIP build of llama.cpp works, for example the images at <https://hub.docker.com/r/mixa3607/llama.cpp-gfx906>; the only hard requirement is the repack flag below.)*

Build it as a HIP binary targeting gfx906, inside a ROCm base image (the rig used `mixa3607/llama.cpp-gfx906` as the base):

```bash
HIPCXX=/opt/rocm/llvm/bin/clang++ HIP_PATH=/opt/rocm \
  cmake -S . -B build -G Ninja \
    -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build -j6 --target llama-server
```

**`GGML_CUDA_REPACK=0` is required at run time on this model.** The fork's repack/DPP GEMM path covers Q4_K/Q5_K/Q6_K/Q4_0/IQ4/IQ3_S but **not IQ2_XS/IQ2_XXS** (this quant), so with repack on the experts take the non-repacked path and pay overhead without the gain: prefill roughly halves (~160-187 tok/s). Setting `GGML_CUDA_REPACK=0` removes the path and prefill fully recovers.

### 4. Run the brain

Full launch, flags pulled from the live systemd unit with secrets and host paths abstracted to placeholders:

```bash
podman run --rm -d --name ai-brain \
  --device=/dev/kfd --device=/dev/dri --group-add keep-groups \
  --network=host \
  -e HIP_VISIBLE_DEVICES=1 \            # the gfx906 card's HIP index (rocminfo); 0 if it is your only AMD GPU
  -e HSA_OVERRIDE_GFX_VERSION=9.0.6 \   # declare the card as gfx906
  -e GGML_CUDA_REPACK=0 \               # REQUIRED on this IQ2 quant (step 3)
  -v /path/to/models:/models:ro \
  -v /path/to/llama-api-key:/run/llama-api-key:ro \
  --entrypoint=/app/llama-server \
  localhost/llama-gfx906-furnace:<your-build-tag> \
  -m /models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-Uncensored-AD-IQ2_XS.gguf \
  --load-mode none \
  --host 0.0.0.0 --port 1243 \
  --api-key-file /run/llama-api-key \
  --ctx-size 262144 \
  --n-predict 16384 \
  --parallel 1 \
  -cram 2048 \
  --n-gpu-layers 999 \
  -ctk f16 -ctv f16 \
  -ub 2048 \
  --threads 16 --threads-batch 16 \
  --no-warmup \
  --flash-attn on \
  --temp 0.6 --top-p 0.95 \
  --alias NVIDIA-Nemotron-3.5-Bolt-74B-A9B \
  --jinja \
  --reasoning-budget 2048
```

The load-bearing flags, and why each matters:

| Flag | Why it matters |
|---|---|
| `--load-mode none` | The 29 GB file would mmap into 32 GB RAM and page-fault/swap-thrash forever; this streams tensors straight to VRAM instead. |
| `-ctk f16 -ctv f16` | f16 KV cache, the big deep-context decode win (see Performance); keeps decode flat instead of collapsing. |
| `-ub 2048` | Micro-batch size tuned for gfx906 prefill throughput. |
| `--parallel 1` | One slot, so the full context belongs to a single conversation (no KV split). |
| `--ctx-size 262144` | 256 K token context. The hybrid architecture keeps a growing KV only on the attention layers, so this fits. |
| `-cram 2048` | Caps the host prompt-cache at 2 GiB; the default (8 GiB) can OOM a 32 GB box. |

Confirm it is up: `curl -s localhost:1243/health` and `curl -s -H "Authorization: Bearer $KEY" localhost:1243/props` (the latter shows the loaded `model_path`). First load off a spinning disk takes a few minutes.

### 5. The shim

Claude Code talks to a small reverse-proxy on loopback, not to the brain directly. Write your own; it needs to do four things:

- **Map requests to an upstream** and **inject the API key** on the way through, so the client holds no key. llama.cpp ignores the client's model-name field and serves whatever is loaded, so the upstream can be swapped without touching the client.
- **Route subagent calls to the subagent server** (step 6) instead of the brain, with an input-token cap sized to that card's smaller KV pool, so background subagents never evict the main conversation's cache.
- **Run the brain thinking-off** on the chat path if you want deterministic latency.
- **Log one line per request** (arrival + outcome: stage, status, bytes, elapsed), which is what the Verify and Performance sections below read from.

Bind it to loopback only. The rig's version is a ~500-line `http.server` script; anything that proxies `/v1/messages` and `/v1/chat/completions` works.

### 6. The subagent server (optional second card)

Subagents run on a smaller model on the gfx900 card over Vulkan, so the brain keeps the gfx906 card to itself.

**Build a llama.cpp Vulkan image** (RADV drives both Vega generations; the brain's ROCm build is gfx906-only and can't use the gfx900 card):

```dockerfile
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates pkg-config \
      libcurl4-openssl-dev libvulkan-dev glslc glslang-tools \
      spirv-headers spirv-tools mesa-vulkan-drivers libvulkan1 vulkan-tools
RUN git clone --depth 1 --branch b11829 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp
WORKDIR /opt/llama.cpp
RUN cmake -B build -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_CURL=ON -DCMAKE_BUILD_TYPE=Release \
 && cmake --build build -j"$(nproc)" --target llama-server llama-bench llama-cli
```

**Get the model:** an abliterated **`Qwen3.6-35B-A3B`** GGUF (the rig runs an `IQ3_XXS` "v4" quant). The abliterated family is on Hugging Face (for example <https://huggingface.co/huihui-ai>). *(Placeholder note: the exact "v4 IQ3_XXS" repo was not independently confirmed by search; match the quant by filename, or pick any abliterated Qwen3.6-35B-A3B GGUF that fits your card.)*

**Pin it to the gfx900 card by PCI address.** Render-node numbers (`renderD12x`) can shuffle across reboots, so resolve the node from the card's stable PCI address at launch and hand Vulkan only that node, so it can never see the other GPU:

```bash
#!/bin/bash
set -e
PCI=0000:19:00.0   # the gfx900 card's PCI address (lspci -D); yours will differ
rn=$(ls "/sys/bus/pci/devices/$PCI/drm/" | grep -om1 'renderD[0-9]*')
exec podman run --rm -d --name subagent \
  --network=host --group-add keep-groups \
  --device=/dev/dri/"$rn" \              # ONLY this card's render node
  -e GGML_VK_VISIBLE_DEVICES=0 \         # pick it over llvmpipe
  -e GGML_VK_ALLOW_GRAPHICS_QUEUE=1 \
  -v /path/to/models:/models:ro \
  -v /path/to/llama-api-key:/run/llama-api-key:ro \
  --entrypoint=/opt/llama.cpp/build/bin/llama-server \
  localhost/llama-vulkan:b11829 \
  -m /models/Qwen3.6-35B-A3B-abliterated-v4-IQ3_XXS.gguf \
  --host 0.0.0.0 --port 1250 \
  --api-key-file /run/llama-api-key \
  --n-gpu-layers 99 --parallel 1 --kv-unified \
  --ctx-size 131072 -ctk q8_0 -ctv q4_0 \
  --flash-attn on --no-warmup --jinja --reasoning off
```

**Embeddings (optional):** a `nomic-embed-text-v1.5` server (<https://huggingface.co/nomic-ai/nomic-embed-text-v1.5>) can share the gfx900 card; run it the same way on another port with `--embeddings`.

### 7. Point Claude Code at the shim

Point the client's API base at the shim port instead of the cloud, and use the brain's alias as the model name:

```bash
export ANTHROPIC_BASE_URL=http://localhost:1247
export ANTHROPIC_API_KEY=whatever        # the shim injects the real key upstream
# model name: NVIDIA-Nemotron-3.5-Bolt-74B-A9B  (the --alias from step 4)
```

The exact setting name depends on your client build; the point is base-URL to the shim, key is a throwaway, model name is the alias.

---

## Verify it works

Send a short orientation prompt ("look around this machine and summarise what's running") and watch the shim's request log. You should see the brain drive a normal agentic tool-loop by itself. This is a real session from the rig, just after the brain came up on `:1243`; the envelopes are real log lines (the shim logs envelopes, not message bodies):

```text
# First turn after the reload: cold warmup on the very first request
{"ev":"recv","path":"/v1/messages","clen":103948,"t":"03:09:45"}
{"ev":"done","path":"/v1/messages","stage":"ok","bytes":9185,"ms":56325,"t":"03:10:41"}   # 56 s cold

# then a run of quick tool-call turns (each ~3-6 s)

# Final turn: the brain writes the orientation summary (~129 KB output, 30 s)
{"ev":"recv","path":"/v1/messages","clen":109541,"t":"03:12:12"}
{"ev":"done","path":"/v1/messages","stage":"ok","bytes":129044,"ms":30459,"t":"03:12:43"}
```

Over that turn the brain read a couple of files, ran `curl` health checks against its local service endpoints (`:1243` / `:1250` / `:5678`), checked free RAM, listed the working directory, and then wrote the summary. The first request paid a 56 s cold warmup (the server runs `--no-warmup`); every subsequent tool round-trip through the loopback shim returned in single-digit seconds. If you see that pattern, the brain is both emitting valid tool calls and consuming their results across a multi-step task, unattended.

---

## Performance you can expect

> Method: single-slot, warm unless noted. "Probe" = idle server via raw `/completion` (`temp 0 / top_k 1`, discarded warmup first), prefill/decode read from llama.cpp's own `timings`.

### Live config (furnace binary + f16 KV)

The live profile is defined by two choices: the **gfx906 furnace binary** and the **f16 KV cache**. The table below measures them **together**, in one idle probe across depth (2026-12-21), on the exact flags the service runs: image `localhost/llama-gfx906-furnace:9e48825`, `GGML_CUDA_REPACK=0`, `-ctk f16 -ctv f16`, `--parallel 1`, `--ctx-size 262144`, `-ub 2048`, `--flash-attn on`.

| depth | prefill tok/s | decode tok/s | junction |
|---|---|---|---|
| 2 k | 391.4 | 38.18 | 60 °C |
| 40 k | 368.9 | 34.76 | 75 °C |
| 100 k | 319.1 | 34.37 | 82 °C |
| 150 k | 285.1 | 32.59 | 84 °C |

Decode holds **~33-38 tok/s all the way to 150 K** instead of collapsing to ~11 (see the baseline below); prefill eases only from ~391 to ~285 across the same range. No throttle (junction peaks 84 °C).

#### The single biggest lever: f16 KV

f16 KV cache vs `q8_0` (`-ctk/-ctv`), same model and flags, idle probe (2026-11-12, on the then-current b11833 binary):

| depth | prefill (q8 → **f16**) | decode (q8 → **f16**) | decode change |
|---|---|---|---|
| 2 k | 355.9 → **312.4** | 34.5 → **31.4** | −9% (f16 marginally slower where attention is noise) |
| 100 k | 293.6 → **293.7** | 14.8 → **32.2** | **+117% (2.2×)** |
| 150 k | 262.8 → **262.9** | 11.4 → **30.1** | **+164% (2.6×)** |

Cost: **+0.93 GB VRAM**, and **byte-identical output** to q8 at `temp 0`. These historical numbers are on the older b11833 binary, which is why their absolute decode sits below the current furnace + f16 table above.

### Why this config: the depth/KV profile

Per-op kernel-time split of decode, 2 K vs 100 K context (rocprofv3):

| Bucket | 2 k | 100 k | O(ctx)? |
|---|---|---|---|
| **Attention (flash-attn)** | 3.2% | **58.0%** (224 → 7579 ms, 33.9×) | **YES** |
| MoE experts + quant matvec | 69.9% | 27.7% | no |
| Elementwise / norm / copy | 10.6% | 5.6% | no |
| Router / top-k (F32) | 6.7% | 3.6% | no |
| Mamba scan (fixed-size state) | 5.4% | 2.9% | no |
| Activation quantize | 4.2% | 2.3% | no |

Flash-attn is the **only** term that grows with context; everything else is flat in absolute time. At depth the card is **attention/KV-bound, not expert-bound**, and the gfx906 flash-attn kernel pays a per-step q8 KV dequant cost. Running f16 KV removes that cost, which is exactly why f16 buys 2.2-2.6× decode at deep context and is marginally slower at 2 K (where attention is only 3% of the work).

### The baseline it beats (b11833 binary, q8_0 KV)

Before those two changes, the brain ran the b11833 binary with q8_0 KV. That is the baseline everything was measured against:

| ctx depth | prefill tok/s | decode tok/s |
|---|---|---|
| ~2 k | 355.9 | 34.52 |
| 36 k | ~323 | 23.6 |
| 58 k | ~307 | 19.5 |
| 100 k | 293.6 | 14.79 |
| 150 k | 262.8 | 11.40 |

Note the **decode collapse at depth (34.5 → 11.4)**. That's the problem f16 KV solved. The binary A/B (furnace vs b11833, 2026-12-07) showed **prefill par, decode +6.8-7.6%**; the whole early furnace regression turned out to be one env var: repack-ON halves prefill on this quant, and `GGML_CUDA_REPACK=0` recovers it.

---

## What I tried and dropped: Qwen3-Next-80B

For one day I trialled a **Qwen3-Next-80B-A3B IQ4_XS (42.6 GB)** brain spanning **both** cards over Vulkan, then rolled back. The bench looked competitive:

- **f16 KV / 96 K ctx:** 4 k 559.9/41.37 · 16 k 712.3/40.68 · 64 k 422.9/34.48 (prefill/decode tok/s)
- **q8_0 KV / 256 K ctx (both cards ~100% VRAM):** 4 k 541.4/40.72 · 16 k 635.3/38.69 · 64 k 328.7/30.73

But throughput wasn't the problem. Behaviour was. In live use:

- Decode sagged to ~28 tok/s at ~80 K context, deeper than any bench depth, i.e. worse exactly where real agent sessions live.
- A single file-rename task emitted 20,460 tokens of output that never reached disk: the rename was lost and zero files were modified. It looked productive and did nothing.
- It fabricated an entire "top 3 AMD ROCm projects" document, inventing repo names, star counts and install commands, all confirmed false against the GitHub API and purged afterward.
- First load into VRAM required `--load-mode none`; without it the 42.6 GB file thrashed swap on the 32 GB host and never finished loading.

It's parked. The Nemotron Bolt brain is the live model.

---

## Credits

- **NVIDIA**: the base model, **NVIDIA-Nemotron-3.5-Bolt-74B-A9B** (hybrid Mamba/MoE).
- **AtomicChat**: the **abliterated AD-IQ2_XS quant** of the Nemotron Bolt model that is the live brain.
- **sixvolts**: the **gfx906 "furnace" llama.cpp fork** (`branch gfx906-perf`) that is the live brain binary, giving gfx906 its prefill-par / decode-+7% result.
- **mixa3607 and the llama.cpp team**: the **gfx906 image/build lineage** this stack's AMD llama.cpp images descend from.
- **The llama.cpp project (ggml-org / Georgi Gerganov and contributors)**: the inference engine behind every LLM server here (brain, subagent, embeddings), including the Vulkan build `b11829`.
- **The Mesa / RADV developers**: the open Vulkan driver that lets a single process drive both Vega generations (gfx900 + gfx906), which is the only way the two-card configurations work.
- **AMD ROCm/HIP**: the compute stack for the gfx906 brain and the embedding server.
- **Alibaba's Qwen team**: the **Qwen3.6-35B-A3B** subagent base model (and the Qwen3-Next-80B base used in the parked trial).
- **nomic-ai**: **nomic-embed-text-v1.5**, the embedding model.
- **mradermacher** and **huihui-ai**: the GGUF quant and abliteration lineage used in the parked Qwen3-Next trial.
- **Podman**: the rootless container runtime the whole stack runs under.
- **Anthropic**: Claude Code, the agent harness the brain drives through the shim. The worked example runs through it.
