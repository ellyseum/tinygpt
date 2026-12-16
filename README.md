# TinyGPT

[![CI](https://github.com/ellyseum/tinygpt/actions/workflows/ci.yml/badge.svg)](https://github.com/ellyseum/tinygpt/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/ellyseum/tinygpt)](./LICENSE)
[![Node.js](https://img.shields.io/badge/node-%3E%3D18-brightgreen.svg)](https://nodejs.org)
[![Runtime dependencies: 0](https://img.shields.io/badge/runtime%20deps-0-blue.svg)](#zero-dependencies)
[![Parameters](https://img.shields.io/badge/parameters-~214K-orange.svg)](#architecture)
[![WebGPU](https://img.shields.io/badge/WebGPU-inference-7c3aed.svg)](#webgpu-acceleration)

A character-level GPT transformer in pure JavaScript with no frameworks and no dependencies. It trains on any text file, streams a live loss curve and generated samples to a browser dashboard, then generates text interactively. The architecture matches GPT-2 at toy scale: multi-head causal attention, pre-norm residual blocks, GELU activations and the AdamW optimizer.

![TinyGPT Training Dashboard](screenshot.png)

---

## Table of Contents

- [Quick Start](#quick-start)
- [Usage](#usage)
- [What You Get](#what-you-get)
- [Architecture](#architecture)
- [How It Works](#how-it-works)
- [WebGPU Acceleration](#webgpu-acceleration)
- [Zero Dependencies](#zero-dependencies)
- [Files](#files)
- [Performance](#performance)
- [License](#license)

## Quick Start

```bash
git clone https://github.com/ellyseum/tinygpt.git
cd tinygpt
node gpt.mjs
```

Requires Node.js 18 or newer. Serves a live training dashboard at `http://localhost:8080`. Training takes 2–5 minutes on a modern CPU.

## Usage

```bash
node gpt.mjs                     # Train on Shakespeare, serve web dashboard
node gpt.mjs mytext.txt          # Train on your own text
node gpt.mjs --cli               # Train in terminal (no server)
node gpt.mjs --cli mytext.txt    # CLI mode with custom data
node gpt.mjs --port=3000         # Custom port for web dashboard
```

## What You Get

**Live training dashboard** with real-time updates via SSE:

- 📈 **Loss curve** that drops as the model learns
- ✨ **Generated samples** updating every 10 steps so you can watch coherence emerge
- 🧠 **Architecture panel** with tooltips explaining every hyperparameter
- 🔤 **Vocabulary display** showing the character set the model learned

**After training completes:**

- 🎛️ **Interactive prompt input** with adjustable temperature (0.1 – 2.0)
- 🔥 **Attention heatmaps** per layer and head, showing which characters attend to which
- 📊 **Next-character probability bars** visualizing the model's confidence
- 🎯 **Embedding scatter plot** (PCA) showing how characters cluster in learned space
- 🌡️ **Side-by-side final samples** at different temperatures

## Architecture

The model is a 4-layer decoder-only transformer (~214K parameters):

| Component | Size |
|-----------|------|
| Embedding dimension | 64 |
| Attention heads | 4 (16-dim each) |
| Transformer layers | 4 |
| Context window | 128 characters |
| FFN intermediate | 256 |
| Vocabulary | Dynamic (unique chars in training text) |

Each layer:

```
LayerNorm → Multi-Head Causal Attention → Residual
        → LayerNorm → FFN (GELU) → Residual
```

Training: AdamW optimizer, batch size 32, learning rate 3e-4, 1000 steps, cross-entropy loss.

This is the same architecture as GPT-2/3/4. The only difference is scale.

## How It Works

```
characters → token embeddings + position embeddings
          → 4 × transformer block
          → final LayerNorm
          → output projection
          → softmax → loss / sample
```

**Forward pass:** characters → token embeddings + position embeddings → 4 transformer blocks → logits → softmax → loss.

**Backward pass:** full reverse-mode backpropagation through every layer, including the attention softmax Jacobian.

**Generation:** autoregressive sampling with temperature scaling and a sliding context window.

Training runs in a worker thread so the dashboard stays responsive. The main thread serves the UI and streams training updates over Server-Sent Events.

The code is thoroughly commented. Every function explains what it does and why. The WGSL shaders have descriptive variable names and ELI5 explanations.

## WebGPU Acceleration

The web dashboard ships with **18 hand-written WGSL compute shaders** for GPU-accelerated inference:

- Matrix multiply, GELU, LayerNorm, attention scores, softmax, cross-entropy
- Falls back to CPU automatically if WebGPU isn't available
- Training always runs on CPU (worker thread); GPU is used for post-training generation

## Zero Dependencies

This is a load-bearing claim. The runtime ships in two files (`gpt.mjs` + `index.html`) and pulls **nothing** at install time:

```bash
$ npm ls --omit=dev
tinygpt@1.0.0
└── (empty)
```

CI enforces this on every push — if `dependencies` becomes non-empty, the build fails.

`package.json` declares no `dependencies` and no `devDependencies`; cloning the repository gives you nothing but the two files.

## Files

| File | What |
|------|------|
| `gpt.mjs` | Node.js entry point — training loop, HTTP server, SSE, worker thread, CLI mode |
| `index.html` | Web dashboard — loss chart, visualizations, WebGPU shaders, interactive generation |
| `package.json` | Package metadata; `bin` points at `gpt.mjs`, `dependencies` stays empty |
| `.github/workflows/ci.yml` | Syntax check on Node 18/20/22, zero-dependency check, server smoke test, actionlint |
| `CHANGELOG.md` | Release notes |
| `screenshot.png` | Dashboard screenshot used above |

## Performance

| Mode | Hardware | Approximate time |
|---|---|---|
| Training (1000 steps) | Modern CPU (8-core) | 2–5 min |
| Inference (CPU) | Modern CPU | ~50ms / token |
| Inference (WebGPU) | Modern discrete GPU | ~5ms / token |

The CPU↔GPU gap grows with vocabulary size and context length. For a ~214K-param model with a 128-char window, the GPU win is real but not dramatic — the point of WebGPU here is to demonstrate that the same forward pass is implementable in WGSL, not to chase records.

## License

[MIT](./LICENSE) © 2026 Jocelyn Ellyse / Ellyseum

---

By [Ellyseum](https://github.com/ellyseum). This repository does not accept outside contributions; issues are welcome.
