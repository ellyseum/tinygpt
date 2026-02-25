# TinyGPT

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Node.js](https://img.shields.io/badge/Node.js-18%2B-green.svg)](https://nodejs.org)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero-blue.svg)](#)
[![Parameters](https://img.shields.io/badge/Parameters-~214K-orange.svg)](#architecture)

A complete GPT transformer built from scratch in pure JavaScript. No frameworks, no libraries, no dependencies. Just math.

Train it on any text, watch it learn character by character in a live dashboard, then generate text interactively. The architecture is identical to GPT-2/3/4 at toy scale: multi-head causal attention, pre-norm residual blocks, GELU activations, AdamW optimizer. Everything a real transformer does, visible and hackable.

![TinyGPT Training Dashboard](screenshot.png)

## Quick Start

```bash
npx tinygpt
```

Opens a live training dashboard at `http://localhost:8080`. Training takes 2-5 minutes on a modern CPU.

## Usage

```bash
npx tinygpt                     # Train on Shakespeare, open web dashboard
npx tinygpt mytext.txt          # Train on your own text
npx tinygpt --cli               # Train in terminal (no server)
npx tinygpt --cli mytext.txt    # CLI mode with custom data
npx tinygpt --port=3000         # Custom port for web dashboard
```

## What You Get

**Live training dashboard** with real-time updates via SSE:

- **Loss curve** that drops as the model learns
- **Generated samples** updating every 10 steps so you can watch coherence emerge
- **Architecture panel** with tooltips explaining every hyperparameter
- **Vocabulary display** showing the character set the model learned

**After training completes:**

- **Interactive prompt input** with adjustable temperature (0.1 - 2.0)
- **Attention heatmaps** per layer and head, showing which characters attend to which
- **Next-character probability bars** visualizing the model's confidence
- **Embedding scatter plot** (PCA) showing how characters cluster in learned space
- **Side-by-side final samples** at different temperatures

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

Each layer: LayerNorm -> Multi-Head Causal Attention -> Residual -> LayerNorm -> FFN (GELU) -> Residual

Training: AdamW optimizer, batch size 32, learning rate 3e-4, 1000 steps, cross-entropy loss.

This is the same architecture as GPT-2/3/4. The only difference is scale.

## WebGPU Acceleration

The web dashboard includes 18 hand-written WGSL compute shaders for GPU-accelerated inference:

- Matrix multiply, GELU, LayerNorm, attention scores, softmax, cross-entropy
- Falls back to CPU automatically if WebGPU isn't available
- Training always runs on CPU (worker thread); GPU used for post-training generation

## How It Works

Training runs in a worker thread so the dashboard stays responsive. The main thread serves the UI and streams training updates via Server-Sent Events.

**Forward pass**: Characters -> token embeddings + position embeddings -> 4 transformer blocks -> logits -> softmax -> loss

**Backward pass**: Full reverse-mode backpropagation through every layer, including attention softmax Jacobians.

**Generation**: Autoregressive sampling with temperature scaling and sliding context window.

The code is thoroughly commented. Every function explains what it does and why. The WGSL shaders have descriptive variable names and ELI5 explanations.

## Files

| File | What |
|------|------|
| `gpt.mjs` | Node.js entry point. Training loop, HTTP server, SSE, worker thread, CLI mode. |
| `index.html` | Web dashboard. Loss chart, visualizations, WebGPU shaders, interactive generation. |

Two files. That's it.

## Building from Source

There's no build step. It's vanilla JavaScript.

```bash
git clone https://github.com/ellyseum/tinygpt.git
cd tinygpt
node gpt.mjs
```

Requires Node.js 18+ (uses worker threads, ESM).

## License

MIT
