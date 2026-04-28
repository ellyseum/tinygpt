# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-02-16

### Added
- 4-layer decoder-only transformer (~214K parameters) implemented from scratch in pure JavaScript.
- Live training dashboard served over HTTP with Server-Sent Events for loss curves, generated samples, and architecture inspection.
- Worker-thread training loop so the dashboard stays responsive.
- 18 hand-written WGSL compute shaders for WebGPU-accelerated post-training inference (matrix multiply, GELU, LayerNorm, attention scores, softmax, cross-entropy), with automatic CPU fallback.
- AdamW optimizer, full reverse-mode backpropagation including attention softmax Jacobians.
- Interactive generation UI with adjustable temperature (0.1–2.0), per-layer/per-head attention heatmaps, next-character probability bars, and PCA embedding scatter plots.
- CLI mode (`--cli`) for terminal-only training.
- Custom training corpus support: `tinygpt mytext.txt`.

[Unreleased]: https://github.com/ellyseum/tinygpt/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/ellyseum/tinygpt/releases/tag/v1.0.0
