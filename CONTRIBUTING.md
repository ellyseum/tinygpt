# Contributing to TinyGPT

Thanks for being here. TinyGPT is meant to be **readable, hackable, and zero-dependency**. Contributions that preserve those values are very welcome.

## The three rules

1. **Zero runtime dependencies.** If you add something to `dependencies` in `package.json`, the CI will fail and the PR won't merge. `devDependencies` for tests/tooling is fine.
2. **Two-file core.** The runtime should stay as `gpt.mjs` + `index.html`. Helper scripts and tests can live alongside, but the GPT itself ships in two files.
3. **Comment the math.** If you add a new layer, optimizer step, or shader, explain *why* the math works. The whole point of TinyGPT is that someone can read it end-to-end and learn.

## Reporting bugs

Open an issue with:
- The command you ran
- The training input (size, character set)
- Node version + OS
- Browser + WebGPU support if it's a dashboard issue

## Proposing changes

For non-trivial work — new architectural blocks, optimizer changes, breaking the dashboard layout — **open an issue first** so we can talk through the approach before you spend time.

For small fixes (typos, obvious bugs, doc clarifications), just open a PR.

## Development

```bash
git clone https://github.com/ellyseum/tinygpt.git
cd tinygpt
node gpt.mjs                 # web dashboard at http://localhost:8080
node gpt.mjs --cli           # terminal mode
```

Requires Node.js 18+ (uses worker threads + ESM).

## Pull request checklist

- [ ] `node --check gpt.mjs` passes
- [ ] `node gpt.mjs --port=8088` boots and serves `/` (the CI smoke test)
- [ ] No new entries in `dependencies` (devDependencies OK with justification)
- [ ] Public behavior changes are reflected in `README.md` and `CHANGELOG.md` (under `[Unreleased]`)
- [ ] New math has comments explaining what it does and why

## License

By contributing, you agree your contributions will be released under the [MIT License](./LICENSE).
