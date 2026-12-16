#!/usr/bin/env node
// ============================================================
// TinyGPT — A transformer language model in pure JavaScript
// Zero dependencies. Just math. Watch it learn in real time.
//
// Usage:
//   node gpt.mjs                    → train on Shakespeare, serve web UI
//   node gpt.mjs data.txt           → train on your own text
//   node gpt.mjs --cli              → train in terminal (no server)
//   node gpt.mjs --cli data.txt     → CLI mode with custom data
//   node gpt.mjs --port=3000        → custom port for web UI
//
// Architecture:
//   Main thread  → HTTP server + SSE streaming
//   Worker thread → training loop (CPU-intensive, doesn't block server)
// ============================================================

import { isMainThread, Worker, parentPort, workerData } from 'node:worker_threads';
import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

// ============================================================
// Parse CLI args
// ============================================================
const args = process.argv.slice(2);
const cliMode = args.includes('--cli');
const portArg = args.find(a => a.startsWith('--port='));
const PORT = portArg ? parseInt(portArg.split('=')[1]) : 8080;
const dataFile = args.find(a => !a.startsWith('--'));

// ============================================================
// HYPERPARAMETERS
// ============================================================
const EMBED_DIM   = 64;
const NUM_HEADS   = 4;
const NUM_LAYERS  = 4;
const CONTEXT_LEN = 128;
const BATCH_SIZE  = 32;
const LEARN_RATE  = 3e-4;
const TRAIN_STEPS = 1000;
const HEAD_DIM    = EMBED_DIM / NUM_HEADS;

// ============================================================
// TRAINING DATA
// ============================================================
const DEFAULT_TEXT = `To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles,
And by opposing end them. To die, to sleep;
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream. Ay, there's the rub;
For in that sleep of death what dreams may come,
When we have shuffled off this mortal coil,
Must give us pause. There's the respect
That makes calamity of so long life;
For who would bear the whips and scorns of time,
The oppressor's wrong, the proud man's contumely,
The pangs of despised love, the law's delay,
The insolence of office and the spurns
That patient merit of the unworthy takes,
When he himself might his quietus make
With a bare bodkin? Who would fardels bear,
To grunt and groan under a weary life,
But that the dread of something after death,
The undiscover'd country from whose bourn
No traveller returns, puzzles the will
And makes us rather bear those ills we have
Than fly to others that we know not of?
Thus conscience does make cowards of us all;
And thus the native hue of resolution
Is sicklied o'er with the pale cast of thought,
And enterprises of great pith and moment
With this regard their currents turn awry,
And lose the name of action.`;

let text;
if (dataFile) {
  try { text = readFileSync(dataFile, 'utf8'); }
  catch (e) { console.error(`Could not read ${dataFile}: ${e.message}`); process.exit(2); }
} else {
  text = DEFAULT_TEXT;
}

const chars = [...new Set(text)].sort();
const VOCAB_SIZE = chars.length;
const charToId = Object.fromEntries(chars.map((c, i) => [c, i]));
const idToChar = Object.fromEntries(chars.map((c, i) => [i, c]));
const data = [...text].map(c => charToId[c]);

const config = {
  vocabSize: VOCAB_SIZE, dataLen: data.length, contextLen: CONTEXT_LEN,
  embedDim: EMBED_DIM, numHeads: NUM_HEADS, numLayers: NUM_LAYERS,
  batchSize: BATCH_SIZE, learnRate: LEARN_RATE, trainSteps: TRAIN_STEPS,
  chars: chars.map(c => c === '\n' ? '\\n' : c).join(''),
  dataFile: dataFile || '(built-in Shakespeare)',
};

// ============================================================
// TENSOR OPS — the entire "framework", written by hand
// No PyTorch, no TensorFlow, no numpy. Just Float32Arrays and math.
// ============================================================

// ─── Random Number Generation (Box-Muller transform) ─────────
// Converts two uniform random numbers from Math.random() (range 0-1)
// into one normally-distributed random number (bell curve, mean=0, std=1).
// Neural network weights need Gaussian initialization — if all weights
// start at zero, every neuron computes the same thing and symmetry
// never breaks. Random init gives each neuron a unique "personality."
function randn() {
  const u1 = Math.random(), u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// ─── Xavier/Glorot Initialization ────────────────────────────
// Creates a random matrix scaled by sqrt(2 / (fan_in + fan_out)).
// This specific scaling keeps the variance of activations roughly
// constant across layers during both forward and backward passes.
// Too large → activations explode exponentially through layers.
// Too small → signal vanishes to zero and learning stalls.
// Returns { data: weights, grad: gradient buffer } — both Float32Array.
function randMatrix(rows, cols) {
  const scale = Math.sqrt(2 / (rows + cols));
  const m = new Float32Array(rows * cols);
  for (let i = 0; i < m.length; i++) m[i] = randn() * scale;
  return { data: m, rows, cols, grad: new Float32Array(rows * cols) };
}

function zeros(n) { return { data: new Float32Array(n), size: n, grad: new Float32Array(n) }; }
function onesVec(n) { const v = zeros(n); v.data.fill(1); return v; }

// ─── Softmax — convert raw scores to probabilities ───────────
// softmax(x_i) = exp(x_i - max) / sum(exp(x_j - max))
//
// Why subtract max? Without it, exp(500) = Infinity → NaN everywhere.
// Subtracting max makes the largest value exp(0)=1, all others < 1.
// Mathematically equivalent: exp(a-c)/sum(exp(b-c)) = exp(a)/sum(exp(b))
// because the constant exp(-c) cancels in numerator and denominator.
function softmax(out, input, n) {
  let max = -Infinity;
  for (let i = 0; i < n; i++) if (input[i] > max) max = input[i];
  let sum = 0;
  for (let i = 0; i < n; i++) { out[i] = Math.exp(input[i] - max); sum += out[i]; }
  for (let i = 0; i < n; i++) out[i] /= sum;
}

// ─── GELU Activation (Gaussian Error Linear Unit) ────────────
// The activation function used in GPT-2/3/4, BERT, and most modern
// transformers. Unlike ReLU (which hard-clips negatives to 0), GELU
// is smooth — slightly negative inputs get slightly negative outputs.
//
// GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715x³)))
//
// Why not ReLU? ReLU has a "dead zone" where gradient = 0 for all
// negative inputs. Once a neuron's output goes negative, it can never
// recover. GELU avoids this — gradients always flow, even for negative values.
function gelu(x) {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}

// ─── GELU Derivative (for backpropagation) ───────────────────
// During the backward pass, the chain rule requires the derivative
// of every operation. This is dGELU/dx, derived mechanically via
// the product rule and chain rule on the GELU formula above.
// The math is ugly but the computation is cheap — just recompute
// the tanh from the forward pass and apply the derivative formula.
function geluGrad(x) {
  const c = Math.sqrt(2 / Math.PI);
  const t = Math.tanh(c * (x + 0.044715 * x * x * x));
  return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * c * (1 + 3 * 0.044715 * x * x);
}

// ─── Layer Normalization ─────────────────────────────────────
// Normalizes a vector to mean=0, variance=1, then applies learned
// scale (gamma) and shift (beta) parameters.
//
// output[i] = gamma[i] * (input[i] - mean) / sqrt(variance + ε) + beta[i]
//
// Why normalize? As data flows through many layers, values can drift
// to very large or very small numbers, making learning unstable.
// LayerNorm recenters the data at every layer. The learned gamma/beta
// let the model undo the normalization where it would hurt.
//
// ε = 1e-5 prevents division by zero when variance is near zero.
function layerNorm(out, input, gamma, beta, n) {
  let mean = 0;
  for (let i = 0; i < n; i++) mean += input[i];
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i++) variance += (input[i] - mean) ** 2;
  const std = Math.sqrt(variance / n + 1e-5);
  for (let i = 0; i < n; i++)
    out[i] = gamma.data[i] * ((input[i] - mean) / std) + beta.data[i];
  return { mean, std };
}

// ============================================================
// MODEL — all the learnable parameters
// ============================================================
// Every number below gets randomly initialized, then adjusted
// during training. The model "learns" by finding the right values
// for these ~214,000 numbers.

// Token embeddings: VOCAB_SIZE × EMBED_DIM matrix.
// Each of the 43 characters gets its own 64-dimensional vector.
// Characters that appear in similar contexts (e.g., vowels) will
// end up with similar vectors after training.
const tokenEmbed = randMatrix(VOCAB_SIZE, EMBED_DIM);

// Position embeddings: CONTEXT_LEN × EMBED_DIM matrix.
// Each position (0-127) gets a unique 64-dim vector so the model
// can tell "ab" from "ba" — without this, it sees an unordered bag.
const posEmbed = randMatrix(CONTEXT_LEN, EMBED_DIM);

// Build 4 identical transformer layers, each with 16 parameter tensors:
//   ln1/ln2: LayerNorm scale (gamma, init=1) and shift (beta, init=0)
//   Wq/bq, Wk/bk, Wv/bv: Query, Key, Value projection matrices + biases
//   Wo/bo: Output projection (recombines multi-head attention results)
//   Wf1/bf1: FFN up-projection (64 → 256 dims — expand to richer space)
//   Wf2/bf2: FFN down-projection (256 → 64 dims — compress back)
const layers = [];
for (let l = 0; l < NUM_LAYERS; l++) {
  layers.push({
    ln1_gamma: onesVec(EMBED_DIM), ln1_beta: zeros(EMBED_DIM),
    ln2_gamma: onesVec(EMBED_DIM), ln2_beta: zeros(EMBED_DIM),
    Wq: randMatrix(EMBED_DIM, EMBED_DIM), bq: zeros(EMBED_DIM),
    Wk: randMatrix(EMBED_DIM, EMBED_DIM), bk: zeros(EMBED_DIM),
    Wv: randMatrix(EMBED_DIM, EMBED_DIM), bv: zeros(EMBED_DIM),
    Wo: randMatrix(EMBED_DIM, EMBED_DIM), bo: zeros(EMBED_DIM),
    Wf1: randMatrix(EMBED_DIM, EMBED_DIM * 4), bf1: zeros(EMBED_DIM * 4),
    Wf2: randMatrix(EMBED_DIM * 4, EMBED_DIM), bf2: zeros(EMBED_DIM),
  });
}

// Language model head: projects 64-dim embeddings to 43-dim vocabulary scores.
// The output is one score (logit) per character — higher = more likely.
const lmHead = randMatrix(EMBED_DIM, VOCAB_SIZE);

// Final LayerNorm applied after the last transformer layer
const lnf_gamma = onesVec(EMBED_DIM);
const lnf_beta = zeros(EMBED_DIM);

// Collect all parameter tensors into a flat list for the optimizer.
// This lets AdamW iterate over every single learnable number in one loop.
function getParams() {
  const params = [tokenEmbed, posEmbed, lmHead, lnf_gamma, lnf_beta];
  for (const l of layers)
    params.push(l.ln1_gamma, l.ln1_beta, l.ln2_gamma, l.ln2_beta,
      l.Wq, l.Wk, l.Wv, l.Wo, l.bq, l.bk, l.bv, l.bo,
      l.Wf1, l.bf1, l.Wf2, l.bf2);
  return params;
}

const paramCount = getParams().reduce((sum, p) => sum + p.data.length, 0);
config.paramCount = paramCount;

// ============================================================
// FORWARD PASS — run input through the model to get predictions
// ============================================================
// Characters go in, probability scores (logits) come out.
// The "cache" stores intermediate values needed by the backward pass
// to compute gradients — we can't backpropagate without knowing
// what happened during the forward pass.

function forward(inputIds, seqLen) {
  const cache = { inputIds, seqLen, layerCaches: [] };

  // ─── Step 1: Embedding ───
  // Look up each character's learned 64-dim vector and add its position vector.
  // output[t] = tokenEmbed[char_id] + posEmbed[position]
  // This encodes both WHAT the character is and WHERE it appears.
  const x = new Float32Array(seqLen * EMBED_DIM);
  for (let t = 0; t < seqLen; t++)
    for (let d = 0; d < EMBED_DIM; d++)
      x[t * EMBED_DIM + d] = tokenEmbed.data[inputIds[t] * EMBED_DIM + d] + posEmbed.data[t * EMBED_DIM + d];
  cache.embedOut = new Float32Array(x);
  let current = x;

  // ─── Step 2: Pass through 4 transformer layers ───
  // Each layer: LayerNorm → Multi-Head Attention → Residual → LayerNorm → FFN → Residual
  for (let l = 0; l < NUM_LAYERS; l++) {
    const layer = layers[l];
    const lc = {};

    // Pre-attention LayerNorm: normalize each token to mean=0, var=1
    const normed1 = new Float32Array(seqLen * EMBED_DIM);
    lc.ln1Stats = [];
    for (let t = 0; t < seqLen; t++) {
      const off = t * EMBED_DIM;
      lc.ln1Stats[t] = layerNorm(normed1.subarray(off, off + EMBED_DIM),
        current.subarray(off, off + EMBED_DIM), layer.ln1_gamma, layer.ln1_beta, EMBED_DIM);
    }
    lc.preNorm1 = new Float32Array(current);
    lc.normed1 = new Float32Array(normed1);

    // ─── Q/K/V Projections ───
    // Three parallel matrix multiplications transform the normalized input into:
    //   Q (Query): "what am I looking for?" — each token's search vector
    //   K (Key):   "what do I contain?" — each token's label for being found
    //   V (Value): "what information do I provide?" — the actual content to blend
    // Q = normed1 @ Wq + bq, K = normed1 @ Wk + bk, V = normed1 @ Wv + bv
    const Q = new Float32Array(seqLen * EMBED_DIM);
    const K = new Float32Array(seqLen * EMBED_DIM);
    const V = new Float32Array(seqLen * EMBED_DIM);
    for (let t = 0; t < seqLen; t++) {
      const off = t * EMBED_DIM;
      for (let d = 0; d < EMBED_DIM; d++) {
        let sq = 0, sk = 0, sv = 0;
        for (let k = 0; k < EMBED_DIM; k++) {
          const inp = normed1[off + k];
          sq += inp * layer.Wq.data[k * EMBED_DIM + d];
          sk += inp * layer.Wk.data[k * EMBED_DIM + d];
          sv += inp * layer.Wv.data[k * EMBED_DIM + d];
        }
        Q[off + d] = sq + layer.bq.data[d];
        K[off + d] = sk + layer.bk.data[d];
        V[off + d] = sv + layer.bv.data[d];
      }
    }
    lc.Q = Q; lc.K = K; lc.V = V;

    // ─── Multi-Head Self-Attention ───
    // The 64-dim embedding is split into 4 heads of 16 dims each.
    // Each head independently computes attention (they learn different patterns).
    //
    // For each head, for each token position t:
    //   1. Dot product Q[t] · K[s] for all past positions s ≤ t
    //   2. Scale by 1/sqrt(head_dim=16) to prevent softmax saturation
    //   3. Causal mask: future positions (s > t) get -Infinity
    //   4. Softmax → attention weights (probabilities summing to 1)
    //   5. Weighted sum of V vectors → this head's output for position t
    const attnOut = new Float32Array(seqLen * EMBED_DIM);
    lc.attnWeights = new Float32Array(NUM_HEADS * seqLen * seqLen);
    for (let h = 0; h < NUM_HEADS; h++) {
      const hOff = h * HEAD_DIM;
      for (let t = 0; t < seqLen; t++) {
        // Compute attention scores: how relevant is each past token?
        const scores = new Float32Array(seqLen);
        for (let s = 0; s <= t; s++) {
          let dot = 0;
          for (let d = 0; d < HEAD_DIM; d++)
            dot += Q[t * EMBED_DIM + hOff + d] * K[s * EMBED_DIM + hOff + d];
          scores[s] = dot / Math.sqrt(HEAD_DIM);
        }
        // Causal mask: can't attend to future (this makes GPT autoregressive)
        for (let s = t + 1; s < seqLen; s++) scores[s] = -Infinity;

        // Softmax → attention weights (0 to 1, sum to 1)
        const weights = new Float32Array(seqLen);
        softmax(weights, scores, seqLen);
        for (let s = 0; s < seqLen; s++)
          lc.attnWeights[(h * seqLen + t) * seqLen + s] = weights[s];

        // Weighted sum of Value vectors
        for (let d = 0; d < HEAD_DIM; d++) {
          let sum = 0;
          for (let s = 0; s <= t; s++)
            sum += weights[s] * V[s * EMBED_DIM + hOff + d];
          attnOut[t * EMBED_DIM + hOff + d] = sum;
        }
      }
    }

    // Output projection: recombine 4 heads back into one 64-dim vector
    // projected = attnOut @ Wo + bo
    const projected = new Float32Array(seqLen * EMBED_DIM);
    for (let t = 0; t < seqLen; t++) {
      const off = t * EMBED_DIM;
      for (let d = 0; d < EMBED_DIM; d++) {
        let sum = 0;
        for (let k = 0; k < EMBED_DIM; k++)
          sum += attnOut[off + k] * layer.Wo.data[k * EMBED_DIM + d];
        projected[off + d] = sum + layer.bo.data[d];
      }
    }
    lc.attnOut = attnOut; lc.projected = projected;

    // ─── Residual connection #1 ───
    // Add attention output to original input (skip connection).
    // Information can flow directly from input to output without corruption.
    const afterAttn = new Float32Array(seqLen * EMBED_DIM);
    for (let i = 0; i < afterAttn.length; i++) afterAttn[i] = current[i] + projected[i];
    lc.afterAttn = new Float32Array(afterAttn);

    // Pre-FFN LayerNorm
    const normed2 = new Float32Array(seqLen * EMBED_DIM);
    lc.ln2Stats = [];
    for (let t = 0; t < seqLen; t++) {
      const off = t * EMBED_DIM;
      lc.ln2Stats[t] = layerNorm(normed2.subarray(off, off + EMBED_DIM),
        afterAttn.subarray(off, off + EMBED_DIM), layer.ln2_gamma, layer.ln2_beta, EMBED_DIM);
    }
    lc.normed2 = new Float32Array(normed2);

    // ─── Feed-Forward Network (FFN) ───
    // Two linear layers with GELU activation between them:
    //   Up-project:   64 → 256 dims (expand to richer representation)
    //   GELU:         non-linear activation (without this, stacked linear
    //                 layers collapse to a single linear transform)
    //   Down-project: 256 → 64 dims (compress back to embedding size)
    //
    // Think of attention as "gather relevant context" and FFN as
    // "process what I gathered" — each position independently.
    const FFN_DIM = EMBED_DIM * 4;
    const hidden = new Float32Array(seqLen * FFN_DIM);
    const hiddenAct = new Float32Array(seqLen * FFN_DIM);
    for (let t = 0; t < seqLen; t++) {
      for (let d = 0; d < FFN_DIM; d++) {
        let sum = 0;
        for (let k = 0; k < EMBED_DIM; k++)
          sum += normed2[t * EMBED_DIM + k] * layer.Wf1.data[k * FFN_DIM + d];
        hidden[t * FFN_DIM + d] = sum + layer.bf1.data[d];
        hiddenAct[t * FFN_DIM + d] = gelu(hidden[t * FFN_DIM + d]);
      }
    }
    lc.ffnHidden = hidden; lc.ffnAct = hiddenAct;

    // FFN down-projection: 256 → 64
    const ffnOut = new Float32Array(seqLen * EMBED_DIM);
    for (let t = 0; t < seqLen; t++) {
      for (let d = 0; d < EMBED_DIM; d++) {
        let sum = 0;
        for (let k = 0; k < FFN_DIM; k++)
          sum += hiddenAct[t * FFN_DIM + k] * layer.Wf2.data[k * EMBED_DIM + d];
        ffnOut[t * EMBED_DIM + d] = sum + layer.bf2.data[d];
      }
    }
    lc.ffnOut = ffnOut;

    // ─── Residual connection #2 ───
    const output = new Float32Array(seqLen * EMBED_DIM);
    for (let i = 0; i < output.length; i++) output[i] = afterAttn[i] + ffnOut[i];
    cache.layerCaches.push(lc);
    current = output;
  }

  // ─── Final LayerNorm + Output Projection ───
  // After all 4 layers: normalize, then project from 64-dim embedding
  // space to 43-dim vocabulary space. Each output is a "logit" (raw score)
  // for one character — the model's prediction for what comes next.
  const finalNormed = new Float32Array(seqLen * EMBED_DIM);
  cache.lnfStats = [];
  for (let t = 0; t < seqLen; t++) {
    const off = t * EMBED_DIM;
    cache.lnfStats[t] = layerNorm(finalNormed.subarray(off, off + EMBED_DIM),
      current.subarray(off, off + EMBED_DIM), lnf_gamma, lnf_beta, EMBED_DIM);
  }
  cache.preFinalNorm = current;
  cache.finalNormed = finalNormed;

  // logits = finalNormed @ lmHead — one score per character in the vocabulary
  const logits = new Float32Array(seqLen * VOCAB_SIZE);
  for (let t = 0; t < seqLen; t++)
    for (let v = 0; v < VOCAB_SIZE; v++) {
      let sum = 0;
      for (let d = 0; d < EMBED_DIM; d++)
        sum += finalNormed[t * EMBED_DIM + d] * lmHead.data[d * VOCAB_SIZE + v];
      logits[t * VOCAB_SIZE + v] = sum;
    }
  cache.logits = logits;
  return { logits, cache };
}

// ============================================================
// LOSS — Cross-Entropy
// ============================================================
//
// Cross-entropy measures how surprised the model is by the correct answer.
// For each position in the sequence:
//   1. Convert raw logits to probabilities via softmax
//   2. Look up the probability assigned to the CORRECT next character
//   3. Take -log(that probability)
//
// If the model is confident and correct (prob ≈ 1.0): -log(1.0) = 0 (no loss)
// If the model is wrong or unsure (prob ≈ 0.01): -log(0.01) = 4.6 (high loss)
//
// Perfect loss for random guessing with 43 chars: -log(1/43) ≈ 3.76
// A trained model should get well below this — meaning it predicts better than chance.
// The Math.max(..., 1e-10) prevents log(0) = -Infinity from blowing up training.

function crossEntropyLoss(logits, targets, seqLen) {
  let totalLoss = 0;
  const probs = new Float32Array(seqLen * VOCAB_SIZE);
  for (let t = 0; t < seqLen; t++) {
    const off = t * VOCAB_SIZE;
    softmax(probs.subarray(off, off + VOCAB_SIZE), logits.subarray(off, off + VOCAB_SIZE), VOCAB_SIZE);
    totalLoss -= Math.log(Math.max(probs[off + targets[t]], 1e-10));
  }
  return { loss: totalLoss / seqLen, probs };
}

// ============================================================
// BACKWARD PASS — Backpropagation through the entire transformer
// ============================================================
//
// Backpropagation computes ∂Loss/∂weight for EVERY weight in the network.
// The chain rule says: if z = f(g(x)), then dz/dx = dz/dg · dg/dx.
// We just unroll this through every operation in the forward pass, backwards.
//
// Every variable named "d<Something>" is the gradient of the loss with respect
// to that quantity. For example, dLogits[i] = ∂Loss/∂logits[i].
//
// The backward pass is exactly the forward pass in reverse:
//   dLogits → dFinalNormed → dLayers (for each layer backwards):
//     dFFN → dAttention → dQ,dK,dV → dLayerNorm → dInput
//   → dEmbeddings
//
// At each step we compute TWO things:
//   1. The gradient w.r.t. the input (to pass to the previous layer)
//   2. The gradient w.r.t. the weights (to update them in the optimizer)

function backward(cache, targets, probs) {
  const { seqLen, layerCaches } = cache;

  // Zero all gradients before accumulating new ones
  for (const p of getParams()) p.grad.fill(0);

  // ─── Step 1: Gradient of cross-entropy loss w.r.t. logits ───
  // This is the derivative of -log(softmax(logits)) which simplifies to:
  //   dLogits[v] = probs[v]            for all v
  //   dLogits[target] -= 1             for the correct answer
  // Divided by seqLen because we averaged the loss over positions.
  // This elegant formula is one reason cross-entropy + softmax are so popular.
  const dLogits = new Float32Array(seqLen * VOCAB_SIZE);
  for (let t = 0; t < seqLen; t++) {
    for (let v = 0; v < VOCAB_SIZE; v++)
      dLogits[t * VOCAB_SIZE + v] = probs[t * VOCAB_SIZE + v] / seqLen;
    dLogits[t * VOCAB_SIZE + targets[t]] -= 1.0 / seqLen;
  }

  // ─── Step 2: Gradient through lmHead projection ─────────────
  // Forward was: logits = finalNormed @ lmHead
  // Backward: dFinalNormed = dLogits @ lmHead^T
  //           dLmHead += finalNormed^T @ dLogits
  const dFinalNormed = new Float32Array(seqLen * EMBED_DIM);
  for (let t = 0; t < seqLen; t++)
    for (let d = 0; d < EMBED_DIM; d++) {
      let sum = 0;
      for (let v = 0; v < VOCAB_SIZE; v++) {
        sum += dLogits[t * VOCAB_SIZE + v] * lmHead.data[d * VOCAB_SIZE + v];
        lmHead.grad[d * VOCAB_SIZE + v] += cache.finalNormed[t * EMBED_DIM + d] * dLogits[t * VOCAB_SIZE + v];
      }
      dFinalNormed[t * EMBED_DIM + d] = sum;
    }

  // ─── Step 3: Gradient through final LayerNorm ────────────────
  // LayerNorm backward: scale by gamma, divide by std (simplified version)
  // Also accumulates gradients for gamma and beta parameters.
  let dCurrent = new Float32Array(seqLen * EMBED_DIM);
  for (let t = 0; t < seqLen; t++) {
    const off = t * EMBED_DIM;
    const { mean, std } = cache.lnfStats[t];
    for (let d = 0; d < EMBED_DIM; d++) {
      lnf_gamma.grad[d] += dFinalNormed[off + d] * ((cache.preFinalNorm[off + d] - mean) / std);
      lnf_beta.grad[d] += dFinalNormed[off + d];
      dCurrent[off + d] = dFinalNormed[off + d] * lnf_gamma.data[d] / std;
    }
  }

  // ─── Step 4: Backward through each transformer layer (in reverse) ───
  // We process layers 3→2→1→0, the exact reverse of the forward pass.
  // Each layer's backward mirrors its forward structure:
  //   residual split → FFN backward → LayerNorm backward →
  //   residual split → attention backward → LayerNorm backward → output
  for (let l = NUM_LAYERS - 1; l >= 0; l--) {
    const layer = layers[l];
    const lc = layerCaches[l];
    const FFN_DIM = EMBED_DIM * 4;

    // ─── Residual connection #2 backward ─────────────────────
    // Forward: output = afterAttn + ffnOut
    // Backward: gradient flows EQUALLY to both branches (addition rule)
    const dAfterAttn = new Float32Array(dCurrent);
    const dFfnOut = new Float32Array(dCurrent);

    // ─── FFN down-projection backward ────────────────────────
    // Forward: ffnOut = hiddenAct @ Wf2 + bf2
    // Backward: dHiddenAct = dFfnOut @ Wf2^T, dWf2 += hiddenAct^T @ dFfnOut
    const dHiddenAct = new Float32Array(seqLen * FFN_DIM);
    for (let t = 0; t < seqLen; t++)
      for (let d = 0; d < EMBED_DIM; d++) {
        layer.bf2.grad[d] += dFfnOut[t * EMBED_DIM + d];
        for (let k = 0; k < FFN_DIM; k++) {
          dHiddenAct[t * FFN_DIM + k] += dFfnOut[t * EMBED_DIM + d] * layer.Wf2.data[k * EMBED_DIM + d];
          layer.Wf2.grad[k * EMBED_DIM + d] += lc.ffnAct[t * FFN_DIM + k] * dFfnOut[t * EMBED_DIM + d];
        }
      }

    // ─── GELU backward ──────────────────────────────────────
    // Chain rule: dHidden = dHiddenAct * gelu'(pre-activation)
    // We saved the pre-activation values (ffnHidden) during forward for this.
    const dHidden = new Float32Array(seqLen * FFN_DIM);
    for (let i = 0; i < dHidden.length; i++) dHidden[i] = dHiddenAct[i] * geluGrad(lc.ffnHidden[i]);

    // ─── FFN up-projection backward ─────────────────────────
    // Forward: hidden = normed2 @ Wf1 + bf1
    const dNormed2 = new Float32Array(seqLen * EMBED_DIM);
    for (let t = 0; t < seqLen; t++)
      for (let d = 0; d < FFN_DIM; d++) {
        layer.bf1.grad[d] += dHidden[t * FFN_DIM + d];
        for (let k = 0; k < EMBED_DIM; k++) {
          dNormed2[t * EMBED_DIM + k] += dHidden[t * FFN_DIM + d] * layer.Wf1.data[k * FFN_DIM + d];
          layer.Wf1.grad[k * FFN_DIM + d] += lc.normed2[t * EMBED_DIM + k] * dHidden[t * FFN_DIM + d];
        }
      }

    // ─── Pre-FFN LayerNorm backward ─────────────────────────
    for (let t = 0; t < seqLen; t++) {
      const off = t * EMBED_DIM;
      const { mean, std } = lc.ln2Stats[t];
      for (let d = 0; d < EMBED_DIM; d++) {
        dAfterAttn[off + d] += dNormed2[off + d] * layer.ln2_gamma.data[d] / std;
        layer.ln2_gamma.grad[d] += dNormed2[off + d] * ((lc.afterAttn[off + d] - mean) / std);
        layer.ln2_beta.grad[d] += dNormed2[off + d];
      }
    }

    // ─── Residual connection #1 backward ─────────────────────
    // Forward: afterAttn = prevOutput + projected
    // Backward: gradient flows equally to both branches
    const dPrevOutput = new Float32Array(dAfterAttn);
    const dProjected = new Float32Array(dAfterAttn);

    // ─── Output projection backward ─────────────────────────
    // Forward: projected = attnOut @ Wo + bo
    const dAttnOut = new Float32Array(seqLen * EMBED_DIM);
    for (let t = 0; t < seqLen; t++) {
      const off = t * EMBED_DIM;
      for (let d = 0; d < EMBED_DIM; d++) {
        layer.bo.grad[d] += dProjected[off + d];
        for (let k = 0; k < EMBED_DIM; k++) {
          dAttnOut[off + k] += dProjected[off + d] * layer.Wo.data[k * EMBED_DIM + d];
          layer.Wo.grad[k * EMBED_DIM + d] += lc.attnOut[off + k] * dProjected[off + d];
        }
      }
    }

    // ─── Multi-head attention backward ───────────────────────
    // This is the hardest part. We need to backprop through:
    //   1. Weighted sum of values: attnOut = weights @ V
    //   2. Softmax: weights = softmax(scores)
    //   3. Dot product: scores = Q · K^T / sqrt(head_dim)
    //
    // Softmax backward is tricky: dScore_i = weight_i * (dWeight_i - sum(weight_j * dWeight_j))
    // This accounts for the fact that softmax outputs are coupled (they sum to 1).
    const dQ = new Float32Array(seqLen * EMBED_DIM);
    const dK = new Float32Array(seqLen * EMBED_DIM);
    const dV = new Float32Array(seqLen * EMBED_DIM);
    for (let h = 0; h < NUM_HEADS; h++) {
      const hOff = h * HEAD_DIM;
      for (let t = 0; t < seqLen; t++) {
        // Backward through weighted sum: attnOut = weights @ V
        const dWeights = new Float32Array(seqLen);
        for (let d = 0; d < HEAD_DIM; d++) {
          const dOut = dAttnOut[t * EMBED_DIM + hOff + d];
          for (let s = 0; s <= t; s++) {
            dWeights[s] += dOut * lc.V[s * EMBED_DIM + hOff + d];
            dV[s * EMBED_DIM + hOff + d] += dOut * lc.attnWeights[(h * seqLen + t) * seqLen + s];
          }
        }

        // Backward through softmax: the Jacobian is diag(w) - w·w^T
        let dotProd = 0;
        for (let s = 0; s <= t; s++)
          dotProd += lc.attnWeights[(h * seqLen + t) * seqLen + s] * dWeights[s];
        const scale = 1.0 / Math.sqrt(HEAD_DIM);
        for (let s = 0; s <= t; s++) {
          const ds = lc.attnWeights[(h * seqLen + t) * seqLen + s] * (dWeights[s] - dotProd) * scale;

          // Backward through Q·K^T dot product
          for (let d = 0; d < HEAD_DIM; d++) {
            dQ[t * EMBED_DIM + hOff + d] += ds * lc.K[s * EMBED_DIM + hOff + d];
            dK[s * EMBED_DIM + hOff + d] += ds * lc.Q[t * EMBED_DIM + hOff + d];
          }
        }
      }
    }

    // ─── Q/K/V projection backward ──────────────────────────
    // Forward: Q = normed1 @ Wq + bq (same for K, V)
    // All three projections share the same input (normed1), so their
    // gradients w.r.t. the input accumulate into dNormed1.
    const dNormed1 = new Float32Array(seqLen * EMBED_DIM);
    for (let t = 0; t < seqLen; t++) {
      const off = t * EMBED_DIM;
      for (let d = 0; d < EMBED_DIM; d++) {
        layer.bq.grad[d] += dQ[off + d]; layer.bk.grad[d] += dK[off + d]; layer.bv.grad[d] += dV[off + d];
        for (let k = 0; k < EMBED_DIM; k++) {
          const inp = lc.normed1[off + k];
          dNormed1[off + k] += dQ[off + d] * layer.Wq.data[k * EMBED_DIM + d]
            + dK[off + d] * layer.Wk.data[k * EMBED_DIM + d]
            + dV[off + d] * layer.Wv.data[k * EMBED_DIM + d];
          layer.Wq.grad[k * EMBED_DIM + d] += inp * dQ[off + d];
          layer.Wk.grad[k * EMBED_DIM + d] += inp * dK[off + d];
          layer.Wv.grad[k * EMBED_DIM + d] += inp * dV[off + d];
        }
      }
    }

    // ─── Pre-attention LayerNorm backward ────────────────────
    for (let t = 0; t < seqLen; t++) {
      const off = t * EMBED_DIM;
      const { mean, std } = lc.ln1Stats[t];
      for (let d = 0; d < EMBED_DIM; d++) {
        dPrevOutput[off + d] += dNormed1[off + d] * layer.ln1_gamma.data[d] / std;
        layer.ln1_gamma.grad[d] += dNormed1[off + d] * ((lc.preNorm1[off + d] - mean) / std);
        layer.ln1_beta.grad[d] += dNormed1[off + d];
      }
    }

    // Pass gradient to the previous layer (or to embedding layer if l=0)
    dCurrent = dPrevOutput;
  }

  // ─── Step 5: Gradient through embeddings ───────────────────
  // Token embedding gradients only accumulate for tokens that appeared
  // in this batch (sparse update). Position embedding gradients
  // accumulate for every position in the context window.
  for (let t = 0; t < seqLen; t++)
    for (let d = 0; d < EMBED_DIM; d++) {
      tokenEmbed.grad[cache.inputIds[t] * EMBED_DIM + d] += dCurrent[t * EMBED_DIM + d];
      posEmbed.grad[t * EMBED_DIM + d] += dCurrent[t * EMBED_DIM + d];
    }
}

// ============================================================
// OPTIMIZER — AdamW (Adaptive Moment Estimation with Weight Decay)
// ============================================================
//
// Adam is THE optimizer for deep learning. It maintains two running
// averages for each weight, updated every step:
//
//   m (momentum):  exponential moving average of gradients
//                  β₁=0.9 → "remember 90% of the old direction"
//                  Smooths out noisy gradient estimates. Like a heavy ball
//                  rolling downhill — it doesn't zig-zag on every step.
//
//   v (velocity):  exponential moving average of SQUARED gradients
//                  β₂=0.999 → "remember 99.9% of the old magnitude"
//                  Adapts learning rate per-weight. Weights with
//                  consistently large gradients get smaller steps (÷ by √v).
//                  Weights with small gradients get larger steps.
//
// Bias correction (bc1, bc2): At step 1, m and v are near-zero because
// they were initialized to zero. Dividing by (1 - β^step) compensates
// for this startup bias. At step 1: bc1 = 0.1, so m/bc1 is 10× larger.
// By step 100, bc1 ≈ 1.0 and the correction vanishes.
//
// Weight decay (wd=0.01): Shrinks all weights toward zero by 1% each step.
// Prevents the model from memorizing the training data by penalizing
// large weights. This is AdamW's key difference from vanilla Adam —
// decay is applied DIRECTLY to weights, not through the gradient.

const adamState = getParams().map(p => ({
  m: new Float32Array(p.data.length),   // First moment (gradient direction)
  v: new Float32Array(p.data.length),   // Second moment (gradient magnitude²)
}));

function adamStep(step) {
  const params = getParams();
  const beta1 = 0.9, beta2 = 0.999, eps = 1e-8, wd = 0.01;
  const bc1 = 1 - beta1 ** step, bc2 = 1 - beta2 ** step;
  for (let i = 0; i < params.length; i++) {
    const d = params[i].data, g = params[i].grad, { m, v } = adamState[i];
    for (let j = 0; j < d.length; j++) {
      m[j] = beta1 * m[j] + (1 - beta1) * g[j];           // Update momentum
      v[j] = beta2 * v[j] + (1 - beta2) * g[j] * g[j];     // Update velocity
      // weight -= lr * (momentum / adaptive_scale + weight_decay)
      d[j] -= LEARN_RATE * (m[j] / bc1 / (Math.sqrt(v[j] / bc2) + eps) + wd * d[j]);
    }
  }
}

// ============================================================
// TEXT GENERATION — Autoregressive Sampling
// ============================================================
//
// This is how GPT generates text: one character at a time.
//
// 1. Start with a prompt (or a random character if none given)
// 2. Feed the entire sequence into the model → get logits for next char
// 3. Apply temperature scaling to logits (controls randomness)
// 4. Convert to probabilities via softmax
// 5. Sample from the probability distribution
// 6. Append the new character and repeat from step 2
//
// Temperature controls the sharpness of the distribution:
//   temp=0.1 → nearly deterministic (picks the most likely char every time)
//   temp=0.8 → balanced creativity (default — good for readable text)
//   temp=2.0 → very random (wild, often incoherent output)
//
// Mathematically: dividing logits by temperature before softmax
// flattens (high temp) or sharpens (low temp) the probability curve.
// temp→0 = argmax, temp→∞ = uniform random.
//
// The context window limits how far back the model can "see".
// Once the generated text exceeds CONTEXT_LEN characters, we slide
// the window forward (ids.slice(-CONTEXT_LEN)), discarding the oldest.

function generate(maxLen = 500, temperature = 0.8, prompt = '') {
  // Encode prompt to token IDs, or start with a random character
  let ids = prompt.length > 0
    ? [...prompt].filter(c => c in charToId).map(c => charToId[c])
    : [Math.floor(Math.random() * VOCAB_SIZE)];
  if (ids.length === 0) ids = [0];

  for (let i = 0; i < maxLen; i++) {
    // Sliding window: only the last CONTEXT_LEN tokens fit in the model
    const context = ids.slice(-CONTEXT_LEN);
    const { logits } = forward(context, context.length);

    // Extract logits for the LAST position only (the prediction for next char)
    const lastLogits = new Float32Array(VOCAB_SIZE);
    const off = (context.length - 1) * VOCAB_SIZE;
    for (let v = 0; v < VOCAB_SIZE; v++) lastLogits[v] = logits[off + v] / temperature;

    // Convert to probabilities
    const probs = new Float32Array(VOCAB_SIZE);
    softmax(probs, lastLogits, VOCAB_SIZE);

    // Sample from the distribution (weighted random pick)
    // Cumulative sum: roll a random number r ∈ [0,1), find the character
    // whose cumulative probability first exceeds r.
    const r = Math.random();
    let cum = 0, next = 0;
    for (let v = 0; v < VOCAB_SIZE; v++) { cum += probs[v]; if (r < cum) { next = v; break; } }
    ids.push(next);
  }
  return ids.map(id => idToChar[id]).join('');
}

// ============================================================
// TRAINING LOOP — One step of mini-batch gradient descent
// ============================================================
//
// Each training step:
//   1. Sample BATCH_SIZE random chunks of CONTEXT_LEN characters from the text
//   2. For each chunk: run forward pass, compute loss, run backward pass
//   3. Average the gradients across the batch (÷ BATCH_SIZE)
//   4. Update weights with AdamW
//
// Why mini-batches? A single random chunk is a very noisy estimate of
// the true gradient. Averaging over 4 chunks gives a smoother signal.
// Larger batches = smoother gradients but slower per step.
// Smaller batches = noisier but can escape local minima (acts as regularization).
//
// The input/target trick: targets are just the input shifted by 1 position.
// Input:  "To be or n"  →  the model sees characters 0-9
// Target: "o be or no"  →  and must predict characters 1-10
// This is next-character prediction: given all characters before position t,
// predict the character at position t. The same principle behind GPT-4.

function trainStep(step) {
  let totalLoss = 0;
  for (let b = 0; b < BATCH_SIZE; b++) {
    // Pick a random starting position in the training text
    const start = Math.floor(Math.random() * (data.length - CONTEXT_LEN - 1));
    const inputIds = data.slice(start, start + CONTEXT_LEN);
    const targets = data.slice(start + 1, start + CONTEXT_LEN + 1);

    const { logits, cache } = forward(inputIds, CONTEXT_LEN);
    const { loss, probs } = crossEntropyLoss(logits, targets, CONTEXT_LEN);
    totalLoss += loss;
    backward(cache, targets, probs);     // Gradients ACCUMULATE across the batch
  }

  // Average gradients across the batch
  const params = getParams();
  for (const p of params)
    for (let i = 0; i < p.grad.length; i++) p.grad[i] /= BATCH_SIZE;

  adamStep(step);                        // Apply weight updates
  return totalLoss / BATCH_SIZE;
}

// ============================================================
// WORKER THREAD — runs training, posts messages to main thread
// ============================================================
//
// Node.js worker_threads let us train the model without blocking the
// HTTP server. The worker runs the full training loop and posts progress
// messages back to the main thread via parentPort.postMessage().
//
// Message protocol (worker → main):
//   { type: 'config', data: {...} }     — sent once at startup with hyperparameters
//   { type: 'step', data: {...} }       — sent every training step with loss/sample
//   { type: 'done', data: {...} }       — sent when training finishes
//   { type: 'generated', id, text }     — response to a generate request
//
// Message protocol (main → worker):
//   { type: 'generate', id, prompt, temperature }  — request text generation
//
// The worker stays alive after training completes to handle interactive
// generation requests from the /generate HTTP endpoint.

if (!isMainThread) {
  const startTime = Date.now();
  parentPort.postMessage({ type: 'config', data: config });

  // ─── Training loop ─────────────────────────────────────────
  // Run TRAIN_STEPS iterations. Every 10 steps (and first/last), generate
  // a text sample so the dashboard can show the model improving in real time.
  for (let step = 1; step <= TRAIN_STEPS; step++) {
    const loss = trainStep(step);
    const elapsed = (Date.now() - startTime) / 1000;
    const speed = step / elapsed;

    let sample = '';
    if (step % 10 === 0 || step === 1 || step === TRAIN_STEPS)
      sample = generate(200, 0.8);

    parentPort.postMessage({
      type: 'step',
      data: { step, loss, sample, speed: speed.toFixed(2), elapsed: elapsed.toFixed(1) }
    });
  }

  // ─── Final generation ──────────────────────────────────────
  // Two samples at different temperatures to show the trade-off:
  //   0.8 = creative (default), 0.3 = conservative (more predictable)
  const finalSample = generate(500, 0.8);
  const conservative = generate(500, 0.3);
  parentPort.postMessage({ type: 'done', data: { finalSample, conservative } });

  // ─── Stay alive for interactive generation ─────────────────
  // After training, the user can type prompts in the dashboard.
  // The main thread forwards those as messages; we generate and reply.
  parentPort.on('message', msg => {
    if (msg.type === 'generate') {
      const text = generate(300, msg.temperature || 0.8, msg.prompt || '');
      parentPort.postMessage({ type: 'generated', id: msg.id, text });
    }
  });
}

// ============================================================
// MAIN THREAD — HTTP server + SSE, or CLI mode
// ============================================================
//
// Two execution modes:
//
// 1. CLI mode (`node gpt.mjs --cli`):
//    Trains directly in the main thread, prints progress to stdout.
//    Good for benchmarking or running without a browser.
//
// 2. Server mode (default, `node gpt.mjs`):
//    Spawns a worker thread for training, runs an HTTP server that serves:
//    - GET /         → the dashboard HTML page
//    - GET /events   → SSE (Server-Sent Events) stream of training progress
//    - POST /generate → interactive text generation after training
//    - OPTIONS /generate → CORS preflight
//
// The SSE protocol is push-based: the server sends events as they happen,
// no polling needed. Late-joining clients get the full history replayed
// so the dashboard can reconstruct the loss chart from any point.

if (isMainThread) {
  console.log(`Vocab: ${VOCAB_SIZE} chars | Data: ${data.length} chars | Context: ${CONTEXT_LEN}`);
  console.log(`Model: ${NUM_LAYERS} layers, ${NUM_HEADS} heads, ${EMBED_DIM}d embeddings`);
  console.log(`Parameters: ~${(paramCount / 1000).toFixed(0)}K\n`);

  if (cliMode) {
    // ─── CLI mode: train in main thread, print to stdout ─────
    const startTime = Date.now();
    for (let step = 1; step <= TRAIN_STEPS; step++) {
      const loss = trainStep(step);
      const elapsed = (Date.now() - startTime) / 1000;
      const speed = step / elapsed;
      let sample = '';
      if (step % 10 === 0 || step === 1 || step === TRAIN_STEPS)
        sample = generate(200, 0.8);
      if (step % 50 === 0 || step === 1)
        console.log(`Step ${step}/${TRAIN_STEPS} | Loss: ${loss.toFixed(3)} | ${speed.toFixed(1)} steps/s | ${elapsed.toFixed(1)}s${sample ? `\nSample: "${sample.slice(0, 100)}"` : ''}\n`);
    }
    console.log('\n' + '='.repeat(60));
    console.log('GENERATED (temperature=0.8):');
    console.log('='.repeat(60));
    console.log(generate(500, 0.8));
    console.log('\n' + '='.repeat(60));
    console.log('GENERATED (temperature=0.3):');
    console.log('='.repeat(60));
    console.log(generate(500, 0.3));
  } else {
    // ─── Server mode: worker thread + HTTP ───────────────────

    // SSE client tracking: each connected browser gets pushed events in real time
    let sseClients = [];
    let history = [];         // All step events (replayed to late-joining clients)
    let trainingDone = false;
    let doneData = null;

    // Generate request/response matching: each request gets a unique ID,
    // the callback is stored here until the worker responds.
    let generateCallbacks = new Map();
    let generateId = 0;

    // Spawn the worker — it re-imports this same file and runs the
    // !isMainThread branch above (training loop + message handlers)
    const worker = new Worker(__filename, {});

    worker.on('message', msg => {
      if (msg.type === 'config') {
        // Config already computed in main thread — skip
      } else if (msg.type === 'step') {
        history.push(msg.data);
        broadcast('step', msg.data);
      } else if (msg.type === 'done') {
        trainingDone = true;
        doneData = msg.data;
        broadcast('done', msg.data);
      } else if (msg.type === 'generated') {
        const cb = generateCallbacks.get(msg.id);
        if (cb) { cb(msg.text); generateCallbacks.delete(msg.id); }
      }
    });

    worker.on('error', err => console.error('Worker error:', err.message));

    // Broadcast an SSE event to all connected clients.
    // Dead connections (write throws) are automatically pruned.
    function broadcast(event, data) {
      const msg = `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
      sseClients = sseClients.filter(res => {
        try { res.write(msg); return true; } catch { return false; }
      });
    }

    // Pre-load the dashboard HTML (served on GET /)
    let htmlContent;
    try { htmlContent = readFileSync(join(__dirname, 'index.html'), 'utf8'); }
    catch { htmlContent = '<html><body><h1>index.html not found — run from the tinygpt directory</h1></body></html>'; }

    const server = createServer((req, res) => {
      const url = new URL(req.url, `http://localhost:${PORT}`);

      // ─── SSE endpoint: push training events to the browser ──
      if (url.pathname === '/events') {
        res.writeHead(200, {
          'Content-Type': 'text/event-stream',
          'Cache-Control': 'no-cache',
          'Connection': 'keep-alive',
          'Access-Control-Allow-Origin': '*',
        });
        // Replay full history so the dashboard reconstructs the loss chart
        res.write(`event: config\ndata: ${JSON.stringify(config)}\n\n`);
        for (const h of history)
          res.write(`event: step\ndata: ${JSON.stringify(h)}\n\n`);
        if (trainingDone)
          res.write(`event: done\ndata: ${JSON.stringify(doneData)}\n\n`);
        sseClients.push(res);
        req.on('close', () => { sseClients = sseClients.filter(c => c !== res); });
        return;
      }

      // ─── Generate endpoint: interactive text generation ─────
      if (url.pathname === '/generate' && req.method === 'POST') {
        let body = '';
        req.on('data', chunk => { body += chunk; if (body.length > 10000) req.destroy(); });
        req.on('end', () => {
          try {
            const { prompt, temperature } = JSON.parse(body);
            const id = ++generateId;
            // 30s timeout in case generation hangs
            const timeout = setTimeout(() => {
              generateCallbacks.delete(id);
              res.writeHead(504, { 'Content-Type': 'application/json' });
              res.end(JSON.stringify({ error: 'Generation timed out' }));
            }, 30000);
            generateCallbacks.set(id, text => {
              clearTimeout(timeout);
              res.writeHead(200, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' });
              res.end(JSON.stringify({ text }));
            });
            // Forward to worker thread (model weights live there)
            worker.postMessage({ type: 'generate', id, prompt: prompt || '', temperature: temperature || 0.8 });
          } catch {
            res.writeHead(400, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ error: 'Invalid request' }));
          }
        });
        return;
      }

      // ─── CORS preflight for /generate ───────────────────────
      if (url.pathname === '/generate' && req.method === 'OPTIONS') {
        res.writeHead(204, {
          'Access-Control-Allow-Origin': '*',
          'Access-Control-Allow-Methods': 'POST',
          'Access-Control-Allow-Headers': 'Content-Type',
        });
        res.end();
        return;
      }

      // ─── Serve the dashboard HTML ──────────────────────────
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(htmlContent);
    });

    server.listen(PORT, () => {
      console.log(`  TinyGPT training dashboard: http://localhost:${PORT}\n`);
    });
  }
}
