# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A learning project: deep learning built from first principles, following the roadmap in `README.md` (backprop → own mini-PyTorch → CNNs → sequence models → Transformers → generative models). The point is for the user to understand every piece, so the code is deliberately simple and explicit.

Project rules from the README that constrain any code you write:
- **No black boxes.** Forward passes and gradients are written by hand. Don't reach for NumPy/PyTorch unless the milestone is at that level (Level 0 = pure Python scalars/loops, Level 1 = NumPy, Level 2 = the user's own framework). `torch` is only ever allowed for *verifying* the user's own outputs and gradients.
- Current milestones (Phase 1) use **only the Python standard library**. There is no `requirements.txt`, build step, linter config or test suite.
- When a milestone is finished, the README roadmap status (✅/🚧/⬜) and Progress Log are updated to match.

## Commands

Run from the repo root:

```bash
python main.py               # 1.3: train 2→4→1 MLP on XOR (10k epochs, ~1s), prints predictions
python hand_crafted_xor.py   # 1.2: XOR formula, no learning
```

`main.py` uses a fixed seed (`SEED = 42`), so its output should match the README exactly:
`(0,0)->0 0.0001`, `(0,1)->1 0.9999`, `(1,0)->1 0.9998`, `(1,1)->0 0.0004`. A change in those numbers after editing `mlp/` means the math changed.

## Architecture of `mlp/` (pure-Python MLP)

Everything operates on Python lists of floats, one example at a time (per-example SGD, no batching).

- `Dense.forward` caches `inputs` and post-activation `outputs` on the layer; backward relies on these caches.
- `Dense.backward(deltas, lr)` takes **dL/dz** (pre-activation gradient), computes dL/d(inputs) using the weights *before* updating, then applies the SGD update in place. There is no separate optimizer: gradient computation and parameter update are fused in the layer.
- `NeuralNetwork.backward` walks layers in reverse. Between layers it converts dL/da → dL/dz by calling the **previous** layer's `activation.backward(previous.outputs, grad_inputs)`. Activations therefore compute their derivative from the cached *output* (e.g. sigmoid's `s(1-s)`), not from z.
- The output layer's activation derivative is never called: `BinaryCrossEntropy.output_delta` returns `p - y`, the combined sigmoid+BCE gradient. Swapping the output activation or the loss requires changing this.
- The network assumes a single output neuron (`forward(...)[0]`, `deltas = [scalar]`).
- Weight layout: `weights[j][i]` connects input `i` to output neuron `j`. `Dense` takes an `rng` so `main.py` can seed initialization.

## Loose scripts and tutoring files

- `forwardpass_and_loss.py`, `backword_pass_weight_update.py`, `q2.py`: tiny single-neuron scalar exercises (`y = w*x + b`, squared-error loss, hand-derived `grad_w`/`grad_b`) written by the user during tutoring sessions. They are exercise answers, not library code; don't refactor or "fix" them unless asked.
- `skills/SKILL.md`: a "socratic-tutor" skill (one question per turn, skill map with levels 0–5, spaced review, save-state block).
- `cnn_tutor_progress.md`: a saved tutoring state for a CNN course (skill map, what's been covered, an open question to resume with). When the user asks to resume tutoring, read this file and continue from its open question. It notes the user is a beginner who learns best from ASCII diagrams, small tables, and intuition before equations, with strictly one question per turn.
