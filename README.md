# Risk-sensitive MDP: code example

Interactive numerical example accompanying the presentation of N. Bäuerle and U. Rieder, "More Risk-Sensitive Markov Decision Processes", *Mathematics of Operations Research* 39(1), 2014. The slides live in the separate repo `risk-sensitive-mdp-slides`.

## Run

The notebook is a [marimo](https://marimo.io) notebook, stored as plain Python. Its dependencies are declared inline, so with [uv](https://docs.astral.sh/uv/) installed nothing else needs to be set up:

```
uvx marimo edit --sandbox risk_sensitive_casino.py
```

Use `marimo run` instead of `marimo edit` to show the outputs and controls without the code. To share a static copy, `uvx marimo export html --sandbox risk_sensitive_casino.py -o risk_sensitive_casino.html`.

## The example

`risk_sensitive_casino.py` follows one model from start to finish: the casino game of Section 3.3 of the paper, with a cap on the stake and a table fee per game. A gambler stakes between 0 and 10 chips, in quarter chips, on a game won with probability `p` and pays a fee `K = 11`, so one game costs `K - aW` with `W = +1` or `-1`. The cap and the fee make the one-stage cost positive and bounded, which the paper requires for its infinite-horizon and average-cost results and which its own casino game does not satisfy. Costs are minimized, so a convex utility is risk averse.

All costs are multiples of a quarter chip, so the accumulated cost lives on a lattice and every quantity is computed exactly, without simulation.

| Part | Paper | Slides | What is computed |
|---|---|---|---|
| 1. Finite horizon | Theorem 1, Corollary 1, Figures 1 to 3 | Sections 4 and 5 | Optimal stake against `p`, one curve per risk parameter, from value iteration on the accumulated cost; the stake as a function of the accumulated cost; mean against spread of the total cost and its exact law |
| 2. Discounted infinite horizon | Theorems 3 and 5, Corollary 3(c) | Section 6 | The iterates from the lower bound, the upper bound and from `U` squeezing the value; the optimal stake along the discount levels |
| 3. Average cost | Theorems 6 and 7 | Section 7 | Per-game certainty equivalent of every constant stake: power utility collapses to the risk-neutral line, exponential utility does not |

Charts are drawn with Altair, so they are vector graphics with hover tooltips. The chart helpers sit in a collapsed appendix at the end of the notebook.

## Controls

| Part | Control | Effect |
|---|---|---|
| 1 | Utility family, risk parameter, horizon, success probability, game | All figures of Part 1 |
| 2 | Discount factor, risk parameter, success probability | Sandwich convergence and the stake along the discount levels |
| 3 | Success probability, constant stake, horizon | Convergence of the per-game certainty equivalent |

## Earlier version

`risk_sensitive_mdp.py` is an earlier notebook built on a machine-maintenance model, with the paper's casino figures as a separate opening section. It is kept for comparison and is not needed for the talk.
