# Risk-sensitive MDPs: the casino game, computed

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Honghui-Zheng/risk-sensitive-mdp-code/blob/main/risk_sensitive_casino.py)

An interactive [marimo](https://marimo.io) notebook that accompanies a presentation of N. Bäuerle and U. Rieder, "More Risk-Sensitive Markov Decision Processes", *Mathematics of Operations Research* 39(1), 2014. It follows one example through the finite-horizon, discounted and average-cost results of the paper, stating each result and then showing the code that computes it. The slides live in the separate repository `risk-sensitive-mdp-slides`.

## Open it

**In the browser.** The badge above opens the notebook on [molab](https://molab.marimo.io), with all figures already rendered. From there it can be run on a molab server or forked, without installing anything.

**Locally.** The notebook is plain Python with its dependencies declared inline, so [uv](https://docs.astral.sh/uv/) is the only thing to install:

```
uvx marimo edit --sandbox risk_sensitive_casino.py
```

Use `marimo run` instead of `marimo edit` to show only the text, the controls and the figures. For a static copy, `uvx marimo export html --sandbox risk_sensitive_casino.py -o risk_sensitive_casino.html`.

## The example

The paper illustrates its theory with a casino game. That game has unbounded rewards and a capital that never settles down, so it falls outside the assumptions of the paper's own infinite-horizon and average-cost sections. The notebook changes it just enough to stay inside them throughout.

- A gambler plays independent games, each won with probability `p`.
- Before each game the gambler stakes between 0 and 10 chips, in quarter chips, and pays a table fee of 11 chips. One game therefore costs `11 - stake * W` with `W = +1` (win) or `-1` (lose), which is always between 1 and 21.
- The gambler minimizes the certainty equivalent `U^{-1}(E[U(total cost)])`. Costs are minimized, so a convex utility is risk averse: a power utility `y^gamma / gamma` with `gamma > 1`, or an exponential utility `exp(gamma y) / gamma` with `gamma > 0`.

Three things differ from the paper's game and are spelled out in the notebook: the stake is capped by a constant and not by the gambler's wealth, costs are minimized instead of rewards maximized (so the sign of the exponential parameter flips), and a fee keeps the one-stage cost positive.

## Contents

| Part | Results of the paper | Slides | What the notebook computes |
|---|---|---|---|
| 1. Finite horizon | Theorem 1, Corollary 1, Figures 1 to 3 | Sections 4 and 5 | Value iteration on the accumulated cost. The optimal first stake against `p`, one curve per risk parameter, with the exponential closed form as a check. The stake as a function of the accumulated cost and the whole decision rule. The exact law of the total cost and the mean against its spread over a sweep of the risk parameter. |
| 2. Discounted infinite horizon | Theorems 3, 4 and 5, Corollary 3 | Section 6 | For the exponential utility, the iterates from the lower bound, the upper bound and from `U` squeezing the value, and the optimal stake along the discount levels. For the power utility, the optimal rule as a function of both added state components. |
| 3. Average cost | Theorems 6 and 7 | Section 7 | The certainty equivalent per game of every constant stake. Under a power utility it converges to the mean cost, so the risk-neutral optimum is optimal in the long run; under the exponential utility it does not. |

What to expect when moving the controls:

- **Part 1, exponential utility.** The risk-neutral gambler plays all or nothing at `p = 1/2`, a risk-seeking one goes all in on an unfavorable game, and risk-averse ones stake the amount of the paper's Figure 3. Nothing depends on the horizon or on the accumulated cost (Corollary 1).
- **Part 1, power utility.** The stake depends on what has already been paid, which is why Theorem 1 carries the accumulated cost in the state.
- **Part 2.** The stake of the exponential gambler grows from game to game until it reaches the cap, while the discounted exposure stays constant. Under a power utility the rule depends on the cost paid and on the discount level at once.
- **Part 3.** As the horizon grows, the best constant stake of every power-utility gambler moves to the cap (Theorem 7). The exponential gambler's best stake does not move.

## How the numbers are computed

- Stakes and costs are multiples of a quarter chip, so the accumulated cost lives on a lattice. Values, policies and laws of the total cost are computed exactly on it; nothing is simulated.
- Curves of optimal stakes show a stake interpolated between lattice points (the vertex of a parabola through the three lattice values around the best one), and are sampled more finely where the stake jumps. Policies, decision-rule maps and laws always use the lattice stake.
- Section 2.4, the discounted problem with a power utility, is the one approximate computation: a backward induction on a grid with linear interpolation.
- Solved problems are cached, so moving a slider back and forth does not repeat work. The horizon slider updates on release, because it invalidates every curve.

## Repository layout

| Path | Purpose |
|---|---|
| `risk_sensitive_casino.py` | The notebook. |
| `__marimo__/session/risk_sensitive_casino.py.json` | Outputs of the last run. molab uses this file to show the figures without running the notebook. |

After changing the notebook, refresh the stored outputs and commit them together with it:

```
uvx marimo export session --sandbox --force-overwrite risk_sensitive_casino.py
```

Branches:

- `main`: the notebook used in the talk.
- `machine-maintenance`: an earlier notebook built on an operate-or-repair model, kept for reference.

## Suggested walk-through

The notebook is meant to be shown live in two slots of about eight minutes.

1. **Finite horizon** (Part 1). Introduce the game, then drag the risk parameter in Section 1.3. Switch between the exponential and the power utility in Section 1.4 to see the accumulated cost stop and start mattering. Close with the mean against the spread in Section 1.5.
2. **Infinite horizon and average cost** (Parts 2 and 3). Show the sandwich and the growing stake in Section 2.3, the two-coordinate rule in Section 2.4, and finally drag the horizon in Section 3.5 to watch the power-utility stakes collapse onto the risk-neutral one.

## References

- N. Bäuerle and U. Rieder (2014). More risk-sensitive Markov decision processes. *Mathematics of Operations Research* 39(1), 105-120.
- R. A. Howard and J. E. Matheson (1972). Risk-sensitive Markov decision processes. *Management Science* 18(7), 356-369.
