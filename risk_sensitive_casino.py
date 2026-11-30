# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair>=5.5",
#     "marimo>=0.26.0",
#     "numpy>=2.0",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Risk-sensitive casino")

with app.setup(hide_code=True):
    import altair as alt
    import marimo as mo
    import numpy as np
    from altair.utils import schemapi

    # Altair validates every chart object as it is built. That makes a slider drag several times
    # slower, so it is switched off; the charts are checked once, when the notebook is tested.
    schemapi.DEBUG_MODE = False

    # Palette of the slide deck (JHU Heritage Blue and its secondary colors).
    NAVY, ACCENT, SKY = "#002D72", "#68ACE5", "#0077D8"
    TEAL, ROSE, GOLD = "#009B77", "#CF4520", "#FF9E1B"
    INK, MUTED, RULE, PALE = "#1F2933", "#66788A", "#CBD2D9", "#D5E4F5"
    SERIES = [NAVY, SKY, TEAL, ROSE]
    # The casino. Stakes and the fee are in chips. The cost lattice has UNIT points per chip,
    # so the gambler can stake 0, 1/UNIT, 2/UNIT, ..., MAX_STAKE chips.
    MAX_STAKE, FEE, UNIT = 10, 11, 4
    STAKES = np.arange(MAX_STAKE * UNIT + 1) / UNIT  # admissible stakes, in chips
    SOLUTIONS = {}  # finite-horizon problems that have already been solved, see solve()
    FIRST_STAKES = {}  # first-game stakes that have already been computed, see first_stakes()

    FONT = "Inter, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

    @alt.theme.register("talk", enable=True)
    def talk_theme():
        """One look for every chart: quiet axes, left-aligned titles, legends underneath."""
        return alt.theme.ThemeConfig(
            {
                "config": {
                    "background": "white",
                    "font": FONT,
                    "view": {"stroke": None},
                    "axis": {
                        "labelFontSize": 14,
                        "titleFontSize": 14,
                        "titleFontWeight": "normal",
                        "titleColor": MUTED,
                        "labelColor": INK,
                        "gridColor": "#E8ECF0",
                        "domainColor": RULE,
                        "tickColor": RULE,
                        "titlePadding": 8,
                    },
                    "title": {
                        "anchor": "start",
                        "fontSize": 17,
                        "fontWeight": 600,
                        "color": INK,
                        "subtitleColor": MUTED,
                        "subtitleFontSize": 13.5,
                        "subtitlePadding": 4,
                        "offset": 14,
                    },
                    "legend": {
                        "orient": "bottom",
                        "title": None,
                        "labelFontSize": 14,
                        "labelColor": INK,
                        "symbolSize": 140,
                        "symbolStrokeWidth": 3,
                        "labelLimit": 420,
                        "columnPadding": 18,
                    },
                    "line": {"strokeWidth": 2.5},
                }
            }
        )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Risk-sensitive MDPs: the casino game, computed

    Companion notebook for the presentation of N. Bäuerle and U. Rieder, *More Risk-Sensitive Markov Decision Processes*, Mathematics of Operations Research 39(1), 2014.

    A controller minimizes the **certainty equivalent** of the accumulated cost,

    $$
    \inf_{\sigma \in \Pi}\; U^{-1}\Bigl(\mathbb{E}^\sigma\bigl[U(C)\bigr]\Bigr),
    \qquad C = \sum_{k} \beta^k c_k ,
    $$

    for a continuous, strictly increasing utility $U$. Because $C$ is a **cost**, a convex $U$ penalizes large outcomes and is *risk averse*; a concave $U$ is *risk seeking*.

    | Family | $U(y)$ | Risk averse | Risk neutral | Risk seeking |
    |---|---|---|---|---|
    | Power | $\tfrac1\gamma y^\gamma$ | $\gamma > 1$ | $\gamma = 1$ | $0 < \gamma < 1$ |
    | Logarithmic | $\log y$ | | | always (the limit $\gamma \to 0$ of the power family) |
    | Exponential | $\tfrac1\gamma e^{\gamma y}$ | $\gamma > 0$ | $\gamma \to 0$ | $\gamma < 0$ |

    One example runs through the whole notebook: a variant of the paper's casino game, changed so that it satisfies the paper's standing assumptions in every section. Each step states the mathematics first and then shows the code that implements it. Values, policies and laws are computed exactly on a lattice of quarter chips, without simulation; stakes drawn as curves are interpolated between lattice points, and Section 2.4 is the one approximate computation.

    | Part | Result of the paper | Slides |
    |---|---|---|
    | 1. Finite horizon | Theorem 1, Corollary 1, the casino figures | Sections 4 and 5 |
    | 2. Discounted infinite horizon | Theorems 3, 4 and 5, Corollary 3 | Section 6 |
    | 3. Average cost | Theorems 6 and 7 | Section 7 |
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The model: a casino with a table fee

    A gambler plays a sequence of independent games, each won with probability $p$. Before every game the gambler chooses a stake $a \in \{0, \tfrac14, \tfrac12, \dots, \bar{a}\}$ (in chips) and pays a table fee $K$. With outcome $W = \pm 1$ the cost of one game is

    $$
    c(a, W) = K - a\,W \;\in\; [K - \bar{a},\; K + \bar{a}] ,
    $$

    the fee minus the winnings. Throughout, $\bar{a} = 10$ and $K = 11$, so $1 \le c \le 21$.

    This is a variant of the casino game of Section 3.3 of the paper, with three changes.

    - **Stakes are capped and a fee is charged**, so the one-stage cost is positive and bounded, $0 < \underline{c} \le c \le \bar{c}$. The paper needs this for the infinite-horizon and average-cost results, and its own casino game does not satisfy it.
    - **The cap does not depend on the gambler's wealth.** In the paper the capital is the state and limits the stake, $D(x) = [0, x]$. Here every stake up to $\bar{a}$ is always available.
    - **Costs are minimized** instead of rewards maximized. The exponential parameter therefore changes sign: the paper's risk-averse gambler has $\gamma < 0$, ours has $\gamma > 0$.

    Formally the state is the outcome of the last game, $E = \{-1, +1\}$, the next state $X_{k+1} = W_{k+1}$ is drawn independently of everything else, and the one-stage cost is $c(x, a, x') = K - a\,x'$; the paper allows costs that depend on the next state (Remark 3). Nothing depends on the current outcome, so the value functions depend only on the components that the paper adds to the state: the accumulated cost $y$ and, with discounting, the discount level $z$. The outcome chain is recurrent under every policy, which is what Part 3 needs.
    """)


@app.cell(hide_code=True)
def _():
    _table = mo.md(
        f"""
        | Quantity | Value |
        |---|---|
        | Largest stake $\\bar{{a}}$ | {MAX_STAKE} chips |
        | Smallest stake | 1/{UNIT} chip |
        | Table fee $K$ | {FEE} |
        | Cost of a game | $K - aW$ |
        | Bounds $\\underline{{c}},\\ \\bar{{c}}$ | {FEE - MAX_STAKE}, {FEE + MAX_STAKE} |
        | Mean cost of a game | $K - a(2p - 1)$ |
        """
    )
    fig_game = game_chart()
    mo.hstack([_table, fig_game], justify="start", gap=3, align="center")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Finite horizon: value iteration on the extended state space

    ### 1.1 Utilities and certainty equivalents

    Everything below is parametrized by a pair $(U, U^{-1})$. The value functions live on the utility scale, and $U^{-1}$ brings them back to cost units.

    | Family | $U(y)$ | $U^{-1}(u)$ | Arrow-Pratt $-U''(y)/U'(y)$ |
    |---|---|---|---|
    | Power | $\tfrac1\gamma y^\gamma$ | $(\gamma u)^{1/\gamma}$ | $(1-\gamma)/y$ |
    | Logarithmic | $\log y$ | $e^{u}$ | $1/y$ |
    | Exponential | $\tfrac1\gamma e^{\gamma y}$ | $\tfrac1\gamma \log(\gamma u)$ | $-\gamma$ |

    For costs the controller is risk averse when this coefficient is negative. The logarithm is the limit of the power family, since $(y^\gamma - 1)/\gamma \to \log y$ as $\gamma \to 0$. It has $U(0) = -\infty$, so strictly it falls outside the paper's assumption that $U$ is continuous on $[0, \infty)$; it is used here on positive costs only, which is legitimate because $c \ge \underline{c} > 0$.

    Applied to a cost, the logarithm is risk seeking. On a favorable game it stakes the cap, just like the risk-neutral gambler; on fair and unfavorable games it may still gamble, especially over short horizons. It appears below only as a reference curve of the power family. In the paper it is applied to a reward, where it is risk averse and gives the Kelly fraction.
    """)


@app.function
def utility(family, gamma):
    """Return the utility U and its inverse U^{-1} for the chosen family."""
    if family == "power":
        return (lambda y: y**gamma / gamma), (lambda u: (gamma * u) ** (1.0 / gamma))
    if family == "logarithmic":
        # U(0) = -inf is never needed, because the cost is positive after one stage.
        # The clip only keeps the unused y = 0 column of the value table finite.
        return (lambda y: np.log(np.maximum(y, 1e-12))), np.exp
    if gamma == 0:  # the exponential family tends to the identity as gamma -> 0
        return (lambda y: 1.0 * y), (lambda u: 1.0 * u)
    return (lambda y: np.exp(gamma * y) / gamma), (lambda u: np.log(gamma * u) / gamma)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.2 Theorem 1: the Bellman recursion

    The Bellman principle fails for $U^{-1}(\mathbb{E}[U(C^N)])$, because $U$ couples the cost already paid with the cost still to come. The paper repairs this by carrying the accumulated cost $y$ in the state. With $V_n(y) = \inf_\sigma \mathbb{E}^\sigma[U(C^n + y)]$:

    **Theorem 1.** $V_0(y) = U(y)$ and, for $n = 1, \dots, N$,

    $$
    V_n(y) = \min_{a \in \{0, \dots, \bar{a}\}} \Bigl\{ p\, V_{n-1}(y + K - a) + (1 - p)\, V_{n-1}(y + K + a) \Bigr\} .
    $$

    If $f^*_n$ attains the minimum, the policy that stakes $f^*_{N-k}(y_k)$ in game $k$, where $y_k$ is the cost accumulated so far, is optimal, and $J_N = U^{-1}\bigl(V_N(0)\bigr)$.

    The running cost has moved into the state, so the recursion has **zero stage cost and terminal cost $U$**. In the code $V$ is a vector over a lattice of accumulated costs with four points per chip, and a win or a loss is a shift of that vector by $K - a$ or $K + a$. Solved problems are cached, so that moving a slider back and forth does not repeat work.
    """)


@app.function
def refine_minimizer(q, best):
    """Minimizer between lattice points, in chips.

    q[i, j] is the objective of stake index i at lattice point j, and best[j] its argmin.
    Where the minimum is interior, return the vertex of the parabola through the three values
    around it; at the ends of the stake range return the end point itself.
    """
    columns = np.arange(q.shape[1])
    i = np.clip(best, 1, q.shape[0] - 2)
    left, mid, right = q[i - 1, columns], q[i, columns], q[i + 1, columns]
    curvature = left - 2 * mid + right
    interior = (best == i) & (curvature > 0)
    shift = np.where(interior, 0.5 * (left - right) / np.where(curvature > 0, curvature, 1.0), 0.0)
    return (best + np.clip(shift, -0.5, 0.5)) / UNIT


@app.function
def value_iteration(U, p, N, rules=True):
    """Theorem 1(b): V_0 = U, V_n = T V_{n-1} on a lattice with UNIT points per chip.

    Returns V_N(0) and two lists indexed by n - 1, the number of games to go minus one:
    policy[n - 1][j] is the index into STAKES of the optimal stake when the accumulated cost is
    j / UNIT chips, and refined[n - 1][j] is the same minimizer located between lattice points,
    in chips (used for plotting only). With n games to go at most (N - n) * c_max has been
    paid, so V_n is only needed (and only computed) for those costs.

    With rules=False only the values are iterated and the two lists hold the first game alone,
    which is about twice as fast and enough for the stake of the first game.
    """
    fee, cap = FEE * UNIT, MAX_STAKE * UNIT
    c_max = fee + cap
    stake = np.arange(cap + 1)
    V = U(np.arange(N * c_max + 1) / UNIT)  # V_0(y) = U(y)
    policy, refined = [], []
    for n in range(1, N + 1):
        width = (N - n) * c_max + 1
        shifted = np.lib.stride_tricks.sliding_window_view(V, width)  # shifted[j] = V[j : j + width]
        q = p * shifted[fee - stake] + (1 - p) * shifted[fee + stake]  # win: K - a, lose: K + a
        if rules or n == N:
            best = q.argmin(axis=0)
            policy.append(best.astype(np.int8))
            refined.append(refine_minimizer(q, best).astype(np.float32))
        V = q.min(axis=0)
    return V[0], policy, refined


@app.function
def solve(family, gamma, p, N):
    """Value iteration for a utility family and its parameter, cached in SOLUTIONS."""
    key = (family, float(gamma), float(p), int(N))
    if key not in SOLUTIONS:
        if len(SOLUTIONS) > 400:
            SOLUTIONS.clear()
        SOLUTIONS[key] = value_iteration(utility(family, gamma)[0], p, N)
    return SOLUTIONS[key]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.3 The casino figures, from value iteration

    The paper plots the optimal decision against the success probability $p$, one curve per $\gamma$ (Figures 1 and 3). The same kind of picture comes out of the recursion here: for every $p$ and every $\gamma$, run the value iteration and read off the stake of the first game, $f^*_N(0)$. The comparison with the paper is exact for Figure 3 only. Figure 1 shows the *fraction of wealth* staked under a power utility of the reward; a power utility of the cost with a fixed cap is a different model, and only the shape of the family can be compared.

    For the **exponential utility** there is a closed form to compare with. By Corollary 1 the factor $e^{\gamma y}$ pulls out of the minimum, so the stake depends neither on $y$ nor on the stage, and each game solves $\min_a \tfrac1\gamma\bigl\{p\,e^{-\gamma a} + (1-p)\,e^{\gamma a}\bigr\}$.

    - Risk averse, $\gamma > 0$: the objective is convex in $a$ and
      $$
      a^* = \frac{1}{2\gamma} \log\frac{p}{1-p} \quad (p > \tfrac12), \qquad a^* = 0 \quad (p \le \tfrac12),
      $$
      cut off at $\bar{a}$. This is the formula of Figure 3 of the paper.
    - Risk seeking, $\gamma < 0$: the objective is concave in $a$, so the policy is **bang-bang**. The gambler stakes $\bar{a}$ as soon as
      $$
      p > \frac{1 - e^{-|\gamma|\bar{a}}}{e^{|\gamma|\bar{a}} - e^{-|\gamma|\bar{a}}} ,
      $$
      which is below $\tfrac12$. It has the form of the critical level $p(x, 1, \gamma)$ of Figure 2 with $x = \bar{a}$: there the largest admissible stake is the capital, here it is the cap.

    Stakes live on a lattice of quarter chips. The curves show an *interpolated* stake, the vertex of the parabola through the three lattice values around the best lattice stake; where the stake jumps, extra probabilities are computed so that the jump is drawn as a jump. Policies, maps and laws always use the lattice stake itself.
    """)


@app.function
def exponential_stake(p, gamma):
    """Closed-form optimal stake for the exponential utility (cost convention), not rounded."""
    p = np.asarray(p, dtype=float)
    if gamma > 0:  # risk averse: the formula of Figure 3, cut off at the cap
        return np.clip(np.log(p / (1 - p)) / (2 * gamma), 0.0, MAX_STAKE)
    g = abs(gamma) * MAX_STAKE  # risk seeking: all or nothing
    critical = (1 - np.exp(-g)) / (np.exp(g) - np.exp(-g)) if g > 0 else 0.5
    return np.where(p > critical, float(MAX_STAKE), 0.0)


@app.function
def first_stakes(family, gamma, p_grid, N):
    """Stake of the first game, f*_N(0), in chips, for every success probability of the grid."""
    stakes = []
    for p in p_grid:
        key = (family, float(gamma), float(p), int(N))
        if key not in FIRST_STAKES:
            FIRST_STAKES[key] = float(value_iteration(utility(family, gamma)[0], p, N, rules=False)[2][-1][0])
        stakes.append(FIRST_STAKES[key])
    return np.array(stakes)


@app.function
def stake_curve(family, gamma, N, p_grid, max_change=0.4, depth=8):
    """First-game stake against p, sampled more finely wherever it changes quickly.

    Starting from p_grid, every interval over which the stake changes by more than max_change
    chips is halved, up to depth times. A jump of a bang-bang policy is thus located to within
    the grid spacing divided by 2^depth and drawn as a jump, not as a ramp.

    Returns the success probabilities and the stakes.
    """
    ps, stakes = np.asarray(p_grid, dtype=float), first_stakes(family, gamma, p_grid, N)
    for _ in range(depth):
        steep = np.flatnonzero(np.abs(np.diff(stakes)) > max_change)
        if len(steep) == 0:
            break
        midpoints = (ps[steep] + ps[steep + 1]) / 2
        ps = np.concatenate([ps, midpoints])
        stakes = np.concatenate([stakes, first_stakes(family, gamma, midpoints, N)])
        order = np.argsort(ps)
        ps, stakes = ps[order], stakes[order]
    return ps, stakes


@app.cell(hide_code=True)
def _():
    family_radio = mo.ui.radio(
        options={"Power": "power", "Exponential": "exponential"},
        value="Exponential",
        label="Utility family",
        inline=True,
    )
    horizon_slider = mo.ui.slider(
        5, 30, step=1, value=20, label="Horizon $N$ (updates on release)", show_value=True, debounce=True
    )
    p_slider = mo.ui.slider(
        0.05,
        0.95,
        step=0.05,
        value=0.6,
        label="Success probability $p$",
        show_value=True,
    )
    return family_radio, horizon_slider, p_slider


@app.cell(hide_code=True)
def _():
    # One slider per family, created once: switching the family keeps both values.
    gamma_power_slider = mo.ui.slider(
        steps=[0.25, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50],
        value=15,
        label=r"Your $\gamma$ (power)",
        show_value=True,
    )
    gamma_exp_slider = mo.ui.slider(
        -0.1, 0.5, step=0.01, value=0.15, label=r"Your $\gamma$ (exponential)", show_value=True
    )
    return gamma_exp_slider, gamma_power_slider


@app.cell(hide_code=True)
def _(family_radio, gamma_exp_slider, gamma_power_slider):
    # The slider that belongs to the chosen family. marimo does not redraw a slider that takes
    # the place of another slider in an output, so the two are given different containers: one
    # is shown as it is, the other inside markdown. The page then builds a fresh control.
    gamma_control = (
        gamma_power_slider if family_radio.value == "power" else mo.md(f"{gamma_exp_slider}")
    )
    return (gamma_control,)


@app.cell(hide_code=True)
def _(horizon_slider):
    stage_slider = mo.ui.slider(
        1,
        horizon_slider.value - 1,
        step=1,
        value=horizon_slider.value // 2,
        label="Game $k$",
        show_value=True,
    )
    return (stage_slider,)


@app.cell
def _(
    family_radio,
    gamma_exp_slider,
    gamma_power_slider,
    horizon_slider,
    p_slider,
):
    N = horizon_slider.value
    family = family_radio.value
    gamma = round((gamma_power_slider if family == "power" else gamma_exp_slider).value, 2)
    p_win = round(p_slider.value, 2)
    U, U_inv = utility(family, gamma)

    # One curve per gamma, as in the paper: (label, family, gamma, color, dash pattern).
    # Dashed curves are risk seeking, the black one is risk neutral, solid colors are risk averse.
    if family == "exponential":
        curve_specs = [
            ("γ = -0.05", "exponential", -0.05, TEAL, [7, 4]),
            ("γ → 0, risk neutral", "exponential", 0.0, INK, [1, 0]),
            ("γ = 0.05", "exponential", 0.05, SKY, [1, 0]),
            ("γ = 0.1", "exponential", 0.1, NAVY, [1, 0]),
            ("γ = 0.3", "exponential", 0.3, ROSE, [1, 0]),
        ]
    else:
        curve_specs = [
            ("log, risk seeking", "logarithmic", 0.0, TEAL, [7, 4]),
            ("γ = 1, risk neutral", "power", 1.0, INK, [1, 0]),
            ("γ = 5", "power", 5.0, SKY, [1, 0]),
            ("γ = 10", "power", 10.0, NAVY, [1, 0]),
            ("γ = 30", "power", 30.0, ROSE, [1, 0]),
        ]
    # Your own gamma is always the gold curve. If it equals one of the fixed values, that curve
    # becomes yours instead of being drawn twice.
    _seeking = gamma < (0 if family == "exponential" else 1)  # dashed, like the other risk seekers
    _yours = (f"your γ = {gamma:g}", family, gamma, GOLD, [7, 4] if _seeking else [1, 0])
    _fixed = [spec for spec in curve_specs if not (spec[1] == family and spec[2] == gamma)]
    curve_specs = _fixed + [_yours]
    return N, U, U_inv, curve_specs, family, gamma, p_win


@app.cell
def _(N, curve_specs):
    p_grid = np.round(np.arange(0.02, 0.99, 0.04), 2)  # refined automatically where the stake moves
    # One (success probabilities, stakes) pair per curve.
    stake_curves = [stake_curve(family_, gamma_, N, p_grid) for _, family_, gamma_, _, _ in curve_specs]
    return (stake_curves,)


@app.cell(hide_code=True)
def _(
    N,
    curve_specs,
    family,
    family_radio,
    gamma,
    gamma_control,
    horizon_slider,
    stake_curves,
):
    _series = [
        (_name, *stake_curves[_u], _color, _dash)
        for _u, (_name, _, _, _color, _dash) in enumerate(curve_specs)
    ]
    # Closed form as dots, where there is one.
    _check = np.round(np.arange(0.05, 1.0, 0.05), 2)
    _markers = None
    _subtitle = (
        "Exponential utility: the same curves for every N (Corollary 1)"
        if family == "exponential"
        else f"Power utility, N = {N}. The curves move with N"
    )
    if family == "exponential" and gamma != 0:
        _markers = [(_check, exponential_stake(_check, gamma), GOLD)]
        _subtitle = "Exponential utility: the same curves for every N (Corollary 1). Dots: closed form for your γ"
    fig_stake_by_p = family_chart(
        _series,
        x_title="success probability p",
        y_title="optimal stake",
        title="Optimal first stake against the success probability",
        subtitle=_subtitle,
        y_domain=[-0.3, MAX_STAKE + 0.5],
        x_domain=[0, 1],
        markers=_markers,
        legend_columns=3,
        width=560,
        height=310,
    )
    if family == "exponential":
        _notes = mo.md(
            r"""
            - The risk-neutral gambler plays **all or nothing**: nothing for $p < \tfrac12$, the cap for $p > \tfrac12$. At $p = \tfrac12$ every stake is optimal.
            - A risk-seeking gambler goes all in on an **unfavorable** game.
            - Risk-averse gamblers stake a growing amount; the larger $\gamma$, the smaller the stake. These are the curves of Figure 3, cut off at $\bar{a}$.
            - The curves do not move with the horizon $N$: Corollary 1.
            """
        )
    else:
        _notes = mo.md(
            r"""
            - Risk neutral: **all or nothing**, switching at $p = \tfrac12$.
            - The larger $\gamma$, the more cautious the first stake. The coefficient $(\gamma - 1)/y$ is divided by a total cost of order $NK$, so it takes $\gamma$ between 5 and 50 to be as cautious as an exponential utility with $\gamma$ between 0.05 and 0.3.
            - Unlike the exponential case, these curves **move with the horizon** $N$ and, as the next figure shows, with the accumulated cost.
            - There is no closed form here: the curves exist only through Theorem 1.
            """
        )
    mo.vstack(
        [
            mo.hstack(
                [family_radio, gamma_control, horizon_slider],
                justify="start",
                gap=2,
            ),
            mo.hstack([fig_stake_by_p, _notes], widths=[1.7, 1], align="center", gap=2),
        ],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.4 Why the accumulated cost is part of the state

    With a power utility the decision depends on what has already been paid, and that is exactly why Theorem 1 carries the accumulated cost $y$ in the state. To see it, fix $p$ and a game $k$ and plot the optimal stake $f^*_{N-k}(y)$ against $y$, again one curve per $\gamma$. The paper's Figure 2 also shows a decision that depends on a state variable, the capital, but for a different reason: there the capital limits the stake, $D(x) = [0, x]$.

    The rule $f^*_{N-k}(y)$ is defined for every $y \ge 0$, so the curves start at zero. A gambler who starts with nothing paid has, after $k$ games, an accumulated cost between $k\underline{c} = k$ and $k\bar{c} = 21k$; the dotted line marks the lower end, and costs to its left cannot occur. The map on the right shows the whole decision rule of your gambler on the reachable cone.
    """)


@app.cell
def _(N, curve_specs, family, gamma, p_win):
    # Decision rules at the chosen p: the refined stakes of every curve, plus the lattice
    # policies of your gambler and of the risk-neutral one.
    curve_stakes = [solve(family_, gamma_, p_win, N)[2] for _, family_, gamma_, _, _ in curve_specs]
    policy = solve(family, gamma, p_win, N)[1]
    policy_neutral = solve("power", 1.0, p_win, N)[1]
    return curve_stakes, policy, policy_neutral


@app.cell(hide_code=True, expand_output=True)
def _(
    N,
    curve_specs,
    curve_stakes,
    family,
    family_radio,
    gamma,
    gamma_control,
    p_slider,
    p_win,
    policy,
    stage_slider,
):
    _k = min(stage_slider.value, N - 1)
    # The rule f*_{N-k}(y) is defined for every y >= 0. Starting from zero, the accumulated cost
    # after k games is at least k * c_min; the dotted line marks that point.
    _j = np.arange(0, _k * (FEE + MAX_STAKE) * UNIT + 1)
    _series = []
    _shown = np.unique(np.r_[_j[:: 2 * UNIT], _j[-1]])  # one point every two chips is plenty
    for _u, (_name, _, _, _color, _dash) in enumerate(curve_specs):
        _series.append((_name, _shown / UNIT, curve_stakes[_u][N - _k - 1][_shown], _color, _dash))
    fig_stake_by_cost = family_chart(
        _series,
        x_title="accumulated cost y",
        y_title="optimal stake",
        title=f"Optimal stake in game {_k} (p = {p_win:g})",
        subtitle=(
            "Flat lines: exponential utility ignores the accumulated cost"
            if family == "exponential"
            else "The stake depends on what has been paid"
        )
        + f". Left of the dotted line: unreachable after {_k} games",
        y_domain=[-0.6, MAX_STAKE + 0.6],
        x_domain=[0, _k * (FEE + MAX_STAKE)],
        reference=(_k * (FEE - MAX_STAKE), "x"),
        legend_columns=1,
        width=400,
        height=300,
    )
    fig_stake_map = stake_map(
        policy,
        title="Decision rule of your gambler",
        subtitle=f"γ = {gamma:g}. Quarter-chip policy over (game, accumulated cost)",
        width=340,
        height=300,
    )
    mo.vstack(
        [
            mo.hstack(
                [family_radio, gamma_control],
                justify="start",
                gap=2,
            ),
            mo.hstack([p_slider, stage_slider], justify="start", gap=2),
            mo.hstack([fig_stake_by_cost, fig_stake_map], justify="space-between", align="start"),
        ],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **What to look for.**

    - **Exponential utility**: horizontal lines and a map of one color. Constant absolute risk aversion means the past does not matter, so the extra state component can be dropped. This is Corollary 1, the classical risk-sensitive case.
    - **Power utility**: the stake changes with the accumulated cost. The Arrow-Pratt coefficient $(1-\gamma)/y$ fades as costs pile up, so a gambler who has already paid a lot behaves more like the risk-neutral one; on a favorable game with $\gamma > 1$ this means the stake rises towards the cap. The decision genuinely depends on $y$: this is why Theorem 1 needs the extended state space.
    - In the paper the exponential gambler's decision depends on the capital only through the budget constraint (Figure 2). With a fixed cap, as here, nothing depends on the past.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.5 What the risk attitude buys

    A certainty equivalent is one number. To see what a policy does to the whole distribution, push the law $\mu_k$ of the accumulated cost forward on the same lattice. Starting from $\mu_0 = \delta_0$,

    $$
    \mu_{k+1}(y + K - a) \mathrel{+}= p\,\mu_k(y), \qquad
    \mu_{k+1}(y + K + a) \mathrel{+}= (1 - p)\,\mu_k(y), \qquad a = f^*_{N-k}(y),
    $$

    and $\mu_N$ is the exact law of $C^N$. Doing this for every $\gamma$ of a family traces a curve in the plane (spread of $C^N$, mean of $C^N$).
    """)


@app.function
def cost_distribution(policy, p):
    """Exact law of C^N under a Markov policy on the extended state space.

    Returns pmf[j] = P(C^N = j / UNIT chips).
    """
    N = len(policy)
    fee = FEE * UNIT
    law = np.zeros(N * (fee + MAX_STAKE * UNIT) + 1)
    law[0] = 1.0
    for k in range(N):
        stake = policy[N - k - 1].astype(int)  # N - k games to go
        j = np.arange(len(stake))
        mass = law[: len(stake)]
        law = np.bincount(j + fee - stake, weights=p * mass, minlength=len(law)) + np.bincount(
            j + fee + stake, weights=(1 - p) * mass, minlength=len(law)
        )
    return law


@app.function
def law_summary(pmf):
    """Mean, standard deviation and 99% quantile, in chips, of a law on the cost lattice."""
    y = np.arange(len(pmf)) / UNIT
    mean = float(pmf @ y)
    std = float(np.sqrt(pmf @ (y - mean) ** 2))
    return {"mean": mean, "std": std, "q99": float(np.searchsorted(np.cumsum(pmf), 0.99) / UNIT)}


@app.function
def risk_frontier(family, gammas, p, N):
    """Solve the N-game problem for every gamma and summarize the optimal law of C^N.

    Neighbouring gammas that lead to the same law are merged into one point.
    """
    points = []
    for gamma in gammas:
        stats = law_summary(cost_distribution(solve(family, gamma, p, N)[1], p))
        same = points and all(abs(points[-1][key] - stats[key]) < 1e-9 for key in ("mean", "std"))
        if same:
            points[-1]["gamma_hi"] = float(gamma)
        else:
            points.append({**stats, "gamma_lo": float(gamma), "gamma_hi": float(gamma)})
    return points


@app.cell
def _(N, family, gamma, p_win, policy, policy_neutral):
    pmf = cost_distribution(policy, p_win)
    pmf_neutral = cost_distribution(policy_neutral, p_win)

    if family == "exponential":
        sweep_gammas = np.round(np.arange(-0.10, 0.501, 0.02), 2)
    else:
        sweep_gammas = np.array([0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50.0])
    sweep_gammas = np.union1d(sweep_gammas, [gamma])  # your own gamma is always one of the points
    frontier = risk_frontier(family, sweep_gammas, p_win, N)
    return frontier, pmf, pmf_neutral


@app.cell(hide_code=True, expand_output=True)
def _(
    N,
    U,
    U_inv,
    family,
    family_radio,
    frontier,
    gamma,
    gamma_control,
    p_slider,
    p_win,
    pmf,
    pmf_neutral,
):
    _neutral = 0 if family == "exponential" else 1
    _points = []
    for _i, _p in enumerate(frontier):
        _g0, _g1 = _p["gamma_lo"], _p["gamma_hi"]
        _label = f"γ = {_g0:g}" if _g0 == _g1 else f"γ = {_g0:g} to {_g1:g}"
        _is_neutral = _g0 <= _neutral <= _g1
        if _g0 <= gamma <= _g1:
            _kind, _caption = "selected", _label + (": same law as risk neutral" if _is_neutral else "")
        elif _is_neutral:
            _kind, _caption = "risk neutral", "risk neutral"
        else:
            _kind, _caption = "other attitudes", ""
        _points.append({**_p, "order": _i + 1, "kind": _kind, "label": _label, "caption": _caption})

    _y = np.arange(len(pmf)) / UNIT
    _own, _ref = law_summary(pmf), law_summary(pmf_neutral)
    _own["ce"], _ref["ce"] = float(U_inv(pmf @ U(_y))), float(U_inv(pmf_neutral @ U(_y)))
    _tiles = mo.vstack(
        [
            mo.stat(
                value=f"{_own[_key]:{_fmt}}",
                label=_name,
                caption=f"risk-neutral policy: {_ref[_key]:{_fmt}}",
                bordered=True,
            )
            for _name, _key, _fmt in [
                ("Mean total cost", "mean", ".1f"),
                ("Standard deviation", "std", ".1f"),
                ("99% quantile", "q99", ".1f"),
                ("Certainty equivalent under U", "ce", ".1f"),
            ]
        ],
        gap=0.5,
    )
    _attitude = (
        "risk neutral" if gamma == _neutral else "risk averse" if gamma > _neutral else "risk seeking"
    )
    _name = f"{family} utility, $\\gamma = {gamma:g}$"
    fig_frontier = frontier_chart(_points, width=470, height=300)
    fig_laws = distribution_chart(
        [("Your gambler", pmf, GOLD), ("Risk-neutral gambler", pmf_neutral, INK)], width=880
    )
    mo.vstack(
        [
            mo.hstack(
                [family_radio, gamma_control, p_slider],
                justify="start",
                gap=2,
            ),
            mo.md(
                f"$N = {N}$ games with $p = {p_win:g}$. Your gambler is **{_attitude}** ({_name})."
            ),
            mo.hstack(
                [fig_frontier, _tiles],
                widths=[2.2, 1],
                align="center",
                gap=2,
            ),
            fig_laws,
        ],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **What to look for.**

    - The risk-neutral gambler has the lowest mean. A different attitude matters only if it changes the policy; parameters that lead to the same policy share one point. When the policy does change on a favorable game, a risk-averse gambler pays a higher mean for a smaller spread.
    - In the histograms the risk-neutral gambler stakes the cap in every favorable game, so the total cost is spread widely. The risk-averse gambler stakes less and the law contracts around a slightly higher mean.
    - With $p < \tfrac12$ the risk-neutral gambler does not play at all and the total cost is the constant $NK$. With $p = \tfrac12$ every policy has the same mean $NK$, and the attitude only changes the spread.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Discounted infinite horizon: the sandwich

    ### 2.1 The operator and its a priori bounds

    With a discount factor $\beta < 1$ the state needs one more component, the current discount level $z = \beta^k$. With $V_\infty(y, z) = \inf_\sigma \mathbb{E}^\sigma[U(z\,C^\infty_\beta + y)]$ the operator of the casino is

    $$
    (Tv)(y, z) = \min_{a} \Bigl\{ p\, v\bigl(y + z(K - a),\, \beta z\bigr) + (1 - p)\, v\bigl(y + z(K + a),\, \beta z\bigr) \Bigr\} .
    $$

    $T$ is monotone but not a contraction, so Banach's theorem is not available. Bounded costs give the a priori bounds $\underline{b} \le V_\infty \le \bar{b}$ with

    $$
    \underline{b}(y, z) = U\Bigl(y + \frac{z\,\underline{c}}{1-\beta}\Bigr),
    \qquad
    \bar{b}(y, z) = U\Bigl(y + \frac{z\,\bar{c}}{1-\beta}\Bigr).
    $$

    This is where the table fee and the cap are needed: without them $\underline{c} > 0$ and $\bar{c} < \infty$ fail.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.2 Exponential utility: an exact reduction

    The discounted cost $y$ no longer lives on a lattice, so a table over $(y, z)$ would need interpolation. For the exponential utility the $y$-dependence factors out. By Corollary 3(c), $V_\infty(y, z) = e^{\gamma y} h(z)$ with

    $$
    h(z) = \min_{a}\; e^{\gamma z K} \bigl\{ p\, e^{-\gamma z a} + (1 - p)\, e^{\gamma z a} \bigr\}\, h(\beta z),
    $$

    and from $z = 1$ only the levels $z = \beta^k$ are ever visited. Evaluating $(T^n b)(0, 1)$ is therefore a backward pass over $k = n-1, \dots, 0$ that starts from $b$ at $z = \beta^n$. The code iterates $W = \gamma h > 0$, so that the certainty equivalent is $\tfrac1\gamma \log W$.

    The minimization is the one of Section 1.3 with $\gamma$ replaced by $\gamma z$. For a risk-averse gambler the optimal stake at level $z = \beta^k$ is therefore

    $$
    a^*(\beta^k) = \frac{1}{2\gamma\beta^k} \log\frac{p}{1-p}, \quad\text{cut off at } \bar{a}:
    $$

    the formula of Figure 3 with the **effective risk parameter $\gamma\beta^k$**. The paper remarks that its Figure 3 stake does not depend on $\beta$; there the stake is measured in discounted units. The same is true here of the discounted exposure $\beta^k a^*(\beta^k)$, which is constant until the cap binds, while the nominal stake $a^*$ grows.
    """)


@app.function
def discounted_exp_backward(gamma, beta, p, n, tail):
    """Backward pass for the exponential utility (Corollary 3(c)), gamma > 0.

    Works with W(z) = gamma * h(z) > 0 and starts at z = beta^n from the terminal
    function U(z * tail): tail = 0 gives T^n U, tail = c_low / (1 - beta) gives
    T^n b_low, and so on.

    Returns the certainty equivalent at z = 1 and the minimizing stakes rules[k] at z = beta^k.
    """
    W = np.exp(gamma * beta**n * tail)
    rules = np.zeros(n)
    for k in range(n - 1, -1, -1):
        z = beta**k
        q = (
            np.exp(gamma * z * FEE)
            * (p * np.exp(-gamma * z * STAKES) + (1 - p) * np.exp(gamma * z * STAKES))
            * W
        )
        best = q.argmin()
        rules[k] = refine_minimizer(q[:, None], np.array([best]))[0]  # for plotting
        W = q[best]
    return float(np.log(W) / gamma), rules


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.3 Theorems 3 and 5: squeezing the fixed point

    **Theorems 3 and 5.** $V_\infty$ is the unique fixed point of $T$ between $\underline{b}$ and $\bar{b}$, and

    $$
    T^n U \uparrow V_\infty, \qquad T^n \underline{b} \uparrow V_\infty, \qquad T^n \bar{b} \downarrow V_\infty .
    $$

    A minimizer $f^*$ of $V_\infty$ gives an optimal policy that is **stationary on the extended state space**: stake $f^*(y_k, \beta^k)$ in game $k$.

    The three sequences differ only in the terminal function of the backward pass: tail $\bar{c}/(1-\beta)$ for $\bar{b}$, tail $\underline{c}/(1-\beta)$ for $\underline{b}$, and tail $0$ for $U$. The risk-neutral policy is explicit: stake $\bar{a}$ in every game if $p > \tfrac12$ and nothing otherwise, at an expected discounted cost of $\bigl(K - \bar{a}\,(2p-1)^+\bigr)/(1-\beta)$. To compare like with like, the display below also gives the certainty equivalent of that policy under the chosen utility, $\sum_k \bigl[\beta^k K + \tfrac1\gamma \log\bigl(p\,e^{-\gamma\beta^k\bar{a}} + (1-p)\,e^{\gamma\beta^k\bar{a}}\bigr)\bigr]$.
    """)


@app.cell(hide_code=True)
def _():
    beta_slider = mo.ui.slider(
        0.80, 0.95, step=0.01, value=0.90, label=r"Discount factor $\beta$", show_value=True
    )
    gamma_disc_slider = mo.ui.slider(
        steps=[0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5],
        value=0.1,
        label=r"Risk parameter $\gamma$ (exponential)",
        show_value=True,
    )
    p_disc_slider = mo.ui.slider(
        0.50, 0.95, step=0.05, value=0.6, label="Success probability $p$", show_value=True
    )
    return beta_slider, gamma_disc_slider, p_disc_slider


@app.cell
def _(beta_slider, gamma_disc_slider, p_disc_slider):
    beta = beta_slider.value
    gamma_disc = gamma_disc_slider.value
    p_disc = round(p_disc_slider.value, 2)
    n_sandwich = 60

    tail_low, tail_bar = (FEE - MAX_STAKE) / (1 - beta), (FEE + MAX_STAKE) / (1 - beta)
    # Certainty equivalents U^{-1}((T^n b)(0, 1)) for the three starting functions.
    sandwich = {
        name: np.array(
            [discounted_exp_backward(gamma_disc, beta, p_disc, n, tail)[0] for n in range(n_sandwich + 1)]
        )
        for name, tail in [("upper", tail_bar), ("lower", tail_low), ("utility", 0.0)]
    }
    # A long backward pass gives V_infinity and the optimal stake at every level z = beta^k.
    ce_limit, rules_disc = discounted_exp_backward(gamma_disc, beta, p_disc, 600, tail_low)
    # The risk-neutral policy: its expected discounted cost, and its certainty equivalent under U.
    _stake = MAX_STAKE if p_disc > 0.5 else 0.0
    _z = beta ** np.arange(600)
    cost_neutral_disc = (FEE - _stake * (2 * p_disc - 1)) / (1 - beta)
    ce_neutral_disc = float(
        np.sum(
            _z * FEE
            + np.log(p_disc * np.exp(-gamma_disc * _z * _stake) + (1 - p_disc) * np.exp(gamma_disc * _z * _stake))
            / gamma_disc
        )
    )
    return (
        beta,
        ce_limit,
        ce_neutral_disc,
        cost_neutral_disc,
        gamma_disc,
        n_sandwich,
        p_disc,
        rules_disc,
        sandwich,
    )


@app.cell(hide_code=True, expand_output=True)
def _(
    beta,
    beta_slider,
    ce_limit,
    ce_neutral_disc,
    cost_neutral_disc,
    gamma_disc,
    gamma_disc_slider,
    n_sandwich,
    p_disc,
    p_disc_slider,
    rules_disc,
    sandwich,
):
    _k = np.arange(40)
    _formula = np.clip(
        np.log(p_disc / (1 - p_disc)) / (2 * gamma_disc * beta**_k), 0.0, MAX_STAKE
    )
    _neutral = np.full(len(_k), float(MAX_STAKE) if p_disc > 0.5 else 0.0)
    fig_stake_by_level = family_chart(
        [
            ("optimal stake (value iteration)", _k, rules_disc[: len(_k)], NAVY, [1, 0]),
            ("discounted exposure βᵏ × stake", _k, beta**_k * rules_disc[: len(_k)], TEAL, [7, 4]),
            ("risk-neutral stake", _k, _neutral, INK, [2, 3]),
        ],
        x_title="game k   (discount level z = βᵏ)",
        y_title="chips",
        title="Optimal stake along the discount levels",
        subtitle="Circles: the Figure 3 formula with γβᵏ, shown for every third game",
        y_domain=[-0.4, MAX_STAKE + 0.6],
        x_domain=[-0.5, len(_k) - 0.5],
        markers=[(_k[::3], _formula[::3], ROSE)],
        open_markers=True,
        legend_columns=3,
        width=860,
        height=250,
    )
    fig_sandwich = sandwich_chart(sandwich, ce_limit, beta)
    _gap = sandwich["upper"] - sandwich["lower"]
    _n_tol = int(np.argmax(_gap < 1e-2)) if (_gap < 1e-2).any() else None
    _note = (
        f"The two bounds agree to within $10^{{-2}}$ after $n = {_n_tol}$ iterations."
        if _n_tol is not None
        else f"After {n_sandwich} iterations the bounds still differ by {_gap[-1]:.2f}."
    )
    mo.vstack(
        [
            mo.hstack([beta_slider, gamma_disc_slider, p_disc_slider], justify="start", gap=2),
            mo.md(
                f"$\\beta = {beta:.2f}$, $\\gamma = {gamma_disc:g}$, $p = {p_disc:g}$: "
                f"$J_\\infty = {ce_limit:.2f}$. The risk-neutral policy has certainty equivalent "
                f"{ce_neutral_disc:.2f} under this utility (its expected cost is {cost_neutral_disc:.2f}). {_note}"
            ),
            fig_sandwich,
            fig_stake_by_level,
        ],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **What to look for.**

    - **Squeeze.** The picture on the slide is now a computation: $T^n\bar{b}$ decreases, $T^n\underline{b}$ and $T^nU$ increase, and the shaded band between the bounds closes on $V_\infty$. On the log scale the gap is a straight line: it shrinks by a factor $\beta$ per iteration, so a larger $\beta$ slows the squeeze down. The gap is a computable error bound, and it is what proves uniqueness of the fixed point.
    - **Stake.** On a favorable game the optimal policy is **not stationary**: the nominal stake grows from game to game until it reaches the cap. (With a small $\gamma$ or a large $p$ it is at the cap from the start; on a fair game it is zero throughout.) At level $z = \beta^k$ the remaining cost is scaled by $z$, so the gambler acts with the risk parameter $\gamma\beta^k$, starts out cautious and ends up like the risk-neutral gambler. The dashed curve is the discounted exposure $\beta^k a^*$: it stays constant while the stake is interior, which is the paper's remark that the Figure 3 stake does not depend on $\beta$, and decays once the cap binds. The rule is stationary only as a function of the extended state, which is what Theorem 3(b) says.
    - **Policy improvement (Theorem 4).** Howard's algorithm also works on the extended state space, but here it has nothing to do: $(LV_f)(y, z, a) = e^{\gamma y}\,e^{\gamma z K}\bigl(p\,e^{-\gamma z a} + (1-p)\,e^{\gamma z a}\bigr)\,h_f(\beta z)$, and the minimizing stake does not depend on $h_f$. Starting from any stationary rule, one improvement step returns the optimal rule, because independent games and an exponential utility decouple the stages.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.4 Power utility: the rule depends on both new coordinates

    With the exponential utility the accumulated cost drops out and only the discount level $z$ is left. A power utility keeps both: by Theorem 3 the optimal rule is $f^*(y, z)$, a function of the discounted cost paid so far and of the discount level. This is the one place in the notebook where the full extended state space $\hat{E}$ is needed.

    The discounted cost $y$ does not live on a lattice any more, so this computation is the only **approximate** one in the notebook. It runs the recursion of Theorem 2 backwards from a far horizon,

    $$
    v_k(y) = \min_{a} \Bigl\{ p\, v_{k+1}\bigl(y + \beta^k (K - a)\bigr) + (1 - p)\, v_{k+1}\bigl(y + \beta^k (K + a)\bigr) \Bigr\},
    \qquad v_n(y) = \underline{b}(y, \beta^n),
    $$

    on a grid for $y \in [0, \bar{c}/(1-\beta)]$ with linear interpolation between grid points. Starting from $\underline{b}$ at $n = 120$ instead of at infinity changes the value by at most $\beta^{n}(\bar{c} - \underline{c})/(1-\beta)$ chips, the sandwich bound of Section 2.3.
    """)


@app.function
def discounted_power_rules(gamma, beta, p, n_games=40, horizon=120, dy=0.25):
    """Approximate optimal stakes of the discounted problem with power utility.

    Backward induction over the games k = horizon - 1, ..., 0 on a grid for the discounted cost y
    with step dy, linear interpolation between grid points, started from the lower bound b_low.

    Returns the grid, the stakes rules[k, i] at game k < n_games and cost y[i], and the
    certainty equivalent at the start.
    """
    U, U_inv = utility("power", gamma)
    y = np.arange(0.0, (FEE + MAX_STAKE) / (1 - beta) + dy, dy)
    # The value is stored as a certainty equivalent, U^{-1}(v): that function of y is nearly
    # linear, so linear interpolation is far more accurate on it than on v itself.
    ce = y + beta**horizon * (FEE - MAX_STAKE) / (1 - beta)  # b_low at z = beta^horizon
    rules = np.zeros((n_games, len(y)))
    for k in range(horizon - 1, -1, -1):
        z = beta**k
        q = np.stack(
            [
                p * U(np.interp(y + z * (FEE - a), y, ce)) + (1 - p) * U(np.interp(y + z * (FEE + a), y, ce))
                for a in STAKES
            ]
        )
        best = q.argmin(axis=0)
        if k < n_games:
            rules[k] = STAKES[best]
        ce = U_inv(q[best, np.arange(len(y))])
    return y, rules, float(ce[0])


@app.cell(hide_code=True)
def _():
    gamma_power_disc_slider = mo.ui.slider(
        steps=[2, 5, 10, 15, 20, 30, 50],
        value=15,
        label=r"Risk parameter $\gamma$ (power)",
        show_value=True,
    )
    return (gamma_power_disc_slider,)


@app.cell
def _(beta, gamma_power_disc_slider, p_disc):
    gamma_power_disc = gamma_power_disc_slider.value
    y_disc, rules_power_disc, ce_power_disc = discounted_power_rules(gamma_power_disc, beta, p_disc)
    return ce_power_disc, gamma_power_disc, rules_power_disc, y_disc


@app.cell(hide_code=True, expand_output=True)
def _(
    beta,
    beta_slider,
    ce_power_disc,
    gamma_power_disc,
    gamma_power_disc_slider,
    p_disc,
    p_disc_slider,
    rules_power_disc,
    y_disc,
):
    fig_power_discounted = level_map(
        y_disc,
        rules_power_disc,
        beta,
        title=f"Optimal stake f*(y, βᵏ), power utility with γ = {gamma_power_disc:g}",
        subtitle="Over (game, discounted cost paid so far), on the states that can be reached",
        width=860,
        height=300,
    )
    mo.vstack(
        [
            mo.hstack([gamma_power_disc_slider, beta_slider, p_disc_slider], justify="start", gap=2),
            mo.md(
                f"$\\beta = {beta:.2f}$, $p = {p_disc:g}$: the certainty equivalent at the start is "
                f"about {ce_power_disc:.1f} chips."
            ),
            fig_power_discounted,
        ],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **What to look for.**

    - The color changes **along a column and along a row**. Up a column, more has been paid, the coefficient $(\gamma - 1)/y$ is smaller and the stake larger, as in Section 1.4. Along a row, later games are discounted more, the same stake moves the total less, and the gambler stakes more, as in Section 2.3. Neither coordinate can be dropped.
    - The reachable costs form a cone that levels off at $\bar{c}/(1-\beta)$: the discounted total is bounded, which is what makes the a priori bounds $\underline{b}$ and $\bar{b}$ possible.
    - On a fair or unfavorable game the map is zero everywhere.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Average cost: power utility collapses to the risk-neutral problem

    ### 3.1 The criterion and stationary policies

    For the long-run criterion the paper considers

    $$
    J_\sigma = \limsup_{n\to\infty} \frac1n\, U^{-1}\Bigl(\mathbb{E}^\sigma\bigl[U(C^n)\bigr]\Bigr),
    \qquad J = \inf_\sigma J_\sigma .
    $$

    A stationary policy of the casino is a constant stake $a$. The games are then independent and identically distributed, so by the law of large numbers

    $$
    \frac{C^n}{n} \longrightarrow g_a = K - a\,(2p - 1) \quad\text{almost surely.}
    $$

    The risk-neutral optimum is immediate: stake the cap $\bar{a}$ if $p > \tfrac12$, nothing if $p < \tfrac12$.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.2 Theorem 6: for a fixed stationary policy, every power utility has the same limit

    The power utility is positively homogeneous, so the factor $1/n$ moves inside: $J_\sigma = \limsup_n U^{-1}\bigl(\mathbb{E}^\sigma[U(C^n/n)]\bigr)$, the $L^\gamma$ mean of the average cost $C^n/n$ (a norm for $\gamma \ge 1$).

    **Theorem 6.** Let $\pi$ be a stationary policy whose chain is positive Harris recurrent. Then $C^n/n \to g_\pi$ almost surely, so by dominated convergence $J_\pi = g_\pi$ **for every** $\gamma > 0$: the long-run certainty equivalent of a *fixed* policy is its risk-neutral average cost.

    To watch this happen, use that under a constant stake $a$ the total cost is $C^n = nK - a\,(2B_n - n)$, where $B_n \sim \mathrm{Bin}(n, p)$ counts the wins. The law of $C^n$ is therefore explicit, and $\tfrac1n \bigl(\mathbb{E}[(C^n)^\gamma]\bigr)^{1/\gamma}$ is a finite sum. The logarithmic utility fits in as $\gamma = 0$, with the geometric mean $\tfrac1n \exp(\mathbb{E}[\log C^n])$.
    """)


@app.function
def binomial_pmfs(p, n_max):
    """pmfs[n][b] = P(B_n = b) for n = 0, ..., n_max, by convolving one game at a time."""
    pmfs = [np.array([1.0])]
    for _ in range(n_max):
        pmfs.append(np.convolve(pmfs[-1], [1 - p, p]))
    return pmfs


@app.function
def power_ce(wins_pmf, stakes, gamma):
    """(1/n) U^{-1}(E[U(C^n)]) for each constant stake, given the law of the number of wins.

    gamma > 0 is a power utility; gamma = 0 stands for the logarithm.
    """
    n = len(wins_pmf) - 1
    wins = np.arange(n + 1)
    cost = n * FEE - np.multiply.outer(np.asarray(stakes, dtype=float), 2 * wins - n)  # C^n
    if gamma == 0:  # geometric mean
        return np.exp(np.log(cost) @ wins_pmf) / n
    return (cost**gamma @ wins_pmf) ** (1.0 / gamma) / n


@app.cell(hide_code=True)
def _():
    p_avg_slider = mo.ui.slider(
        0.50, 0.90, step=0.05, value=0.6, label="Success probability $p$", show_value=True
    )
    stake_slider = mo.ui.slider(
        0, MAX_STAKE, step=0.5, value=MAX_STAKE, label="Constant stake $a$", show_value=True
    )
    n_avg_slider = mo.ui.slider(
        steps=[1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300],
        value=5,
        label="Horizon $n$",
        show_value=True,
    )
    return n_avg_slider, p_avg_slider, stake_slider


@app.cell
def _(p_avg_slider):
    p_avg = round(p_avg_slider.value, 2)
    n_max = 300
    power_gammas = [1, 2, 4, 8]

    g_stake = FEE - STAKES * (2 * p_avg - 1)  # the limit g_a of every constant stake
    wins_pmfs = binomial_pmfs(p_avg, n_max)  # law of the number of wins after n games
    return g_stake, n_max, p_avg, power_gammas, wins_pmfs


@app.cell(hide_code=True, expand_output=True)
def _(n_max, p_avg, p_avg_slider, power_gammas, stake_slider, wins_pmfs):
    _a = stake_slider.value
    _path = lambda _g: [power_ce(wins_pmfs[_n], [_a], _g)[0] for _n in range(1, n_max + 1)]
    _series = [(f"γ = {_g}", _path(_g), SERIES[_i]) for _i, _g in enumerate(power_gammas)]
    _series.append(("log", _path(0), MUTED))
    _limit = FEE - _a * (2 * p_avg - 1)
    fig_convergence = convergence_chart(
        _series,
        limit=_limit,
        limit_label=f"average cost g = K - a(2p - 1) = {_limit:.2f}",
        title="Theorem 6: power and log utilities converge to the mean cost",
        subtitle=f"Constant stake {_a:g}, p = {p_avg:g}. Shaded band: the limit g",
        width=820,
    )
    mo.vstack(
        [
            mo.hstack([p_avg_slider, stake_slider], justify="start", gap=2),
            fig_convergence,
        ],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.3 Theorem 7: the risk-neutral optimal policy is optimal

    **Theorem 7.** Let $\gamma \ge 1$ and suppose the MDP is positive Harris recurrent, that is, the state process is positive Harris recurrent under every stationary policy. Then a stationary policy $f^*$ that is optimal for the risk-neutral average cost is optimal for $J$. By Theorem 6, $J_{f^*} = g^*$; the rest is one line of Jensen for the convex $U$: for any policy $\sigma$,

    $$
    J_{f^*} = g^* \;\le\; \limsup_{n} \mathbb{E}^\sigma\Bigl[\frac{C^n}{n}\Bigr] \;\le\; \limsup_{n} U^{-1}\Bigl(\mathbb{E}^\sigma\Bigl[U\Bigl(\frac{C^n}{n}\Bigr)\Bigr]\Bigr) = J_\sigma .
    $$

    For the casino, whose outcome chain is recurrent under every policy, this says: in the long run every power-utility gambler with $\gamma \ge 1$ should stake the cap on a favorable game, however risk averse. Jensen points the other way for concave $U$, which is why the theorem does not cover $\gamma < 1$ or the logarithm.

    ### 3.4 Contrast: the exponential utility

    For the exponential utility and independent games the certainty equivalent is additive, so the per-game value does not depend on $n$ at all:

    $$
    \frac{1}{\gamma n} \log \mathbb{E}\bigl[e^{\gamma C^n}\bigr] = K + \frac1\gamma \log\bigl( p\, e^{-\gamma a} + (1 - p)\, e^{\gamma a} \bigr) .
    $$

    This is the classical risk-sensitive average cost of Howard and Matheson. It depends on $\gamma$, and for $\gamma > 0$ it is minimized by the stake of Figure 3, $a^* = \tfrac{1}{2\gamma}\log\tfrac{p}{1-p}$ cut off at $\bar{a}$, which lies below the cap unless $\gamma$ is small or $p$ is large.
    """)


@app.function
def exponential_ce(p, stake, gamma):
    """Certainty equivalent per game of a constant stake under the exponential utility (any n)."""
    return FEE + np.log(p * np.exp(-gamma * stake) + (1 - p) * np.exp(gamma * stake)) / gamma


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.5 Example for Theorem 7: the best constant stake as the horizon grows

    Take a favorable game and compare the constant stakes. For each utility, find the stake that minimizes the certainty equivalent per game over $n$ games, and let $n$ grow.

    - **Power utility.** For small $n$ a risk-averse gambler prefers a small stake. As $n$ grows the best stake moves to the cap $\bar{a}$, the risk-neutral optimum, for every $\gamma \ge 1$: this is Theorem 7 at work.
    - **Exponential utility.** The best stake does not depend on $n$ and stays at the Figure 3 amount. Theorem 7 has no counterpart here.

    The chart shows the whole curves for one horizon $n$; the table below it lists the best stakes for several horizons at once.
    """)


@app.cell(hide_code=True, expand_output=True)
def _(g_stake, n_avg_slider, p_avg, p_avg_slider, power_gammas, wins_pmfs):
    _n = n_avg_slider.value
    _exp_gammas = [0.02, 0.05, 0.1, 0.3]
    _exp_curves = [
        (f"γ = {_g}", exponential_ce(p_avg, STAKES, _g), SERIES[_i]) for _i, _g in enumerate(_exp_gammas)
    ]
    _power_curves = [
        (f"γ = {_g}", power_ce(wins_pmfs[_n], STAKES, _g), SERIES[_i]) for _i, _g in enumerate(power_gammas)
    ]
    # One vertical range for both panels, wide enough for every curve.
    _values = np.concatenate([_c for _, _c, _ in _power_curves + _exp_curves] + [g_stake])
    _y_domain = [float(_values.min()) - 0.4, float(_values.max()) + 0.4]
    fig_average_power = stake_curve_chart(
        STAKES,
        _power_curves,
        [("limit for every γ", g_stake, MUTED)],
        y_domain=_y_domain,
        title=f"Power utility, horizon n = {_n}",
        subtitle="Shaded band: the limit K - a(2p - 1). Rings: best stake",
    )
    fig_average_exponential = stake_curve_chart(
        STAKES,
        _exp_curves,
        [],
        y_domain=_y_domain,
        title="Exponential utility, every horizon n",
        subtitle="The curves do not move. Rings: best stake",
    )
    _best = int(MAX_STAKE if p_avg > 0.5 else 0)

    # Best constant stake for several horizons: the content of Theorem 7 in numbers.
    def _argmin(values):
        return "any" if np.ptp(values) < 1e-9 else f"{STAKES[int(np.argmin(values))]:g}"

    _horizons = [1, 5, 20, 100, 300]
    _rows = [
        f"| Power, $\\gamma = {_g}$ | "
        + " | ".join(_argmin(power_ce(wins_pmfs[_m], STAKES, _g)) for _m in _horizons)
        + f" | {_best if p_avg != 0.5 else 'any'} |"
        for _g in power_gammas
    ] + [
        f"| Exponential, $\\gamma = {_g}$ | "
        + " | ".join([_argmin(exponential_ce(p_avg, STAKES, _g))] * (len(_horizons) + 1))
        + " |"
        for _g in _exp_gammas
    ]
    _table = mo.md(
        "\n".join(
            [
                "| Best constant stake | " + " | ".join(f"$n = {_m}$" for _m in _horizons) + " | $n \\to \\infty$ |",
                "|---|" + "---|" * (len(_horizons) + 1),
                *_rows,
            ]
        )
    )
    mo.vstack(
        [
            mo.hstack([p_avg_slider, n_avg_slider], justify="start", gap=2),
            mo.hstack(
                [fig_average_power, fig_average_exponential], justify="space-between", align="start"
            ),
            mo.md(
                f"With $p = {p_avg:g}$ the risk-neutral optimum is the stake ${_best}$ "
                f"with $g^* = {g_stake.min():.2f}$."
            ),
            _table,
        ],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **What to look for.**

    - Take a favorable game and drag $n$ up. On the left the four curves fall onto the shaded band, the line $K - a(2p-1)$, and all four rings move to the cap. For short horizons a risk-averse gambler stakes little (Part 1); in the long run the attitude does not matter: this is Theorem 7. On a fair or unfavorable game the risk-neutral optimum is to stake nothing, and the rings stay at zero.
    - On the right nothing moves, and the best stake stays where the Figure 3 formula puts it, at the cap only if $\gamma$ is small enough. The exponential utility keeps its risk sensitivity under averaging, because it compounds multiplicatively; the power utility only sees the law of large numbers.
    - The plot compares constant stakes only. Theorem 7 is stronger: the cap is optimal among *all* history-dependent policies.
    - The same collapse appears along the vanishing discount route (Theorem 8): $(1-\beta)\,U^{-1}\bigl(\mathbb{E}[U(C^\infty_\beta)]\bigr) \to g$ as $\beta \uparrow 1$, which fails in the classical exponential setting.

    ## References

    - N. Bäuerle and U. Rieder (2014). More risk-sensitive Markov decision processes. *Mathematics of Operations Research* 39(1), 105-120.
    - R. A. Howard and J. E. Matheson (1972). Risk-sensitive Markov decision processes. *Management Science* 18(7), 356-369.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Appendix: chart helpers

    The cells below only draw. They are collapsed by default and contain no mathematics.
    """)


@app.function(hide_code=True)
def fitted_title(title, subtitle, width):
    """Chart title and subtitle, wrapped so that neither is wider than the plot.

    Vega does not wrap titles: a long subtitle would make the whole chart wider than its plot
    and push a neighbouring chart off the page.
    """
    import textwrap

    return alt.Title(
        textwrap.wrap(title, max(int(width / 8.4), 20)),
        subtitle=textwrap.wrap(subtitle, max(int(width / 6.6), 28)),
    )


@app.function(hide_code=True)
def hover_points(chart, tooltip):
    """Invisible, generously sized points that give a line chart a hover target."""
    return chart.mark_point(size=220, opacity=0, clip=True).encode(tooltip=tooltip)


@app.function(hide_code=True)
def game_chart():
    """The two possible costs of one game for every stake: K - a after a win, K + a after a loss."""
    outcomes = ["win", "lose", "no stake: win = lose"]
    records = [{"stake": 0, "cost": FEE, "outcome": outcomes[2], "low": FEE, "high": FEE}] + [
        {"stake": a, "cost": FEE - sign * a, "outcome": name, "low": FEE - a, "high": FEE + a}
        for a in range(1, MAX_STAKE + 1)
        for sign, name in [(1, "win"), (-1, "lose")]
    ]
    base = alt.Chart(alt.InlineData(values=records)).encode(
        x=alt.X("stake:Q", title="stake a", axis=alt.Axis(tickMinStep=1, grid=False)),
    )
    spans = base.mark_rule(color=RULE, strokeWidth=3).encode(y="low:Q", y2="high:Q")
    dots = base.mark_point(filled=True, size=90, opacity=1).encode(
        y=alt.Y("cost:Q", title="cost of the game", scale=alt.Scale(domain=[0, FEE + MAX_STAKE + 1])),
        color=alt.Color("outcome:N", scale=alt.Scale(domain=outcomes, range=[TEAL, ROSE, INK])),
        tooltip=[alt.Tooltip("stake:Q"), alt.Tooltip("outcome:N"), alt.Tooltip("cost:Q")],
    )
    return (spans + dots).properties(
        width=380, height=200, title=fitted_title("Cost of one game", "A larger stake widens the gamble", 380)
    )


@app.function(hide_code=True)
def family_chart(
    series,
    x_title,
    y_title,
    title,
    subtitle,
    y_domain,
    reference=None,
    x_domain=None,
    step=False,
    markers=None,
    open_markers=False,
    legend_columns=3,
    width=390,
    height=280,
):
    """One curve per risk parameter, in the style of the figures of the paper.

    series is a list of (name, x values, y values, color, dash pattern). Curves that coincide
    everywhere are drawn once, under a joint name, so that no curve hides another one and every
    curve is drawn at its true position. reference is (value, "x" or "y"): a dotted rule.
    markers is a list of (x values, y values, color): points from an independent check.
    """
    merged = []
    for name, xs, ys, color, dash in series:
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        for item in merged:
            same = np.allclose(np.interp(xs, item[1], item[2]), ys, atol=0.03) and np.allclose(
                np.interp(item[1], xs, ys), item[2], atol=0.03
            )
            if same:
                item[0] += "  &  " + name
                break
        else:
            merged.append([name, xs, ys, color, dash])
    names = [name for name, _, _, _, _ in merged]
    records = [
        {"series": name, "x": float(x), "y": float(y)} for name, xs, ys, _, _ in merged for x, y in zip(xs, ys)
    ]
    y_scale = alt.Scale(domain=y_domain, nice=False)
    base = alt.Chart(alt.InlineData(values=records)).encode(
        x=alt.X(
            "x:Q",
            title=x_title,
            scale=alt.Scale(domain=x_domain, nice=False) if x_domain else alt.Scale(zero=False, nice=False),
        ),
        y=alt.Y("y:Q", title=y_title, scale=y_scale, axis=alt.Axis(tickMinStep=1)),
        color=alt.Color(
            "series:N",
            scale=alt.Scale(domain=names, range=[color for _, _, _, color, _ in merged]),
            legend=alt.Legend(
                symbolType="stroke",
                columns=legend_columns,
                labelLimit=max(int(width / legend_columns) - 34, 90),
            ),
        ),
        strokeDash=alt.StrokeDash(
            "series:N", scale=alt.Scale(domain=names, range=[dash for _, _, _, _, dash in merged])
        ),
    )
    layers = []
    if reference is not None:
        value, axis = reference
        mark = alt.Chart(alt.InlineData(values=[{"v": value}])).mark_rule(
            color=MUTED, strokeWidth=1.4, strokeDash=[2, 3]
        )
        if axis == "y":
            layers.append(mark.encode(y=alt.Y("v:Q", scale=y_scale)))
        else:
            layers.append(mark.encode(x=alt.X("v:Q", scale=alt.Scale(zero=False, nice=False))))
    # Straight segments between the computed points: no interpolation that could invent values.
    layers.append(base.mark_line(clip=True, interpolate="step-after" if step else "linear"))
    for xs, ys, color in markers or []:
        dots = alt.InlineData(values=[{"x": float(x), "y": float(y)} for x, y in zip(xs, ys)])
        style = (
            dict(filled=False, size=75, strokeWidth=2, color=color)
            if open_markers
            else dict(filled=True, size=70, color=color, stroke="white", strokeWidth=1.2)
        )
        layers.append(
            alt.Chart(dots)
            .mark_point(opacity=1, clip=True, **style)
            .encode(
                x="x:Q",
                y=alt.Y("y:Q", scale=y_scale),
                tooltip=[
                    alt.Tooltip("x:Q", title=x_title, format=".3f"),
                    alt.Tooltip("y:Q", title="check: " + y_title, format=".3f"),
                ],
            )
        )
    tips = [
        alt.Tooltip("series:N", title="utility"),
        alt.Tooltip("x:Q", title=x_title, format=".3~f"),
        alt.Tooltip("y:Q", title=y_title, format=".3~f"),
    ]
    layers.append(hover_points(base, tips))
    return alt.layer(*layers).properties(
        width=width, height=height, title=fitted_title(title, subtitle, width)
    )


@app.function(hide_code=True)
def stake_map(policy, title, subtitle, width=380, height=300):
    """Optimal stake over (game k, accumulated cost y) on the reachable cone.

    policy[n - 1][j] is the stake index with n games to go at lattice point j. Runs of equal
    stakes in a column are merged into one rectangle.
    """
    N = len(policy)
    c_min, c_max = (FEE - MAX_STAKE) * UNIT, (FEE + MAX_STAKE) * UNIT
    records = []
    for k in range(N):
        rule = policy[N - k - 1][k * c_min : k * c_max + 1]
        cuts = np.flatnonzero(np.diff(rule)) + 1
        for start, end in zip(np.append(0, cuts), np.append(cuts, len(rule))):
            records.append(
                {
                    "k0": k - 0.5,
                    "k1": k + 0.5,
                    "game": k,
                    "y0": float(k * c_min + start - 0.5) / UNIT,
                    "y1": float(k * c_min + end - 0.5) / UNIT,
                    "from": float(k * c_min + start) / UNIT,
                    "to": float(k * c_min + end - 1) / UNIT,
                    "stake": float(STAKES[rule[start]]),
                }
            )
    return (
        alt.Chart(alt.InlineData(values=records))
        .mark_rect()
        .encode(
            x=alt.X(
                "k0:Q",
                title="game k",
                scale=alt.Scale(domain=[-0.5, N - 0.5], nice=False),
                axis=alt.Axis(grid=False, tickMinStep=1),
            ),
            x2="k1:Q",
            y=alt.Y(
                "y0:Q",
                title="accumulated cost y",
                scale=alt.Scale(domain=[0, (N - 1) * c_max / UNIT], nice=False),
            ),
            y2="y1:Q",
            color=alt.Color(
                "stake:Q",
                scale=alt.Scale(domain=[0, MAX_STAKE], range=["#D3E2F4", ACCENT, NAVY]),
                legend=alt.Legend(
                    title="stake",
                    type="gradient",
                    orient="right",
                    gradientLength=height - 40,
                    values=[0, 5, 10],
                ),
            ),
            tooltip=[
                alt.Tooltip("game:Q", title="game"),
                alt.Tooltip("from:Q", title="cost from"),
                alt.Tooltip("to:Q", title="to"),
                alt.Tooltip("stake:Q", title="optimal stake"),
            ],
        )
        .properties(width=width, height=height, title=fitted_title(title, subtitle, width))
    )


@app.function(hide_code=True)
def level_map(y, rules, beta, title, subtitle, width=860, height=300):
    """Optimal stake over (game k, discounted cost y) for the discounted problem.

    rules[k, i] is the stake at game k and cost y[i]. Only costs that can be reached after k
    games are drawn; runs of equal stakes in a column are merged into one rectangle.
    """
    dy = y[1] - y[0]
    c_min, c_max = FEE - MAX_STAKE, FEE + MAX_STAKE
    records = []
    for k in range(rules.shape[0]):
        paid = (1 - beta**k) / (1 - beta)  # sum of beta^j over the first k games
        first, last = int(np.ceil(c_min * paid / dy)), int(np.floor(c_max * paid / dy))
        rule = rules[k, first : last + 1]
        cuts = np.flatnonzero(np.diff(rule)) + 1
        for start, end in zip(np.append(0, cuts), np.append(cuts, len(rule))):
            records.append(
                {
                    "k0": k - 0.5,
                    "k1": k + 0.5,
                    "game": k,
                    "y0": float((first + start - 0.5) * dy),
                    "y1": float((first + end - 0.5) * dy),
                    "stake": float(rule[start]),
                }
            )
    return (
        alt.Chart(alt.InlineData(values=records))
        .mark_rect()
        .encode(
            x=alt.X(
                "k0:Q",
                title="game k   (discount level z = βᵏ)",
                scale=alt.Scale(domain=[-0.5, rules.shape[0] - 0.5], nice=False),
                axis=alt.Axis(grid=False, tickMinStep=1),
            ),
            x2="k1:Q",
            y=alt.Y(
                "y0:Q",
                title="discounted cost paid so far, y",
                scale=alt.Scale(domain=[0, c_max / (1 - beta)], nice=False),
            ),
            y2="y1:Q",
            color=alt.Color(
                "stake:Q",
                scale=alt.Scale(domain=[0, MAX_STAKE], range=["#D3E2F4", ACCENT, NAVY]),
                legend=alt.Legend(
                    title="stake",
                    type="gradient",
                    orient="right",
                    gradientLength=height - 40,
                    values=[0, 5, 10],
                ),
            ),
            tooltip=[
                alt.Tooltip("game:Q", title="game"),
                alt.Tooltip("y0:Q", title="cost from", format=".1f"),
                alt.Tooltip("y1:Q", title="to", format=".1f"),
                alt.Tooltip("stake:Q", title="optimal stake"),
            ],
        )
        .properties(width=width, height=height, title=fitted_title(title, subtitle, width))
    )


@app.function(hide_code=True)
def frontier_chart(points, width=300, height=240):
    """Mean against spread of the total cost, one point per distinct optimal law."""
    kinds = ["other attitudes", "risk neutral", "selected"]

    def padded(key, floor=None):
        values = [point[key] for point in points]
        pad = max(0.15 * (max(values) - min(values)), 1.0)
        low = min(values) - pad
        return [low if floor is None else max(low, floor), max(values) + pad]

    x_domain = padded("std", floor=0.0)
    middle = (x_domain[0] + x_domain[1]) / 2
    # Labels go on the side of the point that has room: to the left in the right half of the plot.
    records = [{**point, "side": "left" if point["std"] > middle else "right"} for point in points]
    base = alt.Chart(alt.InlineData(values=records)).encode(
        x=alt.X(
            "std:Q", title="standard deviation of total cost", scale=alt.Scale(domain=x_domain, nice=False)
        ),
        y=alt.Y("mean:Q", title="mean total cost", scale=alt.Scale(domain=padded("mean"), nice=False)),
    )
    path = base.mark_line(color=RULE, strokeWidth=2).encode(order="order:Q")
    dots = base.mark_point(filled=True, opacity=1, stroke="white", strokeWidth=1.5).encode(
        color=alt.Color("kind:N", scale=alt.Scale(domain=kinds, range=[ACCENT, INK, GOLD]), legend=None),
        size=alt.Size("kind:N", scale=alt.Scale(domain=kinds, range=[90, 190, 300]), legend=None),
        order=alt.Order("kind:N", sort="ascending"),
        tooltip=[
            alt.Tooltip("label:N", title="risk parameter"),
            alt.Tooltip("mean:Q", title="mean", format=".2f"),
            alt.Tooltip("std:Q", title="std. dev.", format=".2f"),
            alt.Tooltip("q99:Q", title="99% quantile"),
        ],
    )
    # Selected label above the point, risk-neutral label below it, so they never collide.
    labels = [
        base.transform_filter(f"datum.kind == '{kind}' && datum.side == '{side}'")
        .mark_text(align=align, dx=dx, dy=dy, fontSize=14, color=INK)
        .encode(text="caption:N")
        for kind, dy in [("selected", -13), ("risk neutral", 18)]
        for side, align, dx in [("right", "left", 13), ("left", "right", -13)]
    ]
    return alt.layer(path, dots, *labels).properties(
        width=width,
        height=height,
        title=fitted_title(
            "Mean against spread of the total cost",
            "One point per distinct optimal law. Gold: yours. Black: risk neutral",
            width,
        ),
    )


@app.function(hide_code=True)
def distribution_chart(laws, width=880, height=125):
    """Stacked histograms of the total cost on a shared axis, with mean and 99% quantile marked.

    laws is a list of (name, pmf, color). A law concentrated on one value is drawn as a thin
    bar at that value instead of filling a whole bin.
    """
    lows = [int(np.searchsorted(np.cumsum(pmf), 0.0005)) for _, pmf, _ in laws]
    highs = [int(np.searchsorted(np.cumsum(pmf), 0.9995)) for _, pmf, _ in laws]
    span = (max(highs) - min(lows)) / UNIT
    bin_width = 20 if span > 150 else 10 if span > 60 else 5  # chips
    step = bin_width * UNIT  # lattice points per bin
    # Bins are centred on multiples of the bin width, so a point mass sits in the middle of its bar.
    first = max(step * (min(lows) // step - 2) - step // 2, 0)
    last = step * (max(highs) // step + 3) + step // 2
    edges = np.arange(first, last, step)
    x_scale = alt.Scale(domain=[first / UNIT, last / UNIT], nice=False)

    bars = []
    for _, pmf, _ in laws:
        atom = int(pmf.argmax())
        if pmf[atom] > 0.9999:  # a deterministic cost
            bars.append([{"lo": atom / UNIT - 0.6, "hi": atom / UNIT + 0.6, "p": 1.0, "zero": 0}])
        else:
            padded = np.pad(pmf, (0, max(last - len(pmf), 0)))[:last]
            bars.append(
                [
                    {"lo": float(lo / UNIT), "hi": float((lo + step) / UNIT), "p": float(q), "zero": 0}
                    for lo, q in zip(edges, np.add.reduceat(padded, edges))
                ]
            )
    p_max = 1.3 * max(bar["p"] for law_bars in bars for bar in law_bars)
    y_scale = alt.Scale(domain=[0, p_max], nice=False)

    rows = []
    for index, ((name, pmf, color), law_bars) in enumerate(zip(laws, bars)):
        stats = law_summary(pmf)
        deterministic = len(law_bars) == 1
        last_row = index == len(laws) - 1
        rects = (
            alt.Chart(alt.InlineData(values=law_bars))
            .mark_rect(color=color, stroke="white", strokeWidth=1.5)
            .encode(
                x=alt.X(
                    "lo:Q",
                    scale=x_scale,
                    title=f"total cost over the horizon (bins of {bin_width} chips)" if last_row else None,
                    axis=alt.Axis(grid=False, labels=last_row),
                ),
                x2="hi:Q",
                y=alt.Y(
                    "p:Q",
                    scale=y_scale,
                    title="probability",
                    axis=alt.Axis(format="%", tickCount=3),
                ),
                y2="zero:Q",
                tooltip=[
                    alt.Tooltip("lo:Q", title="cost from"),
                    alt.Tooltip("hi:Q", title="to"),
                    alt.Tooltip("p:Q", title="probability", format=".2%"),
                ],
            )
        )
        if deterministic:
            notes = [{"x": stats["mean"], "text": f"always {stats['mean']:g}", "dash": True, "top": p_max}]
        else:
            notes = [
                {"x": stats["mean"], "text": f"mean {stats['mean']:.1f}", "dash": False, "top": p_max},
                {"x": stats["q99"], "text": f"99% quantile {stats['q99']:.1f}", "dash": True, "top": p_max},
            ]
        marks = alt.Chart(alt.InlineData(values=notes))
        rules = marks.mark_rule(color=INK, strokeWidth=1.5, opacity=0 if deterministic else 1).encode(
            x=alt.X("x:Q", scale=x_scale),
            strokeDash=alt.StrokeDash(
                "dash:N", scale=alt.Scale(domain=[False, True], range=[[1, 0], [4, 3]]), legend=None
            ),
        )
        # The mean is labelled to the left of its rule and the quantile to the right, so the
        # two labels cannot collide when the law is narrow.
        texts = [
            marks.transform_filter(condition)
            .mark_text(align=align, dx=dx, baseline="top", fontSize=14, color=INK)
            .encode(x=alt.X("x:Q", scale=x_scale), y=alt.Y("top:Q", scale=y_scale), text="text:N")
            for condition, align, dx in [("!datum.dash", "right", -6), ("datum.dash", "left", 6)]
        ]
        rows.append(
            alt.layer(rects, rules, *texts).properties(
                width=width, height=height, title=alt.Title(name, fontSize=15, color=INK, offset=6)
            )
        )
    return alt.vconcat(*rows, spacing=14)


@app.function(hide_code=True)
def sandwich_chart(sandwich, limit, beta, width=400, height=250):
    """Left: the three value-iteration sequences and the band between the bounds. Right: the gap."""
    names = ["from the upper bound", "from the lower bound", "from U"]
    keys = ["upper", "lower", "utility"]
    n = np.arange(len(sandwich["upper"]))
    ticks = list(range(0, len(n), 20))
    y_max = 1.06 * max(float(sandwich["upper"].max()), float(limit))  # every sequence in full
    y_scale = alt.Scale(domain=[0, y_max], nice=False)
    wide = alt.InlineData(
        values=[
            {"n": int(i), "lower": float(lo), "upper": float(up)}
            for i, lo, up in zip(n, sandwich["lower"], sandwich["upper"])
        ]
    )
    long = alt.InlineData(
        values=[
            {"n": int(i), "series": name, "value": float(v)}
            for name, key in zip(names, keys)
            for i, v in zip(n, sandwich[key])
        ]
    )
    band = (
        alt.Chart(wide)
        .mark_area(color=ACCENT, opacity=0.22)
        .encode(x="n:Q", y=alt.Y("lower:Q", scale=y_scale), y2="upper:Q")
    )
    lines = alt.Chart(long).encode(
        x=alt.X("n:Q", title="iterations n", axis=alt.Axis(values=ticks)),
        y=alt.Y("value:Q", title="certainty equivalent at the start state", scale=y_scale),
        color=alt.Color(
            "series:N",
            scale=alt.Scale(domain=names, range=[ROSE, SKY, TEAL]),
            legend=alt.Legend(symbolType="stroke"),
        ),
    )
    tips = [
        alt.Tooltip("series:N", title="sequence"),
        alt.Tooltip("n:Q", title="n"),
        alt.Tooltip("value:Q", title="certainty equivalent", format=".3f"),
    ]
    fixed = alt.Chart(alt.InlineData(values=[{"v": float(limit), "n": 0, "t": f"fixed point {limit:.2f}"}]))
    squeeze = (
        band
        + lines.mark_line(clip=True)
        + hover_points(lines, tips)
        + fixed.mark_rule(color=NAVY, strokeDash=[3, 3], strokeWidth=1.5).encode(y=alt.Y("v:Q", scale=y_scale))
        + fixed.mark_text(align="left", dx=6, dy=-9, fontSize=13, color=NAVY).encode(
            x="n:Q", y=alt.Y("v:Q", scale=y_scale), text="t:N"
        )
    ).properties(
        width=width,
        height=height,
        title=fitted_title("Value iteration from above and from below", "The band between the bounds closes", width),
    )

    gap = sandwich["upper"] - sandwich["lower"]
    gap_data = alt.InlineData(
        values=[{"n": int(i), "gap": float(g)} for i, g in zip(n, gap) if g > 1e-9]
    )
    # Grid lines at powers of ten only.
    visible = gap[gap > 1e-9]
    decades = [10.0**e for e in range(int(np.floor(np.log10(visible.min()))), int(np.ceil(np.log10(visible.max()))) + 1)]
    gap_base = alt.Chart(gap_data).encode(
        x=alt.X("n:Q", title="iterations n", axis=alt.Axis(values=ticks)),
        y=alt.Y(
            "gap:Q",
            title="upper bound minus lower bound",
            scale=alt.Scale(type="log", domain=[decades[0], decades[-1]]),
            axis=alt.Axis(values=decades, format="~g"),
        ),
    )
    gap_chart = (
        gap_base.mark_line(color=NAVY)
        + hover_points(gap_base, [alt.Tooltip("n:Q", title="n"), alt.Tooltip("gap:Q", title="gap", format=".2e")])
    ).properties(
        width=width - 60,
        height=height,
        title=fitted_title("The gap on a log scale", f"A factor β = {beta:.2f} per iteration", width - 60),
    )
    return alt.hconcat(squeeze, gap_chart, spacing=40)


@app.function(hide_code=True)
def convergence_chart(series, limit, limit_label, title, subtitle, width=820, height=260):
    """Certainty equivalent per game against the horizon n. series is a list of (name, values, color)."""
    names = [name for name, _, _ in series]
    # Pad the range by at least half a chip, so a deterministic cost is drawn as a flat line
    # instead of magnified rounding noise.
    low = min(float(limit), min(float(np.min(values)) for _, values, _ in series))
    high = max(float(limit), max(float(np.max(values)) for _, values, _ in series))
    pad = max(0.06 * (high - low), 0.5)
    y_scale = alt.Scale(domain=[low - pad, high + pad], nice=False)
    data = alt.InlineData(
        values=[
            {"n": i + 1, "series": name, "value": round(float(v), 9)}
            for name, values, _ in series
            for i, v in enumerate(values)
        ]
    )
    base = alt.Chart(data).encode(
        x=alt.X(
            "n:Q",
            title="horizon n (logarithmic scale)",
            scale=alt.Scale(type="log", nice=False),
            axis=alt.Axis(values=[1, 3, 10, 30, 100, 300], format="d"),
        ),
        y=alt.Y(
            "value:Q",
            title="certainty equivalent per game",
            scale=y_scale,
        ),
        color=alt.Color(
            "series:N",
            scale=alt.Scale(domain=names, range=[color for _, _, color in series]),
            legend=alt.Legend(symbolType="stroke"),
        ),
    )
    tips = [
        alt.Tooltip("series:N", title="utility"),
        alt.Tooltip("n:Q", title="n"),
        alt.Tooltip("value:Q", title="per game", format=".3f"),
    ]
    level = alt.Chart(alt.InlineData(values=[{"v": float(limit), "n": len(series[0][1]), "t": limit_label}]))
    return (
        level.mark_rule(color=MUTED, strokeWidth=11, opacity=0.28).encode(y=alt.Y("v:Q", scale=y_scale))
        + level.mark_text(align="right", dx=-4, dy=14, fontSize=13, color=INK).encode(
            x="n:Q", y=alt.Y("v:Q", scale=y_scale), text="t:N"
        )
        + base.mark_line()
        + hover_points(base, tips)
    ).properties(width=width, height=height, title=fitted_title(title, subtitle, width))


@app.function(hide_code=True)
def stake_curve_chart(stakes, curves, limits, y_domain, title, subtitle, width=400, height=290):
    """Certainty equivalent per game of each constant stake.

    curves and limits are lists of (name, values over the stakes, color). Curves are solid
    with a ring on their minimum; limits are wide translucent bands.
    """
    names = [name for name, _, _ in curves]
    colors = [color for _, _, color in curves]
    y_scale = alt.Scale(domain=y_domain, nice=False)

    def best_index(values):
        # No ring on a flat curve: every stake is then optimal.
        return int(np.argmin(values)) if np.ptp(values) > 1e-9 else -1

    def records(items):
        return [
            {"a": float(a), "series": name, "value": float(v), "best": bool(i == best_index(values))}
            for name, values, _ in items
            for i, (a, v) in enumerate(zip(stakes, values))
        ]

    x = alt.X(
        "a:Q",
        title="constant stake a",
        scale=alt.Scale(domain=[stakes[0] - 0.4, stakes[-1] + 0.4], nice=False),
        axis=alt.Axis(values=list(range(int(stakes[-1]) + 1)), format="d", grid=False),
    )
    y = alt.Y("value:Q", title="certainty equivalent per game", scale=y_scale)
    color = alt.Color(
        "series:N", scale=alt.Scale(domain=names, range=colors), legend=alt.Legend(symbolType="stroke")
    )
    # A limit is drawn as a wide translucent band, so it stays visible under a curve that lies on it.
    layers = []
    for item in limits:
        data = alt.Chart(alt.InlineData(values=records([item])))
        layers.append(
            data.mark_line(color=MUTED, strokeWidth=11, opacity=0.28, strokeCap="round", clip=True).encode(x=x, y=y)
        )
    base = alt.Chart(alt.InlineData(values=records(curves))).encode(x=x, y=y, color=color)
    layers.append(base.mark_line(clip=True, interpolate="monotone"))
    layers.append(
        base.transform_filter("datum.best").mark_point(
            size=330, filled=False, strokeWidth=2.6, opacity=1, clip=True
        )
    )
    layers.append(
        hover_points(
            base,
            [
                alt.Tooltip("series:N", title="utility"),
                alt.Tooltip("a:Q", title="stake"),
                alt.Tooltip("value:Q", title="per game", format=".3f"),
            ],
        )
    )
    return alt.layer(*layers).properties(
        width=width, height=height, title=fitted_title(title, subtitle, width)
    )


if __name__ == "__main__":
    app.run()
