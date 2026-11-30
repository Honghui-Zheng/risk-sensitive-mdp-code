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
app = marimo.App(width="medium", app_title="Risk-sensitive MDPs")

with app.setup:
    import altair as alt
    import marimo as mo
    import numpy as np

    # Palette of the slide deck (JHU Heritage Blue and its secondary colors).
    NAVY, ACCENT, SKY = "#002D72", "#68ACE5", "#0077D8"
    TEAL, ROSE, GOLD = "#009B77", "#CF4520", "#FF9E1B"
    INK, MUTED, RULE, PALE = "#1F2933", "#66788A", "#CBD2D9", "#D5E4F5"
    SERIES = [NAVY, SKY, TEAL, ROSE]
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
                        "labelFontSize": 13,
                        "titleFontSize": 13,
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
                        "fontSize": 16,
                        "fontWeight": 600,
                        "color": INK,
                        "subtitleColor": MUTED,
                        "subtitleFontSize": 13,
                        "subtitlePadding": 4,
                        "offset": 14,
                    },
                    "legend": {
                        "orient": "bottom",
                        "title": None,
                        "labelFontSize": 13,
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
    # Risk-sensitive MDPs: a worked example

    Companion notebook for the presentation of N. Bäuerle and U. Rieder, *More Risk-Sensitive Markov Decision Processes*, Mathematics of Operations Research 39(1), 2014.

    A controller minimizes the **certainty equivalent** of the accumulated cost,

    $$
    \inf_{\sigma \in \Pi}\; U^{-1}\Bigl(\mathbb{E}^\sigma_x\bigl[U(C)\bigr]\Bigr),
    \qquad C = \sum_{k} \beta^k c(X_k, A_k),
    $$

    for a continuous, strictly increasing utility $U$. Because $C$ is a **cost**, a convex $U$ penalizes large outcomes and is *risk averse*; a concave $U$ is *risk seeking*.

    | Family | $U(y)$ | Risk averse | Risk neutral | Risk seeking |
    |---|---|---|---|---|
    | Power | $\tfrac1\gamma y^\gamma$ | $\gamma > 1$ | $\gamma = 1$ | $0 < \gamma < 1$ |
    | Logarithmic | $\log y$ | | | always (the limit $\gamma \to 0$ of the power family) |
    | Exponential | $\tfrac1\gamma e^{\gamma y}$ | $\gamma > 0$ | $\gamma \to 0$ | $\gamma < 0$ |

    The notebook opens with the paper's own application, the casino game. After that, one small model runs through the rest, and every number is computed exactly (no simulation). Each step states the mathematics first and then shows the code that implements it.

    0. **The casino game of the paper** (Figures 1 to 3): closed-form optimal bets, checked numerically.
    1. **Finite horizon** (Theorem 1): value iteration on the extended state space $(x, y)$.
    2. **Discounted infinite horizon** (Theorems 3 and 5): the sandwich $T^n\underline{b} \uparrow V_\infty \downarrow T^n\bar{b}$.
    3. **Average cost** (Theorems 6 and 7): power utility collapses to the risk-neutral problem.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 0. The casino game of the paper

    The paper illustrates Theorems 1 and 2 with a repeated casino game (Section 3.3, Figures 1 to 3). A gambler plays $N$ independent games, each won with probability $p$, and chooses a stake before every game. With outcomes $W_k = \pm 1$ and capital $X_k$, the aim is

    $$
    J_N(x_0) = \sup_{\sigma}\, \mathbb{E}^\sigma_{x_0}\bigl[U(X_N)\bigr].
    $$

    This is **reward maximization**, so the roles flip: a concave $U$ is risk averse and a convex $U$ is risk seeking. The current capital already carries the accumulated reward, so the extended state is just the capital.

    ### 0.1 Power utility: bet a fixed fraction (Figure 1)

    Take $U(y) = y^\gamma$ with $\gamma > 0$ and let the action $a \in [0, 1]$ be the fraction of the capital staked. With $\beta = 1$ the value iteration reads $V_n(x) = \sup_a \mathbb{E}\bigl[V_{n-1}(x + x a W)\bigr]$, and by induction $V_n(x) = x^\gamma d_n$. Every stage is therefore the same one-dimensional problem,

    $$
    \sup_{a \in [0, 1]} \bigl\{ p\,(1 + a)^\gamma + (1 - p)\,(1 - a)^\gamma \bigr\},
    $$

    so the optimal fraction depends neither on the capital nor on the horizon. With $\rho = (1-p)/p$:

    | | Optimal fraction $f^*$ |
    |---|---|
    | $\gamma = 1$, risk neutral | $1$ if $p > \tfrac12$, else $0$ |
    | $\gamma > 1$, risk seeking | $1$ if $p > 2^{-\gamma}$, else $0$ |
    | $\gamma < 1$, risk averse | $\dfrac{\rho^{1/(\gamma-1)} - 1}{1 + \rho^{1/(\gamma-1)}}$ if $p > \tfrac12$, else $0$ |
    | $\log y$ (limit $\gamma \to 0$) | $2p - 1$ if $p > \tfrac12$, else $0$ (the Kelly fraction) |

    The first function is the closed form. The second one ignores it and maximizes the one-stage objective on a grid, which is what the value iteration does.
    """)


@app.function
def casino_fraction(p, gamma):
    """Closed-form optimal fraction for U(y) = y^gamma and beta = 1; gamma = 0 is the logarithm."""
    p = np.asarray(p, dtype=float)
    if gamma == 0:
        return np.clip(2 * p - 1, 0.0, 1.0)
    if gamma >= 1:  # convex or linear: all or nothing
        return (p > (0.5 if gamma == 1 else 2.0 ** (-gamma))).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ((1 - p) / p) ** (1.0 / (gamma - 1))
        fraction = np.nan_to_num((r - 1) / (1 + r), nan=1.0)
    return np.where(p > 0.5, fraction, 0.0)


@app.function
def casino_fraction_numeric(p, gamma, n_grid=4001):
    """Maximize p U(1 + a) + (1 - p) U(1 - a) over a grid of fractions a in [0, 1]."""
    a = np.linspace(0.0, 1.0, n_grid)
    if gamma == 0:
        with np.errstate(divide="ignore"):
            up, down = np.log1p(a), np.log1p(-a)
    else:
        up, down = (1 + a) ** gamma, (1 - a) ** gamma
    objective = np.outer(p, up) + np.outer(1 - np.asarray(p), down)
    return a[objective.argmax(axis=1)]


@app.cell(hide_code=True)
def _():
    casino_power_slider = mo.ui.slider(
        0.05, 3.0, step=0.05, value=0.8, label=r"Your $\gamma$", show_value=True
    )
    return (casino_power_slider,)


@app.cell(hide_code=True)
def _(casino_power_slider):
    _g = round(casino_power_slider.value, 2)
    _p = np.linspace(0.001, 0.999, 500)
    _check = np.linspace(0.05, 0.95, 19)
    _curves = [
        ("γ = 2, risk seeking", 2.0, ROSE, [7, 4]),
        ("γ = 1, risk neutral", 1.0, NAVY, [1, 0]),
        ("γ = 2/3", 2 / 3, SKY, [1, 0]),
        ("γ = 1/2", 1 / 2, TEAL, [1, 0]),
        ("γ = 1/3", 1 / 3, GOLD, [1, 0]),
        ("log", 0.0, MUTED, [2, 3]),
        (f"your γ = {_g:g}", _g, INK, [1, 0]),
    ]
    _chart = family_chart(
        [(_name, _p, casino_fraction(_p, _gamma), _color, _dash) for _name, _gamma, _color, _dash in _curves],
        x_title="success probability p",
        y_title="optimal fraction",
        title="Figure 1: optimal fraction of wealth to bet, power utility",
        subtitle="Lines: closed form. Dots: grid maximization for your γ",
        y_domain=[0, 1.04],
        x_domain=[0, 1],
        markers=[(_check, casino_fraction_numeric(_check, _g), INK)],
        legend_columns=4,
        width=560,
        height=300,
    )
    _attitude = "risk neutral" if _g == 1 else "risk seeking" if _g > 1 else "risk averse"
    _notes = mo.md(
        f"""
        Your gambler is **{_attitude}**.

        - Risk-neutral and risk-seeking gamblers play **all or nothing**.
        - A risk-seeking gambler stakes everything even when the game is unfavorable: with $\\gamma = 2$ as soon as $p > \\tfrac14$.
        - Risk-averse gamblers bet a fraction that shrinks as $\\gamma$ decreases.
        - The logarithm gives the Kelly fraction $2p - 1$.
        """
    )
    mo.vstack(
        [casino_power_slider, mo.hstack([_chart, _notes], widths=[1.7, 1], align="center", gap=2)],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 0.2 Exponential utility, risk seeking (Figure 2)

    Take $U(y) = \tfrac1\gamma e^{\gamma y}$ with $\gamma > 0$ and let the action be the **amount** staked, $a \in [0, x]$. The value functions are convex, so the optimal policy is bang-bang: stake nothing or everything. For one game,

    $$
    \text{stake everything} \iff p\, e^{2\gamma x} + (1 - p) > e^{\gamma x}
    \iff p > p(x, 1, \gamma) = \frac{1 - e^{-\gamma x}}{e^{\gamma x} - e^{-\gamma x}} .
    $$

    The critical level satisfies $p(x, 1, \gamma) \le \tfrac12$, tends to $\tfrac12$ as $x \to 0$ and to $0$ as $x \to \infty$. Unlike the power case the decision **depends on the capital**: a rich gambler accepts very unfavorable games. The numerical check searches, for each capital, for the smallest $p$ at which the best stake on a grid is positive.
    """)


@app.function
def casino_critical_probability(x, gamma):
    """Closed-form critical success probability p(x, 1, gamma) for one game, gamma > 0."""
    g = gamma * np.asarray(x, dtype=float)
    return (1 - np.exp(-g)) / (np.exp(g) - np.exp(-g))


@app.function
def casino_critical_numeric(x, gamma, n_grid=2001):
    """Smallest p at which the optimal stake of one game is positive, by grid search."""
    p = np.linspace(0.0, 0.5, n_grid)
    critical = []
    for capital in x:
        a = np.linspace(0.0, capital, 201)
        # U = exp(gamma y) / gamma with gamma > 0: maximize the expected exponential.
        objective = np.outer(p, np.exp(gamma * (capital + a))) + np.outer(1 - p, np.exp(gamma * (capital - a)))
        stakes = a[objective.argmax(axis=1)]
        critical.append(p[np.argmax(stakes > 0)] if (stakes > 0).any() else 0.5)
    return np.array(critical)


@app.cell(hide_code=True)
def _():
    casino_seeking_slider = mo.ui.slider(
        0.5, 12.0, step=0.5, value=3.0, label=r"Your $\gamma$", show_value=True
    )
    return (casino_seeking_slider,)


@app.cell(hide_code=True)
def _(casino_seeking_slider):
    _g = casino_seeking_slider.value
    _x = np.linspace(0.01, 6.0, 400)
    _check = np.arange(0.25, 6.01, 0.5)
    _curves = [
        ("γ = 1", 1.0, NAVY, [1, 0]),
        ("γ = 2", 2.0, SKY, [1, 0]),
        ("γ = 4", 4.0, TEAL, [1, 0]),
        ("γ = 10", 10.0, GOLD, [1, 0]),
        (f"your γ = {_g:g}", _g, INK, [7, 4]),
    ]
    _chart = family_chart(
        [(_name, _x, casino_critical_probability(_x, _gamma), _color, _dash) for _name, _gamma, _color, _dash in _curves],
        x_title="capital x",
        y_title="critical level p(x, 1, γ)",
        title="Figure 2: critical success probability, exponential utility",
        subtitle="Below a curve: stake nothing. Above: stake everything. Dots: grid search",
        y_domain=[0, 0.52],
        x_domain=[0, 6],
        markers=[(_check, casino_critical_numeric(_check, _g), INK)],
        legend_columns=5,
        width=560,
        height=300,
    )
    _notes = mo.md(
        r"""
        - The area below each curve is where betting nothing is optimal.
        - It shrinks as $\gamma$ grows: a more risk-seeking gambler goes all in at smaller success probabilities.
        - $\gamma \to 0$ recovers the risk-neutral level $\tfrac12$.
        """
    )
    mo.vstack(
        [casino_seeking_slider, mo.hstack([_chart, _notes], widths=[1.7, 1], align="center", gap=2)],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 0.3 Exponential utility, risk averse (Figure 3)

    For $\gamma < 0$ the paper lets the gambler take credit ($E = \mathbb{R}$, stake $a \ge 0$). The factor $e^{\gamma x}$ pulls out of the one-stage problem, which becomes

    $$
    \sup_{a \ge 0}\; \frac1\gamma \bigl\{ p\, e^{\gamma a} + (1 - p)\, e^{-\gamma a} \bigr\},
    \qquad\text{so}\qquad
    f^* = \begin{cases} 0, & p \le \tfrac12, \\[2pt] -\dfrac{1}{2\gamma} \log \dfrac{p}{1 - p}, & p > \tfrac12 . \end{cases}
    $$

    The optimal stake is a fixed **amount**, independent of the capital, the stage and $\beta$. This is the constant absolute risk aversion that makes the accumulated cost drop out in Corollary 1.
    """)


@app.function
def casino_amount(p, gamma):
    """Closed-form optimal stake for the exponential utility with gamma < 0 and credit."""
    p = np.asarray(p, dtype=float)
    return np.where(p > 0.5, -np.log(p / (1 - p)) / (2 * gamma), 0.0)


@app.function
def casino_amount_numeric(p, gamma, a_max=4.0, n_grid=8001):
    """Maximize (p exp(gamma a) + (1 - p) exp(-gamma a)) / gamma over a grid of stakes."""
    a = np.linspace(0.0, a_max, n_grid)
    objective = (np.outer(p, np.exp(gamma * a)) + np.outer(1 - np.asarray(p), np.exp(-gamma * a))) / gamma
    return a[objective.argmax(axis=1)]


@app.cell(hide_code=True)
def _():
    casino_averse_slider = mo.ui.slider(
        -6.0, -0.5, step=0.25, value=-3.0, label=r"Your $\gamma$", show_value=True
    )
    return (casino_averse_slider,)


@app.cell(hide_code=True)
def _(casino_averse_slider):
    _g = casino_averse_slider.value
    _p = np.linspace(0.001, 0.99, 500)
    _check = np.linspace(0.05, 0.95, 19)
    _curves = [
        ("γ = -1", -1.0, NAVY, [1, 0]),
        ("γ = -2", -2.0, SKY, [1, 0]),
        ("γ = -5", -5.0, GOLD, [1, 0]),
        (f"your γ = {_g:g}", _g, INK, [7, 4]),
    ]
    _chart = family_chart(
        [(_name, _p, casino_amount(_p, _gamma), _color, _dash) for _name, _gamma, _color, _dash in _curves],
        x_title="success probability p",
        y_title="optimal amount",
        title="Figure 3: optimal amount to bet, exponential utility",
        subtitle="Lines: closed form. Dots: grid maximization for your γ",
        y_domain=[0, 2.4],
        x_domain=[0, 1],
        markers=[(_check, casino_amount_numeric(_check, _g), INK)],
        legend_columns=4,
        width=560,
        height=300,
    )
    _notes = mo.md(
        r"""
        - Nothing is staked on an unfavorable game.
        - The smaller $\gamma$, the larger the risk aversion and the smaller the stake.
        - The stake does not depend on the capital: compare with Figure 2, where it does.
        """
    )
    mo.vstack(
        [casino_averse_slider, mo.hstack([_chart, _notes], widths=[1.7, 1], align="center", gap=2)],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **From the casino to the rest of the notebook.** The casino game has closed-form solutions, and its capital already plays the role of the accumulated reward, so the state augmentation of Theorem 1 stays invisible. It also falls outside the assumptions of the infinite-horizon and average-cost results: rewards are unbounded and the capital process is not recurrent. The remaining parts therefore use a model with bounded positive costs in which the extra state component really matters.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The model: maintaining a machine

    A machine has wear level $x \in \{0, 1, \dots, K-1\}$, plus a *failed* state $x = K$. At each stage the controller chooses between two actions.

    - **Operate** ($a = 0$): pay the running cost $c_{\mathrm{op}}$. The machine fails with probability $p_{\mathrm{fail}}(x) = \kappa x^2$; otherwise it wears by one level with probability $p_{\mathrm{wear}}$ and stays put with the remaining probability.
    - **Repair** ($a = 1$): pay $c_{\mathrm{rep}}$ and restart from $x = 0$.

    In the failed state the only option is a corrective replacement at cost $c_{\mathrm{fail}} \gg c_{\mathrm{rep}}$, after which the machine is new again. Operating a worn machine saves the sure repair cost and gambles on the large failure cost, so the attitude towards risk decides *when* to repair.

    All costs are positive integers, $0 < \underline{c} \le c(x,a) \le \bar{c}$ as the paper requires, so the accumulated cost lives on a lattice and the extended state space is finite. Every stationary policy returns to $x = 0$, so the model is unichain.
    """)


@app.function
def make_model(
    n_wear=8, c_operate=1, c_repair=6, c_failure=30, p_wear=0.6, fail_scale=0.004
):
    """Machine-maintenance MDP.

    States 0..n_wear-1 are wear levels and state n_wear is "failed".
    Actions: 0 = operate, 1 = repair.

    Returns the kernel Q[a, x, x'] and the integer one-stage costs c[x, a].
    """
    n_states = n_wear + 1
    failed = n_wear
    Q = np.zeros((2, n_states, n_states))
    c = np.zeros((n_states, 2), dtype=int)
    for x in range(n_wear):
        p_fail = min(fail_scale * x**2, 1.0)
        p_up = p_wear * (1.0 - p_fail)
        Q[0, x, failed] += p_fail
        Q[0, x, x + 1] += p_up  # one more wear level; from the last level this is a failure
        Q[0, x, x] += 1.0 - p_fail - p_up
        Q[1, x, 0] = 1.0
        c[x, 0], c[x, 1] = c_operate, c_repair
    # Failed: forced corrective replacement, whatever the action.
    Q[:, failed, 0] = 1.0
    c[failed, :] = c_failure
    return Q, c


@app.cell
def _():
    Q, c = make_model()
    n_states = c.shape[0]
    n_wear = n_states - 1  # index of the failed state, and the number of wear levels
    x0 = 0  # every experiment starts with a new machine
    return Q, c, n_states, n_wear, x0


@app.cell(hide_code=True)
def _(Q, c, n_wear):
    _table = mo.md(
        f"""
        | Quantity | Value |
        |---|---|
        | Wear levels $K$ | {n_wear} |
        | Operating cost $c_{{\\mathrm{{op}}}}$ | {c[0, 0]} |
        | Repair cost $c_{{\\mathrm{{rep}}}}$ | {c[0, 1]} |
        | Failure cost $c_{{\\mathrm{{fail}}}}$ | {c[n_wear, 0]} |
        | Wear probability $p_{{\\mathrm{{wear}}}}$ | {Q[0, 0, 1]:.1f} |
        | Bounds $\\underline{{c}},\\ \\bar{{c}}$ | {c.min()}, {c.max()} |
        """
    )
    mo.hstack(
        [_table, failure_chart(Q[0, :n_wear, n_wear])], justify="start", gap=3, align="center"
    )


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

    For costs the controller is risk averse when this coefficient is negative. The logarithm is the limit of the power family, since $(y^\gamma - 1)/\gamma \to \log y$ as $\gamma \to 0$, and its certainty equivalent $\exp(\mathbb{E}[\log C])$ is the geometric mean of the cost. It has $U(0) = -\infty$, which is harmless here: $c \ge \underline{c} > 0$, so the accumulated cost is positive after the first stage.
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

    The Bellman principle fails for $U^{-1}(\mathbb{E}[U(C^N)])$ on the original state space, because $U$ couples the cost already paid with the cost still to come. The paper repairs this by carrying the accumulated cost $y$ as a second state component. On $\tilde{E} = E \times \mathbb{R}_+$ define

    $$
    V_n(x, y) = \inf_{\sigma}\, \mathbb{E}^\sigma_x\bigl[U(C^n + y)\bigr],
    \qquad
    (Tv)(x, y) = \min_{a \in D(x)} \sum_{x'} Q(x' \mid x, a)\, v\bigl(x',\, y + c(x, a)\bigr).
    $$

    **Theorem 1.** $V_0(x, y) = U(y)$ and $V_n = T V_{n-1}$. If $f^*_n$ attains the minimum in $T V_{n-1}$, then the policy that plays $f^*_n(x_k, y_k)$ with $n = N - k$ stages to go and $y_k = \sum_{j<k} c(x_j, a_j)$ is optimal, and $J_N(x) = U^{-1}\bigl(V_N(x, 0)\bigr)$.

    The running cost has moved into the state, so the recursion has **zero stage cost and terminal cost $U$**. In the code, $v$ is a table indexed by $(x, y)$ with $y \in \{0, 1, \dots, N\bar{c}\}$:

    - `Q[a] @ V` is the expectation $\sum_{x'} Q(x' \mid x, a)\, v(x', \cdot)$ for all $x$ at once;
    - the slice `[c[x, a] : c[x, a] + width]` is the shift $y \mapsto y + c(x, a)$;
    - with $n$ stages to go at most $(N-n)\bar{c}$ has been paid, so the table shrinks by $\bar{c}$ columns per step.
    """)


@app.function
def value_iteration(Q, c, U, N):
    """Theorem 1(b): V_0 = U, V_n = T V_{n-1} on the lattice y = 0, 1, ..., N * c_max.

    Returns V_N(., 0) and the decision rules: policy[n - 1][x, y] is the optimal
    action with n stages to go. With n stages to go at most (N - n) * c_max has
    been paid, so V_n is only needed (and only computed) for those y.
    """
    n_actions, n_states, _ = Q.shape
    c_max = c.max()
    V = np.tile(U(np.arange(N * c_max + 1, dtype=float)), (n_states, 1))  # V_0(x, y) = U(y)
    policy = []
    for n in range(1, N + 1):
        width = (N - n) * c_max + 1
        q = np.empty((n_actions, n_states, width))
        for a in range(n_actions):
            expected = Q[a] @ V  # E[V_{n-1}(X', .)] given (x, a)
            for x in range(n_states):
                q[a, x] = expected[x, c[x, a] : c[x, a] + width]  # shift y by c(x, a)
        policy.append(q.argmin(axis=0))
        V = q.min(axis=0)
    return V[:, 0], policy


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.3 The law of the total cost

    A certainty equivalent is one number. To see what a policy does to the whole distribution, push the joint law $\mu_k$ of $(X_k, C^k)$ forward on the same lattice. Starting from $\mu_0 = \delta_{(x_0, 0)}$,

    $$
    \mu_{k+1}\bigl(x',\, y + c(x, a)\bigr) \mathrel{+}= \mu_k(x, y)\, Q(x' \mid x, a),
    \qquad a = f^*_{N-k}(x, y),
    $$

    and $P(C^N = y) = \sum_x \mu_N(x, y)$. This is the Kolmogorov forward equation of the controlled chain on $\tilde{E}$, so the distribution is exact.
    """)


@app.function
def cost_distribution(Q, c, policy, x0):
    """Exact law of C^N under a Markov policy on the extended state space.

    Pushes the joint law of (X_k, accumulated cost) forward for N stages and
    returns pmf[y] = P(C^N = y).
    """
    n_actions, n_states, _ = Q.shape
    N, c_max = len(policy), c.max()
    law = np.zeros((n_states, N * c_max + 1))
    law[x0, 0] = 1.0
    for k in range(N):
        rule = policy[N - k - 1]  # N - k stages to go
        width = rule.shape[1]
        new_law = np.zeros_like(law)
        for x in range(n_states):
            for a in range(n_actions):
                mass = np.where(rule[x] == a, law[x, :width], 0.0)
                new_law[:, c[x, a] : c[x, a] + width] += np.outer(Q[a, x], mass)
        law = new_law
    return law.sum(axis=0)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.4 Experiment: risk-sensitive against risk-neutral

    Solve the problem twice, once for the chosen $U$ and once for $U(y) = y$, and push both optimal policies forward to the law of $C^N$.
    """)


@app.cell
def _(Q, c, family_radio, gamma_slider, horizon_slider, x0):
    N = horizon_slider.value
    family = family_radio.value
    gamma = round(gamma_slider.value, 2)
    U, U_inv = utility(family, gamma)

    # Risk-sensitive optimum, and the risk-neutral optimum (U = identity) as a reference.
    V_N, policy = value_iteration(Q, c, U, N)
    V_N_neutral, policy_neutral = value_iteration(Q, c, lambda y: 1.0 * y, N)

    pmf = cost_distribution(Q, c, policy, x0)
    pmf_neutral = cost_distribution(Q, c, policy_neutral, x0)
    return N, U, U_inv, family, gamma, pmf, pmf_neutral, policy, policy_neutral


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.5 The price of risk aversion

    One value of $\gamma$ gives one policy. Sweeping $\gamma$ over the whole family traces a curve in the plane (spread of $C^N$, mean of $C^N$): the risk-neutral policy sits at the lowest mean, and every other attitude pays a premium in the mean to reshape the spread.
    """)


@app.function
def law_summary(pmf):
    """Mean, standard deviation and 99% quantile of a law on the lattice 0, 1, 2, ..."""
    y = np.arange(len(pmf), dtype=float)
    mean = float(pmf @ y)
    std = float(np.sqrt(pmf @ (y - mean) ** 2))
    return {"mean": mean, "std": std, "q99": int(np.searchsorted(np.cumsum(pmf), 0.99))}


@app.function
def risk_frontier(Q, c, family, gammas, N, x0):
    """Solve the N-stage problem for every gamma and summarize the optimal law of C^N.

    Neighbouring gammas that lead to the same law are merged into one point.
    """
    points = []
    for gamma in gammas:
        U, _ = utility(family, float(gamma))
        _, policy = value_iteration(Q, c, U, N)
        stats = law_summary(cost_distribution(Q, c, policy, x0))
        same = points and all(abs(points[-1][key] - stats[key]) < 1e-9 for key in ("mean", "std"))
        if same:
            points[-1]["gamma_hi"] = float(gamma)
        else:
            points.append({**stats, "gamma_lo": float(gamma), "gamma_hi": float(gamma)})
    return points


@app.cell
def _(N, Q, c, family, x0):
    # The logarithm is the gamma -> 0 end of the power family, so it is shown on that curve.
    sweep_family = "exponential" if family == "exponential" else "power"
    if sweep_family == "exponential":
        sweep_gammas = np.round(np.arange(-0.30, 0.301, 0.02), 2)
    else:
        sweep_gammas = np.round(np.arange(0.25, 8.01, 0.25), 2)
    frontier = risk_frontier(Q, c, sweep_family, sweep_gammas, N, x0)
    return frontier, sweep_family


@app.cell(hide_code=True)
def _():
    family_radio = mo.ui.radio(
        options={"Power": "power", "Logarithmic": "logarithmic", "Exponential": "exponential"},
        value="Power",
        label="Utility family",
        inline=True,
    )
    horizon_slider = mo.ui.slider(5, 30, step=1, value=20, label="Horizon $N$", show_value=True)
    return family_radio, horizon_slider


@app.cell(hide_code=True)
def _(family_radio):
    if family_radio.value == "power":
        gamma_slider = mo.ui.slider(
            0.25, 8.0, step=0.25, value=2.0, label=r"Risk parameter $\gamma$", show_value=True
        )
    elif family_radio.value == "exponential":
        gamma_slider = mo.ui.slider(
            -0.3, 0.3, step=0.02, value=0.1, label=r"Risk parameter $\gamma$", show_value=True
        )
    else:  # the logarithm has no parameter
        gamma_slider = mo.ui.slider(
            0, 1, value=0, disabled=True, label=r"No parameter ($\gamma \to 0$ power limit)"
        )
    return (gamma_slider,)


@app.cell(hide_code=True)
def _(horizon_slider):
    stage_slider = mo.ui.slider(
        0,
        horizon_slider.value - 1,
        step=1,
        value=horizon_slider.value // 2,
        label="Stage $k$ of the policy map",
        show_value=True,
    )
    return (stage_slider,)


@app.cell(hide_code=True, expand_output=True)
def _(
    N,
    U,
    U_inv,
    c,
    family,
    family_radio,
    frontier,
    gamma,
    gamma_slider,
    horizon_slider,
    n_wear,
    pmf,
    pmf_neutral,
    policy,
    policy_neutral,
    stage_slider,
    sweep_family,
):
    _k = min(stage_slider.value, N - 1)
    _rule = policy[N - _k - 1][:n_wear]  # drop the failed state: no decision there
    _rule_neutral = policy_neutral[N - _k - 1][:n_wear]
    _lo = _k * c.min()  # less than k * c_min cannot have been paid after k stages
    _hi = max(min(_rule.shape[1] - 1, 120), _lo)
    _policy_map = disagreement_chart(
        _rule[:, _lo : _hi + 1],
        _rule_neutral[:, _lo : _hi + 1],
        x_start=_lo,
        x_title="accumulated cost y",
        title=f"Optimal action at stage {_k} ({N - _k} to go)",
        subtitle="Highlighted: where the risk attitude changes the decision",
        x_max=max(_hi, _lo + 20),
        width=500,
    )

    # Label the selected and the risk-neutral point of the frontier.
    _neutral = 0 if sweep_family == "exponential" else 1
    _points = []
    for _i, _p in enumerate(frontier):
        _g0, _g1 = _p["gamma_lo"], _p["gamma_hi"]
        _label = f"γ = {_g0:g}" if _g0 == _g1 else f"γ = {_g0:g} to {_g1:g}"
        _is_neutral = _g0 <= _neutral <= _g1
        if family != "logarithmic" and _g0 <= gamma <= _g1:
            _kind, _caption = "selected", _label + (" (risk neutral)" if _is_neutral else "")
        elif _is_neutral:
            _kind, _caption = "risk neutral", "risk neutral"
        else:
            _kind, _caption = "other attitudes", ""
        _points.append({**_p, "order": _i + 1, "kind": _kind, "label": _label, "caption": _caption})
    if family == "logarithmic":
        _points.insert(
            0, {**law_summary(pmf), "order": 0, "kind": "selected", "label": "log", "caption": "log"}
        )

    _y = np.arange(len(pmf), dtype=float)
    _own, _ref = law_summary(pmf), law_summary(pmf_neutral)
    _own["ce"], _ref["ce"] = float(U_inv(pmf @ U(_y))), float(U_inv(pmf_neutral @ U(_y)))
    _tiles = mo.hstack(
        [
            mo.stat(
                value=f"{_own[_key]:{_fmt}}",
                label=_name,
                caption=f"risk-neutral policy: {_ref[_key]:{_fmt}}",
                bordered=True,
            )
            for _name, _key, _fmt in [
                ("Mean total cost", "mean", ".2f"),
                ("Standard deviation", "std", ".2f"),
                ("99% quantile", "q99", "d"),
                ("Certainty equivalent under U", "ce", ".2f"),
            ]
        ],
        widths="equal",
        gap=1,
    )

    if family == "logarithmic":
        _attitude, _name = "risk seeking", "logarithmic utility"
    else:
        _attitude = (
            "risk neutral" if gamma == _neutral else "risk averse" if gamma > _neutral else "risk seeking"
        )
        _name = f"{family} utility, $\\gamma = {gamma:g}$"

    mo.vstack(
        [
            mo.hstack([family_radio, gamma_slider], justify="start", gap=2),
            mo.hstack([horizon_slider, stage_slider], justify="start", gap=2),
            mo.md(
                f"New machine, $x_0 = 0$, horizon $N = {N}$. The controller is **{_attitude}** ({_name})."
            ),
            mo.hstack(
                [_policy_map, frontier_chart(_points, width=300)], justify="space-between", align="start"
            ),
            _tiles,
            distribution_chart(
                [("U-optimal policy", pmf, NAVY), ("Risk-neutral optimal policy", pmf_neutral, ROSE)],
                width=880,
            ),
        ],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **What to look for.**

    - **Policy map.** Gold cells are states where the controller repairs although the risk-neutral one would keep operating; teal cells are the opposite. A risk-averse controller repairs *earlier*, a risk-seeking one later.
    - **Power utility**: the gold band stops at some accumulated cost $y$. The Arrow-Pratt coefficient $(1 - \gamma)/y$ fades as costs pile up, so the decision drifts back to the risk-neutral one. This is exactly why the second state component is needed.
    - **Exponential utility**: the map is constant in $y$. This is Corollary 1, $V_n(x, y) = e^{\gamma y} h_n(x)$, the classical case in which the extra state can be dropped.
    - **Logarithmic utility**: mildly risk seeking, with coefficient $1/y$; it sits at the $\gamma \to 0$ end of the power curve.
    - **Frontier and histograms.** Moving $\gamma$ away from the risk-neutral value always raises the mean. A risk-averse controller buys a smaller spread: the cluster of outcomes with a failure, one failure cost to the right, shrinks.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.6 Figures in the style of the paper

    The paper illustrates its casino game with one kind of figure: the optimal decision, or the critical level at which it switches, plotted against a model parameter, with **one curve per risk parameter $\gamma$** (Figures 1 to 3). The same two figures can be computed for the machine.

    Let the failure cost $c_{\mathrm{fail}}$ vary and solve the problem again for each value. Two quantities play the roles of the paper's curves.

    - **Critical failure cost** (the analogue of the critical success probability $p(x, 1, \gamma)$ in Figure 2). At wear level $x$, stage $k$ and accumulated cost $y$,
      $$
      c^*_\gamma(x, y) = \min\bigl\{ c_{\mathrm{fail}} : f^*_{N-k}(x, y) = \text{repair} \bigr\}.
      $$
      Below the curve the controller keeps operating, above it the controller repairs. In the paper the horizontal axis is the capital; here it is the accumulated cost $y$.
    - **Optimal repair threshold** (the analogue of the optimal stake in Figures 1 and 3). For a new machine at the start,
      $$
      m^*_\gamma(c_{\mathrm{fail}}) = \min\bigl\{ x : f^*_N(x, 0) = \text{repair} \bigr\}.
      $$
      In the paper the horizontal axis is the success probability $p$; here it is the failure cost.

    Both come from one sweep: for every utility and every failure cost, run the value iteration of Theorem 1 and keep the decision rules.
    """)


@app.function
def policy_sweep(utilities, fail_costs, N, y_max):
    """Optimal decision rules for every utility U and every failure cost.

    Returns rules[u, j, k, x, y]: the action at stage k, wear level x and accumulated
    cost y <= y_max when the failure cost is fail_costs[j]; -1 where y cannot occur.
    """
    n_wear = make_model()[1].shape[0] - 1
    rules = np.full((len(utilities), len(fail_costs), N, n_wear, y_max + 1), -1, dtype=np.int8)
    for j, cost in enumerate(fail_costs):
        Q, c = make_model(c_failure=int(cost))
        for u, U in enumerate(utilities):
            _, policy = value_iteration(Q, c, U, N)
            for k in range(N):
                rule = policy[N - k - 1][:n_wear, : y_max + 1]
                rules[u, j, k, :, : rule.shape[1]] = rule
    return rules


@app.cell
def _(N, sweep_family):
    # One curve per gamma, as in the paper: (label, family, gamma, color, dash pattern).
    # Dashed curves are risk seeking, the black one is risk neutral, solid colors are risk averse.
    if sweep_family == "power":
        curve_specs = [
            ("log", "logarithmic", 0.0, MUTED, [2, 3]),
            ("γ = 0.5", "power", 0.5, TEAL, [7, 4]),
            ("γ = 1, risk neutral", "power", 1.0, INK, [1, 0]),
            ("γ = 2", "power", 2.0, SKY, [1, 0]),
            ("γ = 4", "power", 4.0, NAVY, [1, 0]),
            ("γ = 8", "power", 8.0, ROSE, [1, 0]),
        ]
    else:
        curve_specs = [
            ("γ = -0.1", "exponential", -0.1, TEAL, [7, 4]),
            ("γ → 0, risk neutral", "exponential", 0.0, INK, [1, 0]),
            ("γ = 0.05", "exponential", 0.05, SKY, [1, 0]),
            ("γ = 0.1", "exponential", 0.1, NAVY, [1, 0]),
            ("γ = 0.2", "exponential", 0.2, ROSE, [1, 0]),
        ]
    fail_costs = np.arange(10, 81)
    sweep_rules = policy_sweep(
        [utility(family_, gamma_)[0] for _, family_, gamma_, _, _ in curve_specs],
        fail_costs,
        N,
        y_max=120,
    )
    return curve_specs, fail_costs, sweep_rules


@app.cell(hide_code=True)
def _(n_wear):
    wear_slider = mo.ui.slider(
        1, n_wear - 1, step=1, value=3, label="Wear level $x$ of the left figure", show_value=True
    )
    return (wear_slider,)


@app.cell(hide_code=True)
def _(
    N,
    c,
    curve_specs,
    fail_costs,
    n_wear,
    stage_slider,
    sweep_family,
    sweep_rules,
    wear_slider,
):
    _k = min(stage_slider.value, N - 1)
    _x = wear_slider.value
    # Accumulated costs that can occur at stage k for every failure cost of the sweep.
    _y = np.arange(_k * c.min(), min(120, _k * int(fail_costs.min())) + 1)

    # Exponential utility: the curves are flat by Corollary 1, so say so on the chart.
    _left_subtitle = (
        "Flat lines: exponential utility ignores the accumulated cost (Corollary 1)"
        if sweep_family == "exponential"
        else f"Below a curve: operate. Above: repair. Dotted: the cost used here ({c.max()})"
    )
    _critical, _threshold = [], []
    for _u, (_name, _, _, _color, _dash) in enumerate(curve_specs):
        _repair = sweep_rules[_u, :, _k, _x, :][:, _y] == 1  # (failure cost, y)
        _found = _repair.any(axis=0)
        _critical.append(
            (_name, _y[_found], fail_costs[_repair.argmax(axis=0)][_found], _color, _dash)
        )
        _start = sweep_rules[_u, :, 0, :, 0] == 1  # (failure cost, wear level)
        _threshold.append(
            (_name, fail_costs, np.where(_start.any(axis=1), _start.argmax(axis=1), n_wear), _color, _dash)
        )

    _left = family_chart(
        _critical,
        x_title="accumulated cost y",
        y_title="critical failure cost",
        title=f"Critical failure cost at wear level {_x}, stage {_k}",
        subtitle=_left_subtitle,
        y_domain=[int(fail_costs.min()), 65],
        reference=(int(c.max()), "y"),
    )
    _right = family_chart(
        _threshold,
        x_title="failure cost",
        y_title="optimal repair threshold",
        title="Optimal repair threshold of a new machine",
        subtitle="Lower: repair earlier. Coinciding steps are nudged apart",
        x_domain=[int(fail_costs.min()), int(fail_costs.max())],
        y_domain=[0.5, n_wear + 0.5],
        reference=(int(c.max()), "x"),
        step=True,
    )
    mo.vstack(
        [
            mo.hstack([wear_slider, mo.md(f"Stage $k = {_k}$ and horizon $N = {N}$ follow the sliders above.")], justify="start", gap=2),
            alt.hconcat(_left, _right, spacing=36),
        ],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **What to look for.**

    - **Left, power family.** The risk-neutral curve is flat. Risk-averse curves lie below it and rise with $y$; risk-seeking ones lie above it and fall. The whole fan closes on the risk-neutral level as costs accumulate, because the Arrow-Pratt coefficient $(1-\gamma)/y$ vanishes. This is the counterpart of Figure 2 in the paper, where the critical probability depends on the capital.
    - **Left, exponential family.** Switch the utility family: the curves become parallel horizontal lines. Constant absolute risk aversion means the accumulated cost does not matter, which is Corollary 1.
    - **Right.** As a failure becomes more expensive every controller repairs earlier, and at any given failure cost the more risk-averse controller repairs first. This is the counterpart of Figures 1 and 3, with the same ordering of the curves in $\gamma$.
    - Where a curve is missing on the left, its critical cost lies outside the range of the sweep.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Discounted infinite horizon: the sandwich

    ### 2.1 The operator and its a priori bounds

    With a discount factor $\beta < 1$ the state needs a third component, the current discount level $z = \beta^k$. On $\hat{E} = E \times \mathbb{R}_+ \times (0, 1]$,

    $$
    V_\infty(x, y, z) = \inf_\sigma\, \mathbb{E}^\sigma_x\bigl[U(z\,C^\infty_\beta + y)\bigr],
    \qquad
    (Tv)(x, y, z) = \min_{a} \sum_{x'} Q(x' \mid x, a)\, v\bigl(x',\, y + z\,c(x, a),\, \beta z\bigr).
    $$

    $T$ is monotone but not a contraction, so Banach's theorem is not available. Bounded costs give the a priori bounds $\underline{b} \le V_\infty \le \bar{b}$ with

    $$
    \underline{b}(y, z) = U\Bigl(y + \frac{z\,\underline{c}}{1-\beta}\Bigr),
    \qquad
    \bar{b}(y, z) = U\Bigl(y + \frac{z\,\bar{c}}{1-\beta}\Bigr).
    $$
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.2 Exponential utility: an exact reduction

    The discounted cost $y$ no longer lives on a lattice, so a table over $(x, y, z)$ would need interpolation. For the exponential utility the $y$-dependence factors out. By Corollary 3(c), $V_\infty(x, y, z) = e^{\gamma y} h(x, z)$ with

    $$
    h(x, z) = \min_{a}\; e^{\gamma z c(x, a)} \sum_{x'} Q(x' \mid x, a)\, h(x', \beta z),
    $$

    and from $z = 1$ only the levels $z = \beta^k$ are ever visited. Evaluating $(T^n b)(x, 0, 1)$ is therefore a backward pass over $k = n-1, \dots, 0$ that starts from $b$ at $z = \beta^n$. The code iterates $W = \gamma h > 0$, so that the certainty equivalent is $\tfrac1\gamma \log W$; since $U = \tfrac1\gamma e^{\gamma y}$, minimizing $U$ means minimizing $W$ for $\gamma > 0$ and maximizing it for $\gamma < 0$.

    The power and logarithmic utilities reduce to a function of $(x, y/z)$ instead (Corollary 3(a), (b)), which still has a continuous argument. The exponential case is the one that can be computed without discretization error.
    """)


@app.function(expand_output=True)
def discounted_exp_backward(Q, c, gamma, beta, n, tail):
    """Backward pass for the exponential utility (Corollary 3(c)).

    Works with W(x, z) = gamma * h(x, z) > 0, so that U^{-1} is log(W) / gamma, and
    starts at z = beta^n from the terminal function U(z * tail): tail = 0 gives
    T^n U, tail = c_low / (1 - beta) gives T^n b_low, and so on. Since
    U = exp(gamma y) / gamma, minimizing U means minimizing W for gamma > 0 and
    maximizing W for gamma < 0.

    Returns the certainty equivalents at z = 1 and the minimizers rules[k, x] at z = beta^k.
    """
    n_states = c.shape[0]
    W = np.full(n_states, np.exp(gamma * beta**n * tail))
    rules = np.zeros((n, n_states), dtype=int)
    for k in range(n - 1, -1, -1):
        q = np.exp(gamma * beta**k * c) * (Q @ W).T  # q[x, a]
        rules[k] = q.argmin(axis=1) if gamma > 0 else q.argmax(axis=1)
        W = q.min(axis=1) if gamma > 0 else q.max(axis=1)
    return np.log(W) / gamma, rules


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.3 The risk-neutral reference

    For $U(y) = y$ the problem is the classical discounted one, $v(x) = \min_a \bigl\{ c(x, a) + \beta \sum_{x'} Q(x' \mid x, a)\, v(x') \bigr\}$, and here the operator *is* a $\beta$-contraction. Its stationary optimal rule is the benchmark in the policy plot.
    """)


@app.function
def discounted_neutral_rule(Q, c, beta, n_iter=2000):
    """Risk-neutral discounted optimum by standard value iteration (a contraction)."""
    v = np.zeros(c.shape[0])
    for _ in range(n_iter):
        q = c + beta * (Q @ v).T
        v = q.min(axis=1)
    return q.argmin(axis=1), v


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.4 Theorems 3 and 5: squeezing the fixed point

    **Theorems 3 and 5.** $V_\infty$ is the unique fixed point of $T$ between $\underline{b}$ and $\bar{b}$, and

    $$
    T^n U \uparrow V_\infty, \qquad T^n \underline{b} \uparrow V_\infty, \qquad T^n \bar{b} \downarrow V_\infty .
    $$

    A minimizer $f^*$ of $V_\infty$ gives an optimal policy that is **stationary on $\hat{E}$**: play $f^*(x_k, y_k, \beta^k)$.

    The three sequences differ only in the terminal function of the backward pass: tail $\bar{c}/(1-\beta)$ for $\bar{b}$, tail $\underline{c}/(1-\beta)$ for $\underline{b}$, and tail $0$ for $U$.
    """)


@app.cell
def _(Q, beta_slider, c, gamma_disc_slider, x0):
    beta = beta_slider.value
    gamma_disc = gamma_disc_slider.value
    n_sandwich = 60

    tail_low, tail_bar = c.min() / (1 - beta), c.max() / (1 - beta)
    # Certainty equivalents U^{-1}((T^n b)(x0, 0, 1)) for the three starting functions.
    sandwich = {
        name: np.array(
            [
                discounted_exp_backward(Q, c, gamma_disc, beta, n, tail)[0][x0]
                for n in range(n_sandwich + 1)
            ]
        )
        for name, tail in [("upper", tail_bar), ("lower", tail_low), ("utility", 0.0)]
    }
    # A long backward pass gives V_infinity and the optimal rule at every level z = beta^k.
    ce_limit, rules_disc = discounted_exp_backward(Q, c, gamma_disc, beta, 600, tail_low)
    rule_neutral_disc, v_neutral_disc = discounted_neutral_rule(Q, c, beta)
    return (
        beta,
        ce_limit,
        gamma_disc,
        n_sandwich,
        rule_neutral_disc,
        rules_disc,
        sandwich,
        v_neutral_disc,
    )


@app.cell(hide_code=True)
def _():
    beta_slider = mo.ui.slider(
        0.80, 0.95, step=0.01, value=0.90, label=r"Discount factor $\beta$", show_value=True
    )
    gamma_disc_slider = mo.ui.slider(
        steps=[-0.3, -0.2, -0.1, -0.05, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3],
        value=0.1,
        label=r"Risk parameter $\gamma$ (exponential)",
        show_value=True,
    )
    return beta_slider, gamma_disc_slider


@app.cell(hide_code=True)
def _(
    beta,
    beta_slider,
    ce_limit,
    gamma_disc,
    gamma_disc_slider,
    n_sandwich,
    n_wear,
    rule_neutral_disc,
    rules_disc,
    sandwich,
    v_neutral_disc,
    x0,
):
    _k_show = 40
    _rule_map = disagreement_chart(
        rules_disc[:_k_show, :n_wear].T,
        np.tile(rule_neutral_disc[:n_wear, None], (1, _k_show)),
        x_start=0,
        x_title="stage k   (discount level z = βᵏ)",
        title="Optimal rule along the discount levels",
        subtitle="Stationary in (x, z), not in x: the risk sensitivity fades as z shrinks",
        x_max=_k_show - 1,
        width=880,
        height=200,
    )
    _gap = sandwich["upper"] - sandwich["lower"]
    _n_tol = int(np.argmax(_gap < 1e-2)) if (_gap < 1e-2).any() else None
    _note = (
        f"The two bounds agree to within $10^{{-2}}$ after $n = {_n_tol}$ iterations."
        if _n_tol is not None
        else f"After {n_sandwich} iterations the bounds still differ by {_gap[-1]:.2f}."
    )
    mo.vstack(
        [
            mo.hstack([beta_slider, gamma_disc_slider], justify="start", gap=2),
            mo.md(
                f"$\\beta = {beta:.2f}$, $\\gamma = {gamma_disc:g}$: "
                f"$J_\\infty(x_0) = {ce_limit[x0]:.2f}$, against {v_neutral_disc[x0]:.2f} "
                f"for the risk-neutral controller. {_note}"
            ),
            sandwich_chart(sandwich, ce_limit[x0], beta),
            _rule_map,
        ],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **What to look for.**

    - **Squeeze.** The picture on the slide is now a computation: $T^n\bar{b}$ decreases, $T^n\underline{b}$ and $T^nU$ increase, and the shaded band between the bounds closes on $V_\infty$. On the log scale the gap is a straight line: it shrinks by a factor $\beta$ per iteration, so a larger $\beta$ slows the squeeze down. The gap is a computable error bound, and it is what proves uniqueness of the fixed point.
    - **Rule.** The optimal policy is **not stationary in $x$ alone**. At level $z = \beta^k$ the remaining cost is scaled by $z$, so the effective risk parameter is $\gamma\beta^k$: the controller starts out risk sensitive (highlighted cells) and becomes risk neutral as the stakes are discounted away. The rule is stationary only as a function of $(x, z)$, which is what Theorem 3(b) says.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Average cost: power utility collapses to the risk-neutral problem

    ### 3.1 The criterion and stationary policies

    For the long-run criterion the paper considers

    $$
    J_\sigma(x) = \limsup_{n\to\infty} \frac1n\, U^{-1}\Bigl(\mathbb{E}^\sigma_x\bigl[U(C^n)\bigr]\Bigr),
    \qquad J(x) = \inf_\sigma J_\sigma(x).
    $$

    A stationary policy $(f, f, \dots)$ turns the MDP into a Markov chain with transition matrix $P_f(x, x') = Q(x' \mid x, f(x))$ and cost vector $c_f(x) = c(x, f(x))$. Our model is unichain, so there is a unique invariant distribution $\mu_f = \mu_f P_f$, and the risk-neutral average cost is

    $$
    g_f = \sum_x \mu_f(x)\, c_f(x).
    $$

    Below, $f_m$ is the threshold rule "repair as soon as the wear level reaches $m$".
    """)


@app.function
def stationary_chain(Q, c, rule):
    """Transition matrix P_f and cost vector c_f of the stationary policy (f, f, ...)."""
    states = np.arange(len(rule))
    return Q[rule, states], c[states, rule]


@app.function
def average_cost(P, cost):
    """Risk-neutral average cost g_f = sum_x mu_f(x) c_f(x), with mu_f = mu_f P_f."""
    n_states = len(cost)
    A = np.vstack([P.T - np.eye(n_states), np.ones(n_states)])
    b = np.append(np.zeros(n_states), 1.0)
    mu = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(mu @ cost)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.2 Theorem 6: every power utility has the same limit

    The power utility is positively homogeneous, so the factor $1/n$ moves inside: $J_\sigma(x) = \limsup_n U^{-1}\bigl(\mathbb{E}^\sigma_x[U(C^n/n)]\bigr)$, which is the $L^\gamma$ norm of the average cost $C^n/n$.

    **Theorem 6.** Under a stationary policy $f$ with a positive Harris recurrent chain, $C^n/n \to g_f$ almost surely, so by dominated convergence $J_f(x) = g_f$ **for every** $\gamma > 0$.

    To watch this happen, compute $\tfrac1n \bigl(\mathbb{E}[(C^n)^\gamma]\bigr)^{1/\gamma}$ exactly for each $n$ from the law of $C^n$, using the forward recursion of Section 1.3 with a fixed rule. The logarithmic utility fits in as $\gamma = 0$: its certainty equivalent per stage is the geometric mean $\tfrac1n \exp(\mathbb{E}[\log C^n])$, and the same argument gives the same limit.
    """)


@app.function
def power_ce_path(P, cost, x0, n_max, gammas):
    """(1/n) U^{-1}(E[U(C^n)]) for n = 1..n_max, from the exact law of C^n.

    Each gamma > 0 is a power utility; gamma = 0 stands for the logarithm.
    Returns an array of shape (len(gammas), n_max).
    """
    n_states, c_max = len(cost), cost.max()
    y = np.arange(n_max * c_max + 1, dtype=float)
    log_y = np.log(np.maximum(y, 1.0))  # C^n >= n >= 1, so y = 0 carries no mass
    law = np.zeros((n_states, len(y)))
    law[x0, 0] = 1.0
    out = np.empty((len(gammas), n_max))
    for n in range(1, n_max + 1):
        # Forward step of Section 1.3 with the fixed rule: shift by c_f(x), mix by P_f.
        width = (n - 1) * c_max + 1
        new_law = np.zeros_like(law)
        for x in range(n_states):
            new_law[:, cost[x] : cost[x] + width] += np.outer(P[x], law[x, :width])
        law = new_law
        support = n * c_max + 1
        pmf = law[:, :support].sum(axis=0)
        for i, gamma in enumerate(gammas):
            if gamma == 0:  # geometric mean
                out[i, n - 1] = np.exp(pmf @ log_y[:support]) / n
            else:  # L^gamma norm
                out[i, n - 1] = (pmf @ y[:support] ** gamma) ** (1.0 / gamma) / n
    return out


@app.cell
def _(Q, c, n_states, n_wear, x0):
    n_max = 300
    power_gammas = [1, 2, 4, 8]
    thresholds = np.arange(1, n_wear + 1)  # f_m: repair once the wear level reaches m

    # One Markov chain (P_f, c_f) per threshold rule.
    chains = [stationary_chain(Q, c, (np.arange(n_states) >= m).astype(int)) for m in thresholds]
    g_f = np.array([average_cost(P, cost) for P, cost in chains])
    m_star = int(thresholds[g_f.argmin()])

    # Certainty equivalent per stage along n; the last row (gamma = 0) is the logarithm.
    _paths = np.array([power_ce_path(P, cost, x0, n_max, power_gammas + [0]) for P, cost in chains])
    power_path, log_path = _paths[:, :-1], _paths[:, -1]
    return (
        chains,
        g_f,
        log_path,
        m_star,
        n_max,
        power_gammas,
        power_path,
        thresholds,
    )


@app.cell(hide_code=True)
def _(m_star, n_max, n_wear):
    threshold_slider = mo.ui.slider(
        1, n_wear, step=1, value=m_star, label="Repair threshold $m$", show_value=True
    )
    n_avg_slider = mo.ui.slider(
        steps=[5, 10, 15, 20, 30, 50, 75, 100, 150, 200, n_max],
        value=10,
        label="Horizon $n$",
        show_value=True,
    )
    return n_avg_slider, threshold_slider


@app.cell(hide_code=True)
def _(g_f, log_path, power_gammas, power_path, threshold_slider):
    _j = threshold_slider.value - 1
    _series = [(f"γ = {_g}", power_path[_j, _i], SERIES[_i]) for _i, _g in enumerate(power_gammas)]
    _series.append(("log", log_path[_j], MUTED))
    mo.vstack(
        [
            threshold_slider,
            convergence_chart(
                _series,
                limit=g_f[_j],
                limit_label=f"average cost g = {g_f[_j]:.3f}",
                title=f"Theorem 6: one limit for every utility (repair at wear {_j + 1})",
                subtitle="Certainty equivalent per stage along the horizon n",
                width=820,
            ),
        ],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.3 Theorem 7: the risk-neutral optimal policy is optimal

    **Theorem 7.** If $\gamma \ge 1$, a stationary policy $f^*$ that is optimal for the risk-neutral average cost is optimal for $J$. The proof is one line of Jensen for the convex $U$: for any policy $\sigma$,

    $$
    J_{f^*}(x) = g^* \;\le\; \limsup_{n} \mathbb{E}^\sigma_x\Bigl[\frac{C^n}{n}\Bigr] \;\le\; \limsup_{n} U^{-1}\Bigl(\mathbb{E}^\sigma_x\Bigl[U\Bigl(\frac{C^n}{n}\Bigr)\Bigr]\Bigr) = J_\sigma(x).
    $$

    Jensen points the other way for concave $U$, which is why the theorem stops at $\gamma \ge 1$ and does not cover $\gamma < 1$ or the logarithm.

    ### 3.4 Contrast: the exponential utility

    For the exponential utility the same limit is the classical risk-sensitive average cost of Howard and Matheson. With the twisted kernel $\tilde{P}_f = \operatorname{diag}(e^{\gamma c_f})\, P_f$,

    $$
    \mathbb{E}^f_x\bigl[e^{\gamma C^n}\bigr] = \bigl(\tilde{P}_f^{\,n} \mathbf{1}\bigr)(x),
    \qquad
    \lim_{n\to\infty} \frac{1}{\gamma n} \log \mathbb{E}^f_x\bigl[e^{\gamma C^n}\bigr] = \frac1\gamma \log \rho\bigl(\tilde{P}_f\bigr),
    $$

    with $\rho$ the spectral radius. The limit depends on $\gamma$, and so does the optimal policy.
    """)


@app.function
def exponential_ce_path(P, cost, x0, n_max, gammas):
    """(1/(gamma n)) log E[exp(gamma C^n)], n = 1..n_max, by iterating the twisted kernel."""
    out = np.empty((len(gammas), n_max))
    for i, gamma in enumerate(gammas):
        v, log_scale = np.ones(len(cost)), 0.0
        for n in range(1, n_max + 1):
            v = np.exp(gamma * cost) * (P @ v)
            out[i, n - 1] = (log_scale + np.log(v[x0])) / (gamma * n)
            log_scale += np.log(v.max())  # renormalize to avoid overflow
            v = v / v.max()
    return out


@app.function
def exponential_rate(P, cost, gamma):
    """Howard-Matheson limit: log spectral radius of diag(exp(gamma c_f)) P_f, over gamma."""
    twisted = np.exp(gamma * cost)[:, None] * P
    return float(np.log(np.abs(np.linalg.eigvals(twisted)).max()) / gamma)


@app.cell
def _(chains, n_max, x0):
    exp_gammas = [0.02, 0.05, 0.1, 0.2]
    exp_path = np.array([exponential_ce_path(P, cost, x0, n_max, exp_gammas) for P, cost in chains])
    exp_limit = np.array(
        [[exponential_rate(P, cost, gamma) for P, cost in chains] for gamma in exp_gammas]
    )
    return exp_gammas, exp_limit, exp_path


@app.cell(hide_code=True)
def _(
    exp_gammas,
    exp_limit,
    exp_path,
    g_f,
    m_star,
    n_avg_slider,
    power_gammas,
    power_path,
    thresholds,
):
    _n = n_avg_slider.value
    _power = threshold_chart(
        thresholds,
        [(f"γ = {_g}", power_path[:, _i, _n - 1], SERIES[_i]) for _i, _g in enumerate(power_gammas)],
        [("limit, every γ", g_f, MUTED)],
        title=f"Power utility, horizon n = {_n}",
        subtitle="Dashed: the common limit g. Rings: best threshold",
    )
    _exponential = threshold_chart(
        thresholds,
        [(f"γ = {_g}", exp_path[:, _i, _n - 1], SERIES[_i]) for _i, _g in enumerate(exp_gammas)],
        [(f"γ = {_g}", exp_limit[_i], SERIES[_i]) for _i, _g in enumerate(exp_gammas)],
        title=f"Exponential utility, horizon n = {_n}",
        subtitle="Dashed: a different limit for each γ",
    )
    mo.vstack(
        [
            n_avg_slider,
            mo.hstack([_power, _exponential], justify="space-between", align="start"),
            mo.md(
                f"The risk-neutral optimum is the threshold $m^* = {m_star}$ with "
                f"$g^* = {g_f.min():.3f}$."
            ),
        ],
        gap=1,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **What to look for.**

    - Drag $n$ up. On the left the four curves fall onto the single dashed curve $g_{f_m}$, and all four minimizers land on the risk-neutral threshold $m^*$. Risk aversion matters at short horizons (Part 1) and disappears in the long run: this is Theorem 7.
    - On the right the curves converge to *different* limits, and the best threshold moves down as $\gamma$ grows. The exponential utility keeps its risk sensitivity under averaging, because it compounds multiplicatively; the power utility only sees the law of large numbers.
    - The plot compares stationary threshold policies only. Theorem 7 is stronger: $f^*$ is optimal among *all* history-dependent policies.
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
def hover_points(chart, tooltip):
    """Invisible, generously sized points that give a line chart a hover target."""
    return chart.mark_point(size=220, opacity=0, clip=True).encode(tooltip=tooltip)


@app.function(hide_code=True)
def failure_chart(p_fail):
    """Failure probability of one more stage of operation, per wear level."""
    data = alt.InlineData(values=[{"wear": int(x), "p": float(p)} for x, p in enumerate(p_fail)])
    return (
        alt.Chart(data)
        .mark_bar(color=NAVY, cornerRadiusTopLeft=3, cornerRadiusTopRight=3, width=22)
        .encode(
            x=alt.X("wear:O", title="wear level x", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("p:Q", title="failure probability", axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("wear:O", title="wear level"), alt.Tooltip("p:Q", title="failure probability", format=".1%")],
        )
        .properties(width=360, height=170, title="Risk of operating one more stage")
    )


@app.function(hide_code=True)
def disagreement_chart(
    rule, reference, x_start, x_title, title, subtitle, x_max, width=500, height=240
):
    """Optimal action on a (wear level, x) grid, highlighting departures from a reference rule.

    rule and reference are 0/1 arrays of shape (wear levels, columns); column j sits at
    x = x_start + j. Runs of equal cells are merged into one rectangle.
    """
    names = [
        "operate",
        "operate longer than risk neutral",
        "repair earlier than risk neutral",
        "repair",
    ]
    records = []
    for wear in range(rule.shape[0]):
        category = 2 * rule[wear] + reference[wear]
        cuts = np.flatnonzero(np.diff(category)) + 1
        for start, end in zip(np.append(0, cuts), np.append(cuts, len(category))):
            records.append(
                {
                    "wear": wear,
                    "x0": float(x_start + start - 0.5),
                    "x1": float(x_start + end - 0.5),
                    "from": int(x_start + start),
                    "to": int(x_start + end - 1),
                    "action": names[int(category[start])],
                }
            )
    return (
        alt.Chart(alt.InlineData(values=records))
        .mark_rect(stroke="white", strokeWidth=1.5)
        .encode(
            x=alt.X(
                "x0:Q",
                title=x_title,
                scale=alt.Scale(domain=[x_start - 0.5, x_max + 0.5], nice=False),
                axis=alt.Axis(grid=False),
            ),
            x2="x1:Q",
            y=alt.Y("wear:O", sort="descending", title="wear level x"),
            color=alt.Color(
                "action:N",
                scale=alt.Scale(domain=names, range=[PALE, TEAL, GOLD, NAVY]),
                legend=alt.Legend(columns=2, symbolType="square"),
            ),
            tooltip=[
                alt.Tooltip("wear:O", title="wear level"),
                alt.Tooltip("from:Q", title="from"),
                alt.Tooltip("to:Q", title="to"),
                alt.Tooltip("action:N", title="optimal action"),
            ],
        )
        .properties(width=width, height=height, title=alt.Title(title, subtitle=subtitle))
    )


@app.function(hide_code=True)
def frontier_chart(points, width=300, height=240):
    """Mean against spread of the total cost, one point per distinct optimal policy."""
    kinds = ["other attitudes", "risk neutral", "selected"]
    base = alt.Chart(alt.InlineData(values=points)).encode(
        x=alt.X(
            "std:Q",
            title="standard deviation of total cost",
            scale=alt.Scale(zero=False, padding=28),
        ),
        y=alt.Y("mean:Q", title="mean total cost", scale=alt.Scale(zero=False, padding=28)),
    )
    path = base.mark_line(color=RULE, strokeWidth=2).encode(order="order:Q")
    dots = base.mark_point(filled=True, opacity=1, stroke="white", strokeWidth=1.5).encode(
        color=alt.Color(
            "kind:N", scale=alt.Scale(domain=kinds, range=[ACCENT, ROSE, NAVY]), legend=None
        ),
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
        base.transform_filter(f"datum.kind == '{kind}'")
        .mark_text(align="left", dx=13, dy=dy, fontSize=13, color=INK)
        .encode(text="caption:N")
        for kind, dy in [("selected", -12), ("risk neutral", 17)]
    ]
    return alt.layer(path, dots, *labels).properties(
        width=width,
        height=height,
        title=alt.Title(
            "Mean against spread of the total cost",
            subtitle="Each point: the optimal policy for one γ",
        ),
    )


@app.function(hide_code=True)
def distribution_chart(laws, bin_width=5, width=880, height=105):
    """Stacked histograms of the total cost on a shared axis, with mean and 99% quantile marked.

    laws is a list of (name, pmf, color).
    """
    x_max = max(int(np.searchsorted(np.cumsum(pmf), 0.9995)) for _, pmf, _ in laws)
    x_max = bin_width * (x_max // bin_width + 2)
    binned = [np.add.reduceat(pmf[:x_max], np.arange(0, x_max, bin_width)) for _, pmf, _ in laws]
    p_max = 1.25 * max(b.max() for b in binned)
    x_scale = alt.Scale(domain=[0, x_max], nice=False)
    y_scale = alt.Scale(domain=[0, p_max], nice=False)

    rows = []
    for index, ((name, pmf, color), probs) in enumerate(zip(laws, binned)):
        stats = law_summary(pmf)
        bars = (
            alt.Chart(
                alt.InlineData(
                    values=[
                        {"lo": i * bin_width, "hi": (i + 1) * bin_width, "p": float(p), "zero": 0}
                        for i, p in enumerate(probs)
                    ]
                )
            )
            .mark_rect(color=color, stroke="white", strokeWidth=2)
            .encode(
                x=alt.X(
                    "lo:Q",
                    scale=x_scale,
                    title="total cost over the horizon" if index == len(laws) - 1 else None,
                    axis=alt.Axis(grid=False, labels=index == len(laws) - 1),
                ),
                x2="hi:Q",
                y2="zero:Q",
                y=alt.Y("p:Q", scale=y_scale, title="probability", axis=alt.Axis(format="%", tickCount=3)),
                tooltip=[
                    alt.Tooltip("lo:Q", title="cost from"),
                    alt.Tooltip("hi:Q", title="to"),
                    alt.Tooltip("p:Q", title="probability", format=".2%"),
                ],
            )
        )
        marks = alt.Chart(
            alt.InlineData(
                values=[
                    {"x": stats["mean"], "text": f"mean {stats['mean']:.1f}", "dash": False, "top": p_max},
                    {"x": stats["q99"], "text": f"99% quantile {stats['q99']}", "dash": True, "top": p_max},
                ]
            )
        )
        rules = marks.mark_rule(color=INK, strokeWidth=1.5).encode(
            x=alt.X("x:Q", scale=x_scale),
            strokeDash=alt.StrokeDash(
                "dash:N", scale=alt.Scale(domain=[False, True], range=[[1, 0], [4, 3]]), legend=None
            ),
        )
        texts = marks.mark_text(align="left", dx=5, baseline="top", fontSize=12.5, color=INK).encode(
            x=alt.X("x:Q", scale=x_scale), y=alt.Y("top:Q", scale=y_scale), text="text:N"
        )
        rows.append(
            (bars + rules + texts).properties(
                width=width,
                height=height,
                title=alt.Title(name, fontSize=14, color=color, offset=6),
            )
        )
    return alt.vconcat(*rows, spacing=14)


@app.function(hide_code=True)
def sandwich_chart(sandwich, limit, beta, width=400, height=250):
    """Left: the three value-iteration sequences and the band between the bounds. Right: the gap."""
    names = ["from the upper bound", "from the lower bound", "from U"]
    keys = ["upper", "lower", "utility"]
    n = np.arange(len(sandwich["upper"]))
    y_max = 3.0 * limit
    y_scale = alt.Scale(domain=[0, y_max], nice=False)
    wide = alt.InlineData(
        values=[
            {"n": int(i), "lower": float(lo), "upper": float(min(up, y_max))}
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
        x=alt.X("n:Q", title="iterations n"),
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
        title=alt.Title("Value iteration from above and from below", subtitle="The band between the bounds closes"),
    )

    gap = sandwich["upper"] - sandwich["lower"]
    gap_data = alt.InlineData(
        values=[{"n": int(i), "gap": float(g)} for i, g in zip(n, gap) if g > 1e-9]
    )
    gap_base = alt.Chart(gap_data).encode(
        x=alt.X("n:Q", title="iterations n"),
        y=alt.Y(
            "gap:Q",
            title="upper bound minus lower bound",
            scale=alt.Scale(type="log"),
            axis=alt.Axis(tickCount=5, format="~g"),
        ),
    )
    gap_chart = (
        gap_base.mark_line(color=NAVY)
        + hover_points(gap_base, [alt.Tooltip("n:Q", title="n"), alt.Tooltip("gap:Q", title="gap", format=".2e")])
    ).properties(
        width=width - 60,
        height=height,
        title=alt.Title("The gap on a log scale", subtitle=f"A factor β = {beta:.2f} per iteration"),
    )
    return alt.hconcat(squeeze, gap_chart, spacing=40)


@app.function(hide_code=True)
def convergence_chart(series, limit, limit_label, title, subtitle, width=820, height=260):
    """Certainty equivalent per stage against the horizon n. series is a list of (name, values, color)."""
    names = [name for name, _, _ in series]
    first_n, n_last = 5, len(series[0][1])  # the first few stages are nearly deterministic
    data = alt.InlineData(
        values=[
            {"n": i + 1, "series": name, "value": float(v)}
            for name, values, _ in series
            for i, v in enumerate(values)
            if i + 1 >= first_n
        ]
    )
    base = alt.Chart(data).encode(
        x=alt.X("n:Q", title="horizon n", scale=alt.Scale(type="log", domain=[first_n, n_last], nice=False)),
        y=alt.Y("value:Q", title="certainty equivalent per stage", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "series:N",
            scale=alt.Scale(domain=names, range=[color for _, _, color in series]),
            legend=alt.Legend(symbolType="stroke"),
        ),
    )
    tips = [
        alt.Tooltip("series:N", title="utility"),
        alt.Tooltip("n:Q", title="n"),
        alt.Tooltip("value:Q", title="per stage", format=".3f"),
    ]
    level = alt.Chart(alt.InlineData(values=[{"v": float(limit), "n": first_n, "t": limit_label}]))
    return (
        level.mark_rule(color=INK, strokeDash=[4, 3], strokeWidth=1.5).encode(y="v:Q")
        + level.mark_text(align="left", dx=6, dy=-10, fontSize=13, color=INK).encode(x="n:Q", y="v:Q", text="t:N")
        + base.mark_line()
        + hover_points(base, tips)
    ).properties(width=width, height=height, title=alt.Title(title, subtitle=subtitle))


@app.function(hide_code=True)
def threshold_chart(thresholds, curves, limits, title, subtitle, width=400, height=280):
    """Certainty equivalent per stage of each threshold policy.

    curves and limits are lists of (name, values over the thresholds, color). Curves are solid
    with a ring on their minimum; limits are dashed.
    """
    names = [name for name, _, _ in curves]
    colors = [color for _, _, color in curves]
    y_scale = alt.Scale(domain=[1.0, 5.0], nice=False)

    def records(items):
        return [
            {"m": int(m), "series": name, "value": float(v), "best": bool(i == int(np.argmin(values)))}
            for name, values, _ in items
            for i, (m, v) in enumerate(zip(thresholds, values))
        ]

    x = alt.X("m:Q", title="repair threshold m",
        scale=alt.Scale(domain=[thresholds[0] - 0.4, thresholds[-1] + 0.4], nice=False), axis=alt.Axis(values=[int(m) for m in thresholds], format="d", grid=False))
    y = alt.Y("value:Q", title="certainty equivalent per stage", scale=y_scale)
    color = alt.Color(
        "series:N", scale=alt.Scale(domain=names, range=colors), legend=alt.Legend(symbolType="stroke")
    )

    layers = []
    for name, values, limit_color in limits:
        layers.append(
            alt.Chart(alt.InlineData(values=records([(name, values, limit_color)])))
            .mark_line(color=limit_color, strokeDash=[5, 4], strokeWidth=1.6, opacity=0.75, clip=True)
            .encode(x=x, y=y)
        )
    base = alt.Chart(alt.InlineData(values=records(curves))).encode(x=x, y=y, color=color)
    layers.append(base.mark_line(clip=True))
    layers.append(
        base.transform_filter("datum.best")
        .mark_point(size=330, filled=False, strokeWidth=2.6, opacity=1, clip=True)
    )
    layers.append(
        hover_points(
            base,
            [
                alt.Tooltip("series:N", title="utility"),
                alt.Tooltip("m:Q", title="threshold"),
                alt.Tooltip("value:Q", title="per stage", format=".3f"),
            ],
        )
    )
    return alt.layer(*layers).properties(
        width=width, height=height, title=alt.Title(title, subtitle=subtitle)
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
    legend_columns=3,
    width=390,
    height=280,
):
    """One curve per risk parameter, in the style of the figures of the paper.

    series is a list of (name, x values, y values, color, dash pattern). reference is
    (value, "x" or "y"): a dotted rule marking the model used in the rest of the notebook.
    markers is a list of (x values, y values, color): dots from a numerical check.
    With step=True the curves are step functions and are nudged apart where they coincide.
    """
    names = [name for name, _, _, _, _ in series]
    nudge = 0.07 if step else 0.0
    records = [
        {
            "series": name,
            "x": float(x),
            "y": float(y) + nudge * (i - (len(series) - 1) / 2),
            "value": float(y),
        }
        for i, (name, xs, ys, _, _) in enumerate(series)
        for x, y in zip(xs, ys)
    ]
    base = alt.Chart(alt.InlineData(values=records)).encode(
        x=alt.X(
            "x:Q",
            title=x_title,
            scale=alt.Scale(domain=x_domain, nice=False) if x_domain else alt.Scale(zero=False, nice=False),
        ),
        y=alt.Y(
            "y:Q",
            title=y_title,
            scale=alt.Scale(domain=y_domain, nice=False),
            axis=alt.Axis(tickMinStep=1) if step else alt.Axis(),
        ),
        color=alt.Color(
            "series:N",
            scale=alt.Scale(domain=names, range=[color for _, _, _, color, _ in series]),
            legend=alt.Legend(symbolType="stroke", columns=legend_columns),
        ),
        strokeDash=alt.StrokeDash(
            "series:N", scale=alt.Scale(domain=names, range=[dash for _, _, _, _, dash in series])
        ),
    )
    layers = []
    if reference is not None:
        value, axis = reference
        mark = alt.Chart(alt.InlineData(values=[{"v": value}])).mark_rule(
            color=MUTED, strokeWidth=1.4, strokeDash=[2, 3]
        )
        if axis == "y":
            layers.append(mark.encode(y=alt.Y("v:Q", scale=alt.Scale(domain=y_domain, nice=False))))
        else:
            layers.append(mark.encode(x=alt.X("v:Q", scale=alt.Scale(zero=False, nice=False))))
    layers.append(base.mark_line(clip=True, interpolate="step-after" if step else "linear"))
    for xs, ys, color in markers or []:
        dots = alt.InlineData(values=[{"x": float(x), "y": float(y)} for x, y in zip(xs, ys)])
        layers.append(
            alt.Chart(dots)
            .mark_point(filled=True, size=70, opacity=1, color=color, stroke="white", strokeWidth=1.2, clip=True)
            .encode(
                x="x:Q",
                y=alt.Y("y:Q", scale=alt.Scale(domain=y_domain, nice=False)),
                tooltip=[
                    alt.Tooltip("x:Q", title=x_title, format=".3f"),
                    alt.Tooltip("y:Q", title="numerical " + y_title, format=".3f"),
                ],
            )
        )
    tips = [
        alt.Tooltip("series:N", title="utility"),
        alt.Tooltip("x:Q", title=x_title, format=".3~f"),
        alt.Tooltip("value:Q", title=y_title, format=".3~f"),
    ]
    layers.append(hover_points(base, tips))
    return alt.layer(*layers).properties(
        width=width, height=height, title=alt.Title(title, subtitle=subtitle)
    )


if __name__ == "__main__":
    app.run()
