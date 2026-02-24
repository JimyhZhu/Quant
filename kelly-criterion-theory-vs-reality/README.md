# Kelly Criterion: Theory vs Reality
This project backtests SPY to compare Full Kelly, Half Kelly, and Buy & Hold under realistic constraints.

## Theory
Kelly targets maximum long-run log growth. A common approximation for the optimal risky allocation is:

`f* ≈ mu / sigma^2`

where `mu` is expected return and `sigma^2` is return variance.

## Implementation (Detailed)
- **Data**: download adjusted SPY close prices with `yfinance`, then compute daily simple returns `r_t`.
- **Why previous 252 days**: `252` is the standard number of trading days in one year, so the window is long enough to estimate second moments with reasonable stability while still adapting to regime changes.
- **Estimator design**: for each day `t`, estimate
  - `mu_t = mean(r_{t-252}, ..., r_{t-1})`
  - `var_t = var(r_{t-252}, ..., r_{t-1})`
  using only the trailing window.
- **Why this helps `mu` estimation**: `mu` is much noisier than `sigma^2`; sampling error scales roughly as `SE(mu) ~ sigma / sqrt(n)`, so a very short window makes Kelly leverage explode from noise, while a much longer window reacts too slowly.
- **Kelly signal**: compute `f_t = mu_t / var_t`; replace invalid values (`inf`, `nan`) with `0` to avoid unstable exposures.
- **Reality constraints**: clip leverage to long-only and capped range `[0, 3]`.
- **Strategies**:
  - Full Kelly: `f_full = f_t`
  - Half Kelly: `f_half = 0.5 * f_t`
  - Buy & Hold: `f_bh = 1.0`
- **Wealth path**: daily gross return is `1 + f_t * r_t`; cumulative wealth is the running product.
- **Drawdown**: compute from running peak as `DD_t = Wealth_t / Peak_t - 1`.
- **Outputs**: generate `wealth (log scale)`, `leverage f (cap 3x)`, and `drawdown %`, plus a combined 3-panel chart.

## Reality vs Theory
Full Kelly is highly sensitive to estimation error in `mu`, so small forecast noise can create large position swings.
Half Kelly is usually more robust in practice, trading some growth for much smoother drawdowns and better behavior under regime shifts.
