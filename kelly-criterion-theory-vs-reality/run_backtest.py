import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf


def fetch_returns(symbol: str, start: str, end: str) -> pd.Series:
    data = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
    if data.empty:
        raise ValueError(f"No data returned for {symbol} in [{start}, {end}]")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna()
    returns = close.pct_change().dropna()
    if isinstance(returns, pd.DataFrame):
        returns = returns.iloc[:, 0]
    returns.name = "ret"
    return returns


def compute_kelly_f(returns: pd.Series, window: int, cap: float) -> pd.Series:
    # Use only prior returns to avoid look-ahead bias.
    shifted = returns.shift(1)
    mu = shifted.rolling(window=window, min_periods=window).mean()
    var = shifted.rolling(window=window, min_periods=window).var()

    raw_f = mu / var
    raw_f = raw_f.replace([np.inf, -np.inf], np.nan)
    raw_f = raw_f.fillna(0.0)
    return raw_f.clip(lower=0.0, upper=cap)


def run_strategy(returns: pd.Series, leverage: pd.Series, initial_wealth: float = 1.0):
    leverage = leverage.reindex(returns.index).fillna(0.0)
    gross = 1.0 + leverage * returns
    gross = gross.clip(lower=1e-12)
    wealth = initial_wealth * gross.cumprod()
    wealth.name = "wealth"

    running_max = wealth.cummax()
    drawdown = wealth / running_max - 1.0
    drawdown.name = "drawdown"
    return wealth, drawdown


def plot_results(
    df: pd.DataFrame,
    cap: float,
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-darkgrid")

    full_c = "#d62728"
    half_c = "#2ca02c"
    bh_c = "#9ea0a6"
    lev_c = "#9b59b6"

    # Panel 1: Wealth (log scale)
    fig1, ax1 = plt.subplots(figsize=(11, 4.2))
    ax1.plot(df.index, df["wealth_full"], color=full_c, label="Full Kelly (Aggressive)", linewidth=1.8)
    ax1.plot(df.index, df["wealth_half"], color=half_c, label="Half Kelly (Optimal)", linewidth=1.8)
    ax1.plot(df.index, df["wealth_bh"], color=bh_c, label="Buy & Hold SPY", linewidth=1.5, linestyle="--")
    ax1.set_yscale("log")
    ax1.set_title("Kelly Criterion Battle: SPY (Log Scale)")
    ax1.set_ylabel("Wealth (log)")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)
    ax1.text(
        df.index[-1],
        df["wealth_full"].iloc[-1],
        f"{df['wealth_full'].iloc[-1]:.2f}x",
        color=full_c,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax1.text(
        df.index[-1],
        df["wealth_half"].iloc[-1],
        f"{df['wealth_half'].iloc[-1]:.2f}x",
        color=half_c,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="center",
    )
    fig1.tight_layout()
    fig1.savefig(out_dir / "wealth_log.png", dpi=150)
    plt.close(fig1)

    # Panel 2: Kelly leverage ratio
    fig2, ax2 = plt.subplots(figsize=(11, 4.2))
    ax2.plot(df.index, df["f_full"], color=lev_c, label="Kelly Fraction (f*)", linewidth=1.5)
    ax2.axhline(1.0, color="#333333", linestyle=":", linewidth=1.3, label="100% Invested")
    ax2.set_title(f"Leverage Ratio (Capped at {cap:.0f}x)")
    ax2.set_ylabel("Leverage")
    ax2.set_ylim(-0.1, cap + 0.15)
    ax2.legend(loc="center right")
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(out_dir / "leverage_f_capped_3x.png", dpi=150)
    plt.close(fig2)

    # Panel 3: Drawdown risk
    fig3, ax3 = plt.subplots(figsize=(11, 4.2))
    ax3.fill_between(df.index, 100 * df["dd_full"], 0.0, color=full_c, alpha=0.30, label="Full Kelly Drawdown")
    ax3.plot(df.index, 100 * df["dd_half"], color=half_c, linewidth=1.5, label="Half Kelly Drawdown")
    ax3.set_title("Drawdown Risk (Why Full Kelly is Dangerous)")
    ax3.set_ylabel("Drawdown %")
    ax3.set_ylim(min(100 * df["dd_full"].min() * 1.05, -60), 2)
    ax3.legend(loc="lower left")
    ax3.grid(alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(out_dir / "drawdown_percent.png", dpi=150)
    plt.close(fig3)

    # Combined 3-panel figure, matching the reference layout.
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)

    axes[0].plot(df.index, df["wealth_full"], color=full_c, label="Full Kelly (Aggressive)", linewidth=1.8)
    axes[0].plot(df.index, df["wealth_half"], color=half_c, label="Half Kelly (Optimal)", linewidth=1.8)
    axes[0].plot(df.index, df["wealth_bh"], color=bh_c, label="Buy & Hold SPY", linewidth=1.5, linestyle="--")
    axes[0].set_yscale("log")
    axes[0].set_title("Kelly Criterion Battle: SPY (Log Scale)")
    axes[0].set_ylabel("Wealth (Log)")
    axes[0].legend(loc="upper left")
    axes[0].text(df.index[-1], df["wealth_full"].iloc[-1], f"{df['wealth_full'].iloc[-1]:.2f}x", color=full_c, fontsize=10, fontweight="bold")
    axes[0].text(df.index[-1], df["wealth_half"].iloc[-1], f"{df['wealth_half'].iloc[-1]:.2f}x", color=half_c, fontsize=10, fontweight="bold")

    axes[1].plot(df.index, df["f_full"], color=lev_c, label="Kelly Fraction (f*)", linewidth=1.5)
    axes[1].axhline(1.0, color="#333333", linestyle=":", linewidth=1.3, label="100% Invested")
    axes[1].set_title(f"Leverage Ratio (Capped at {cap:.0f}x)")
    axes[1].set_ylabel("Leverage (f)")
    axes[1].set_ylim(-0.1, cap + 0.15)
    axes[1].legend(loc="center right")

    axes[2].fill_between(df.index, 100 * df["dd_full"], 0.0, color=full_c, alpha=0.30, label="Full Kelly Drawdown")
    axes[2].plot(df.index, 100 * df["dd_half"], color=half_c, linewidth=1.5, label="Half Kelly Drawdown")
    axes[2].set_title("Drawdown Risk (Why Full Kelly is Dangerous)")
    axes[2].set_ylabel("Drawdown %")
    axes[2].set_ylim(min(100 * df["dd_full"].min() * 1.05, -60), 2)
    axes[2].legend(loc="lower left")

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "kelly_theory_vs_reality.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="SPY backtest: Full Kelly vs Half Kelly vs Buy & Hold"
    )
    parser.add_argument("--symbol", default="SPY", help="Ticker symbol (default: SPY)")
    parser.add_argument("--start", default="2016-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default="2024-01-01", help="End date YYYY-MM-DD")
    parser.add_argument("--window", type=int, default=252, help="Rolling window size")
    parser.add_argument("--cap", type=float, default=3.0, help="Leverage cap")
    parser.add_argument("--out", default="plots", help="Output folder")
    args = parser.parse_args()

    returns = fetch_returns(args.symbol, args.start, args.end)
    f_full = compute_kelly_f(returns, window=args.window, cap=args.cap)
    f_half = 0.5 * f_full
    f_bh = pd.Series(1.0, index=returns.index, name="f_bh")

    wealth_full, dd_full = run_strategy(returns, f_full)
    wealth_half, dd_half = run_strategy(returns, f_half)
    wealth_bh, dd_bh = run_strategy(returns, f_bh)

    df = pd.DataFrame(
        {
            "ret": returns,
            "f_full": f_full,
            "f_half": f_half,
            "f_bh": f_bh,
            "wealth_full": wealth_full,
            "wealth_half": wealth_half,
            "wealth_bh": wealth_bh,
            "dd_full": dd_full,
            "dd_half": dd_half,
            "dd_bh": dd_bh,
        }
    )

    out_dir = Path(args.out)
    plot_results(df, cap=args.cap, out_dir=out_dir)

    print("Done. Plots saved to:", out_dir.resolve())
    print("  - wealth_log.png")
    print("  - leverage_f_capped_3x.png")
    print("  - drawdown_percent.png")
    print("  - kelly_theory_vs_reality.png")


if __name__ == "__main__":
    main()
