import os
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

for directory in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

API_URL = os.getenv("FX_API_URL", "https://open.er-api.com/v6/latest/USD")
SNAPSHOT_FILE = RAW_DIR / "fx_live_snapshots.csv"

PAIRS = ["EUR_MAD", "USD_MAD", "GBP_MAD"]
PORTFOLIO_MAD = 1_000_000.0
WEIGHTS = np.array([0.60, 0.30, 0.10])
Z_95 = 1.6448536269514722
Z_99 = 2.3263478740408408
TRADING_DAYS = 252

DEFAULT_ANCHOR_RATES = {
    "EUR_MAD": 10.80,
    "USD_MAD": 10.00,
    "GBP_MAD": 12.60,
}


def fetch_live_rates(url: str = API_URL, retries: int = 3, timeout: int = 10) -> dict | None:
    """يسحب لقطة أسعار الصرف ويحسب الأسعار المتقاطعة مقابل الدرهم المغربي."""
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            payload = response.json()

            rates = payload.get("rates")
            if not isinstance(rates, dict):
                raise ValueError("Missing 'rates' object in API payload.")

            for code in ("MAD", "EUR", "GBP"):
                if code not in rates or not isinstance(rates[code], (int, float)) or rates[code] <= 0:
                    raise ValueError(f"Invalid or missing currency rate: {code}")

            usd_mad = float(rates["MAD"])
            eur_mad = usd_mad / float(rates["EUR"])
            gbp_mad = usd_mad / float(rates["GBP"])

            snapshot = {
                "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "EUR_MAD": round(eur_mad, 6),
                "USD_MAD": round(usd_mad, 6),
                "GBP_MAD": round(gbp_mad, 6),
                "source": "LIVE_API",
            }
            save_live_snapshot(snapshot)
            print(f"[OK] Live snapshot fetched: {snapshot}")
            return snapshot
        except (requests.RequestException, ValueError) as exc:
            print(f"[WARN] Attempt {attempt}/{retries} failed: {exc}")
            if attempt < retries:
                time.sleep(2 ** (attempt - 1))

    print("[WARN] Falling back to indicative anchor rates (offline/API unavailable).")
    return None


def save_live_snapshot(snapshot: dict) -> None:
    """يحفظ اللقطات اليومية مع منع تكرار نفس التاريخ."""
    new_row = pd.DataFrame([snapshot])
    if SNAPSHOT_FILE.exists():
        existing = pd.read_csv(SNAPSHOT_FILE)
        combined = pd.concat([existing, new_row], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    else:
        combined = new_row
    combined.to_csv(SNAPSHOT_FILE, index=False)


def generate_synthetic_history(anchor: dict, n_days: int = TRADING_DAYS, seed: int = 42) -> pd.DataFrame:
    """يولّد سلسلة تاريخية تجريبية (GBM مترابط) لاختبار حسابات VaR عند غياب API تاريخي."""
    rng = np.random.default_rng(seed)
    mu_annual = np.array([0.005, 0.010, 0.008])
    sigma_annual = np.array([0.045, 0.085, 0.078])
    corr = np.array([
        [1.00, 0.45, 0.65],
        [0.45, 1.00, 0.55],
        [0.65, 0.55, 1.00],
    ])

    chol = np.linalg.cholesky(corr)
    dt = 1.0 / TRADING_DAYS
    z = rng.standard_normal((n_days - 1, len(PAIRS))) @ chol.T
    log_rets = (mu_annual - 0.5 * sigma_annual ** 2) * dt + sigma_annual * np.sqrt(dt) * z

    init_prices = np.array([anchor[p] for p in PAIRS])
    prices = np.vstack([init_prices, init_prices * np.exp(np.cumsum(log_rets, axis=0))])

    dates = pd.bdate_range(end=datetime.now(timezone.utc).date(), periods=n_days)
    df = pd.DataFrame(prices, columns=PAIRS)
    df.insert(0, "date", dates.strftime("%Y-%m-%d"))
    df["source"] = "SYNTHETIC_DEMO"
    return df


def validate_fx_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """يتحقق من جودة السلسلة الزمنية: الأعمدة، التكرار، القيم المفقودة، والإيجابية."""
    required = ["date"] + PAIRS
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    clean = df.copy()
    clean["date"] = pd.to_datetime(clean["date"])
    clean = clean.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    if clean[PAIRS].isna().any().any():
        print("[WARN] Missing FX values detected; applying forward-fill then dropna.")
        clean[PAIRS] = clean[PAIRS].ffill()
        clean = clean.dropna(subset=PAIRS).reset_index(drop=True)

    if (clean[PAIRS] <= 0).any().any():
        raise ValueError("Non-positive exchange rate detected.")

    return clean


def compute_risk_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, dict]:
    """يحسب العوائد اللوغاريتمية والتقلب والارتباط ومؤشرات VaR وES."""
    log_returns = np.log(df[PAIRS] / df[PAIRS].shift(1)).dropna()
    daily_mean = log_returns.mean()
    daily_std = log_returns.std(ddof=1)
    ann_vol = daily_std * np.sqrt(TRADING_DAYS)

    corr_matrix = log_returns.corr()
    cov_matrix = log_returns.cov(ddof=1).to_numpy()

    port_returns = log_returns[PAIRS].to_numpy() @ WEIGHTS
    port_mu = float(np.mean(port_returns))
    port_sigma = float(np.std(port_returns, ddof=1))

    # تحقق رياضي: التباين المباشر يجب أن يطابق الصيغة المصفوفية w^T * Cov * w
    matrix_var = float(WEIGHTS.T @ cov_matrix @ WEIGHTS)
    direct_var = float(np.var(port_returns, ddof=1))
    assert np.isclose(matrix_var, direct_var, rtol=1e-10), "Portfolio variance mismatch!"

    param_var_95 = max(0.0, -(port_mu - Z_95 * port_sigma))
    param_var_99 = max(0.0, -(port_mu - Z_99 * port_sigma))

    q05 = float(np.percentile(port_returns, 5))
    q01 = float(np.percentile(port_returns, 1))
    hist_var_95 = max(0.0, -q05)
    hist_var_99 = max(0.0, -q01)
    es_95 = max(0.0, -float(port_returns[port_returns <= q05].mean()))

    summary = pd.DataFrame({
        "daily_mean_pct": daily_mean * 100,
        "daily_vol_pct": daily_std * 100,
        "annualized_vol_pct": ann_vol * 100,
    }).round(4)

    portfolio_metrics = {
        "portfolio_mad": PORTFOLIO_MAD,
        "parametric_var_95_pct": round(param_var_95 * 100, 4),
        "parametric_var_95_mad": round(param_var_95 * PORTFOLIO_MAD, 2),
        "historical_var_95_pct": round(hist_var_95 * 100, 4),
        "historical_var_95_mad": round(hist_var_95 * PORTFOLIO_MAD, 2),
        "parametric_var_99_pct": round(param_var_99 * 100, 4),
        "parametric_var_99_mad": round(param_var_99 * PORTFOLIO_MAD, 2),
        "historical_var_99_pct": round(hist_var_99 * 100, 4),
        "historical_var_99_mad": round(hist_var_99 * PORTFOLIO_MAD, 2),
        "expected_shortfall_95_pct": round(es_95 * 100, 4),
        "expected_shortfall_95_mad": round(es_95 * PORTFOLIO_MAD, 2),
        "data_source_mode": df["source"].iloc[-1],
    }

    port_series = pd.Series(port_returns, index=df["date"].iloc[1:].values, name="portfolio_log_return")
    return summary, corr_matrix, port_series, portfolio_metrics


def plot_fx_report(df: pd.DataFrame, port_series: pd.Series, metrics: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # اللوحة 1: تطور الأسعار موحّدًا عند قاعدة 100
    for pair in PAIRS:
        indexed = df[pair] / df[pair].iloc[0] * 100.0
        axes[0].plot(df["date"], indexed, label=pair, linewidth=1.6)
    axes[0].set_title(f"FX Evolution (Base 100) — [{metrics['data_source_mode']}]")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Index (Base = 100)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # اللوحة 2: توزيع عوائد المحفظة مع خطوط VaR
    pct_returns = port_series * 100.0
    axes[1].hist(pct_returns, bins=30, edgecolor="white", alpha=0.8, color="#2b5c8f")
    axes[1].axvline(-metrics["historical_var_95_pct"], color="#e67e22", linestyle="--", linewidth=1.8,
                    label=f"Hist VaR 95%: -{metrics['historical_var_95_pct']:.2f}%")
    axes[1].axvline(-metrics["historical_var_99_pct"], color="#c0392b", linestyle="--", linewidth=1.8,
                    label=f"Hist VaR 99%: -{metrics['historical_var_99_pct']:.2f}%")
    axes[1].set_title("Portfolio Daily Log Returns & 1-Day VaR")
    axes[1].set_xlabel("Daily Return (%)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    chart_path = OUTPUT_DIR / "fx_risk_report.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return chart_path


def main() -> None:
    live = fetch_live_rates()
    anchor = {p: live[p] for p in PAIRS} if live else DEFAULT_ANCHOR_RATES

    raw_history = generate_synthetic_history(anchor=anchor, n_days=TRADING_DAYS, seed=42)
    clean_df = validate_fx_dataframe(raw_history)
    clean_df.to_csv(PROCESSED_DIR / "fx_history_clean.csv", index=False)

    summary, corr_matrix, port_series, metrics = compute_risk_metrics(clean_df)
    summary.to_csv(OUTPUT_DIR / "fx_pair_summary.csv")
    corr_matrix.round(4).to_csv(OUTPUT_DIR / "fx_correlation_matrix.csv")
    pd.DataFrame([metrics]).to_csv(OUTPUT_DIR / "portfolio_var_summary.csv", index=False)

    chart_path = plot_fx_report(clean_df, port_series, metrics)

    print("\n=== Pair Volatility Summary ===")
    print(summary)
    print("\n=== Correlation Matrix ===")
    print(corr_matrix.round(4))
    print("\n=== Portfolio 1-Day VaR & ES (1,000,000 MAD) ===")
    for key, val in metrics.items():
        print(f"  {key}: {val}")
    print(f"\n[OK] Chart saved to: {chart_path}")


if __name__ == "__main__":
    main()