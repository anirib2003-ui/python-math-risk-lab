import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_SIMS = 10_000
MONTHS = 12
INITIAL_CASH = 350_000.0
BASE_MONTHLY_SALES = 600_000.0
INITIAL_AR = 1_200_000.0  # شهران من المبيعات (DSO ≈ 60 يومًا)
FIXED_COSTS = 185_000.0
BASE_VAR_COST_RATIO = 0.62
OVERDRAFT_ANNUAL_RATE = 0.08

DSO_MEAN = 65.0
DSO_STD = 18.0


def generate_correlated_shocks(n_sims: int = N_SIMS, months: int = MONTHS, seed: int = 42):
    """يولّد صدمات مترابطة (مبيعات، DSO، تكاليف) عبر تحليل شوليسكي."""
    rng = np.random.default_rng(seed)

    # مصفوفة ارتباط موجبة التحديد: عند تراجع المبيعات يطول أجل التحصيل
    corr = np.array([
        [1.00, -0.35, 0.25],
        [-0.35, 1.00, 0.30],
        [0.25, 0.30, 1.00],
    ])
    chol = np.linalg.cholesky(corr)

    # صدمة نظامية لكل سيناريو + ضوضاء شهرية
    sys_z = rng.standard_normal((n_sims, 3)) @ chol.T
    monthly_z = rng.standard_normal((n_sims, months, 3)) @ chol.T

    # المبيعات: انحراف معياري نظامي 10% + شهري 8%
    sales_factor = np.clip(1.0 + 0.10 * sys_z[:, 0:1] + 0.08 * monthly_z[:, :, 0], 0.40, 1.60)
    monthly_sales = BASE_MONTHLY_SALES * sales_factor

    # أجل التحصيل DSO (Log-Normal لضمان بقاء القيم موجبة ومنطقية)
    combined_dso_z = (0.75 * sys_z[:, 1:2] + np.sqrt(1.0 - 0.75 ** 2) * monthly_z[:, :, 1])
    sigma_ln = np.sqrt(np.log(1.0 + (DSO_STD / DSO_MEAN) ** 2))
    mu_ln = np.log(DSO_MEAN) - 0.5 * sigma_ln ** 2
    dso_days = np.clip(np.exp(mu_ln + sigma_ln * combined_dso_z), 20.0, 180.0)

    # نسبة التكلفة المتغيرة
    var_cost_ratio = np.clip(
        BASE_VAR_COST_RATIO + 0.03 * sys_z[:, 2:3] + 0.025 * monthly_z[:, :, 2],
        0.45,
        0.88,
    )
    return monthly_sales, dso_days, var_cost_ratio


def simulate_vectorized(monthly_sales: np.ndarray, dso_days: np.ndarray, var_cost_ratio: np.ndarray) -> np.ndarray:
    """محاكاة شعاعية سريعة باستخدام NumPy."""
    n_sims, months = monthly_sales.shape
    cash = np.full(n_sims, INITIAL_CASH)
    receivables = np.full(n_sims, INITIAL_AR)
    cash_paths = np.empty((n_sims, months))
    monthly_rate = OVERDRAFT_ANNUAL_RATE / 12.0

    for t in range(months):
        sales_t = monthly_sales[:, t]
        collect_frac = 30.0 / (30.0 + dso_days[:, t])
        total_ar = receivables + sales_t
        collected = total_ar * collect_frac
        receivables = total_ar - collected

        var_costs = sales_t * var_cost_ratio[:, t]
        overdraft_fee = np.where(cash < 0.0, -cash * monthly_rate, 0.0)
        cash = cash + collected - var_costs - FIXED_COSTS - overdraft_fee
        cash_paths[:, t] = cash

    return cash_paths


def simulate_python_loop(monthly_sales: np.ndarray, dso_days: np.ndarray, var_cost_ratio: np.ndarray) -> np.ndarray:
    """نفس النموذج عبر حلقات Python التقليدية لقياس فرق الأداء."""
    n_sims, months = monthly_sales.shape
    cash_paths = np.empty((n_sims, months))
    monthly_rate = OVERDRAFT_ANNUAL_RATE / 12.0

    for i in range(n_sims):
        cash = INITIAL_CASH
        receivables = INITIAL_AR
        for t in range(months):
            sales_t = monthly_sales[i, t]
            collect_frac = 30.0 / (30.0 + dso_days[i, t])
            total_ar = receivables + sales_t
            collected = total_ar * collect_frac
            receivables = total_ar - collected

            var_costs = sales_t * var_cost_ratio[i, t]
            overdraft_fee = (-cash * monthly_rate) if cash < 0.0 else 0.0
            cash = cash + collected - var_costs - FIXED_COSTS - overdraft_fee
            cash_paths[i, t] = cash

    return cash_paths


def plot_liquidity_stress(cash_paths: np.ndarray, min_cash: np.ndarray, p5_min: float) -> Path:
    months_axis = np.arange(1, MONTHS + 1)
    p5 = np.percentile(cash_paths, 5, axis=0)
    p25 = np.percentile(cash_paths, 25, axis=0)
    p50 = np.percentile(cash_paths, 50, axis=0)
    p75 = np.percentile(cash_paths, 75, axis=0)
    p95 = np.percentile(cash_paths, 95, axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # اللوحة 1: مروحة السيناريوهات عبر 12 شهرًا
    axes[0].fill_between(months_axis, p5, p95, color="#3498db", alpha=0.18, label="P5–P95 Band")
    axes[0].fill_between(months_axis, p25, p75, color="#2980b9", alpha=0.32, label="P25–P75 Band")
    axes[0].plot(months_axis, p50, color="#1b4f72", linewidth=2.2, label="Median (P50)")
    axes[0].axhline(0.0, color="#c0392b", linestyle="--", linewidth=1.6, label="Cash Deficit (0 MAD)")
    axes[0].set_title("12-Month Liquidity Fan Chart (10,000 Scenarios)")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Cash Balance (MAD)")
    axes[0].set_xticks(months_axis)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # اللوحة 2: توزيع أدنى رصيد سيولة خلال السنة
    axes[1].hist(min_cash, bins=45, color="#2b5c8f", edgecolor="white", alpha=0.82)
    axes[1].axvline(0.0, color="#c0392b", linestyle="--", linewidth=1.8, label="Crisis Threshold (0 MAD)")
    axes[1].axvline(p5_min, color="#e67e22", linestyle="--", linewidth=1.8, label=f"P5 Min Cash: {p5_min:,.0f} MAD")
    axes[1].set_title("Distribution of Minimum 12-Month Cash Balance")
    axes[1].set_xlabel("Minimum Cash (MAD)")
    axes[1].set_ylabel("Number of Scenarios")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    chart_path = OUTPUT_DIR / "monte_carlo_liquidity.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return chart_path


def main() -> None:
    sales, dso, var_ratio = generate_correlated_shocks(n_sims=N_SIMS, months=MONTHS, seed=42)

    t0 = time.perf_counter()
    cash_loop = simulate_python_loop(sales, dso, var_ratio)
    loop_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    cash_vec = simulate_vectorized(sales, dso, var_ratio)
    vec_time = time.perf_counter() - t1

    # التحقق العددي: النتائج متطابقة رغم فرق السرعة
    assert cash_vec.shape == (N_SIMS, MONTHS)
    assert np.all(np.isfinite(cash_vec))
    assert np.allclose(cash_vec, cash_loop, rtol=1e-10, atol=1e-6), "Loop vs vectorized mismatch!"

    end_cash = cash_vec[:, -1]
    min_cash = cash_vec.min(axis=1)

    p5_end, p50_end, p95_end = np.percentile(end_cash, [5, 50, 95])
    p5_min, p50_min, p95_min = np.percentile(min_cash, [5, 50, 95])

    prob_crisis = float(np.mean(min_cash < 0.0)) * 100.0
    cvar_95_min = float(min_cash[min_cash <= p5_min].mean())
    recommended_buffer = max(0.0, -float(p5_min))

    # تحليل حساسية بسيط: ارتباط متوسط كل عامل بأدنى رصيد سيولة
    sensitivity = pd.DataFrame({
        "driver": ["avg_monthly_sales", "avg_dso_days", "avg_var_cost_ratio"],
        "corr_with_min_cash": [
            float(np.corrcoef(sales.mean(axis=1), min_cash)[0, 1]),
            float(np.corrcoef(dso.mean(axis=1), min_cash)[0, 1]),
            float(np.corrcoef(var_ratio.mean(axis=1), min_cash)[0, 1]),
        ],
    }).round(4)
    sensitivity.to_csv(OUTPUT_DIR / "sensitivity_analysis.csv", index=False)

    summary = {
        "n_simulations": N_SIMS,
        "python_loop_sec": round(loop_time, 4),
        "numpy_vectorized_sec": round(vec_time, 4),
        "speedup_factor": round(loop_time / max(vec_time, 1e-9), 1),
        "ending_cash_P5_mad": round(float(p5_end), 2),
        "ending_cash_P50_mad": round(float(p50_end), 2),
        "ending_cash_P95_mad": round(float(p95_end), 2),
        "min_cash_P5_mad": round(float(p5_min), 2),
        "min_cash_P50_mad": round(float(p50_min), 2),
        "min_cash_P95_mad": round(float(p95_min), 2),
        "prob_cash_deficit_pct": round(prob_crisis, 2),
        "cvar_95_min_cash_mad": round(cvar_95_min, 2),
        "recommended_buffer_95_mad": round(recommended_buffer, 2),
    }
    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / "liquidity_summary.csv", index=False)

    chart_path = plot_liquidity_stress(cash_vec, min_cash, float(p5_min))

    print("\n=== Performance Benchmark (10,000 x 12) ===")
    print(f"  Python loop:      {summary['python_loop_sec']:.4f} s")
    print(f"  NumPy vectorized: {summary['numpy_vectorized_sec']:.4f} s  ({summary['speedup_factor']}x faster)")
    print("\n=== Liquidity Stress Test Summary (MAD) ===")
    for k, v in summary.items():
        if k not in ("python_loop_sec", "numpy_vectorized_sec", "speedup_factor"):
            print(f"  {k}: {v}")
    print("\n=== Driver Sensitivity vs Minimum Cash ===")
    print(sensitivity.to_string(index=False))
    print(f"\n[OK] Stress test chart saved to: {chart_path}")


if __name__ == "__main__":
    main()