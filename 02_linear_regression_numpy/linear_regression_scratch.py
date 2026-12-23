from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_NAMES = ["n_operations", "headcount", "overtime_hours"]
TRUE_INTERCEPT = 180_000.0
TRUE_WEIGHTS = np.array([42.5, 6_800.0, 115.0])


def generate_cost_dataset(n_samples: int = 360, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """يولّد بيانات اصطناعية لتكاليف تشغيلية شهرية بالدرهم المغربي."""
    rng = np.random.default_rng(seed)
    n_operations = rng.uniform(1_000, 5_000, size=n_samples)
    headcount = np.clip(0.004 * n_operations + rng.normal(10.0, 4.0, size=n_samples), 6.0, 45.0)
    overtime_hours = np.clip(0.02 * n_operations + rng.normal(60.0, 25.0, size=n_samples), 0.0, 300.0)

    X = np.column_stack([n_operations, headcount, overtime_hours])
    noise = rng.normal(0.0, 8_500.0, size=n_samples)
    y = TRUE_INTERCEPT + X @ TRUE_WEIGHTS + noise
    return X, y


def train_test_split_manual(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y))
    n_test = int(len(y) * test_ratio)
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def standardize_fit_transform(X_train: np.ndarray, X_test: np.ndarray):
    """تقييس Z-score بدون Data Leakage: الإحصاءات تُحسب من التدريب فقط."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    return (X_train - mean) / std, (X_test - mean) / std, mean, std


def gradient_descent(X: np.ndarray, y: np.ndarray, lr: float, epochs: int = 1000) -> dict:
    """يبني الانحدار الخطي عبر Batch Gradient Descent باستخدام NumPy فقط."""
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0
    history = []

    for _ in range(epochs):
        y_pred = X @ w + b
        error = y_pred - y
        mse = float(np.mean(error ** 2))

        if not np.isfinite(mse) or mse > 1e20:
            return {"w": w, "b": b, "history": history, "status": "DIVERGED"}

        history.append(mse)
        dw = (2.0 / n_samples) * (X.T @ error)
        db = (2.0 / n_samples) * float(np.sum(error))

        w -= lr * dw
        b -= lr * db

    return {"w": w, "b": b, "history": history, "status": "CONVERGED"}


def normal_equation(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """الحل التحليلي المباشر: theta = (X^T X)^+ X^T y."""
    X_b = np.column_stack([np.ones(len(y)), X])
    theta = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
    return theta[1:], float(theta[0])


def unscale_parameters(w_scaled: np.ndarray, b_scaled: float, mean: np.ndarray, std: np.ndarray):
    """يعيد المعاملات إلى الوحدات الأصلية بالدرهم لتسهيل التفسير المحاسبي."""
    w_orig = w_scaled / std
    b_orig = b_scaled - float(np.sum((w_scaled * mean) / std))
    return w_orig, b_orig


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    error = y_true - y_pred
    rmse = float(np.sqrt(np.mean(error ** 2)))
    mae = float(np.mean(np.abs(error)))
    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    return {"RMSE_MAD": round(rmse, 2), "MAE_MAD": round(mae, 2), "R2": round(r2, 6)}


def plot_diagnostics(results: dict, y_test: np.ndarray, y_pred: np.ndarray) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # اللوحة 1: منحنى الخطأ MSE لمعدلات التعلّم المستقرة
    for lr, res in results.items():
        if res["status"] == "CONVERGED":
            axes[0].plot(res["history"], label=f"alpha = {lr}")
    axes[0].set_yscale("log")
    axes[0].set_title("Gradient Descent Convergence (Log MSE Loss)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE (Log Scale)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # اللوحة 2: القيم الحقيقية مقابل المتوقعة على بيانات الاختبار
    axes[1].scatter(y_test, y_pred, alpha=0.7, color="#2b5c8f", edgecolor="white")
    low = min(y_test.min(), y_pred.min())
    high = max(y_test.max(), y_pred.max())
    axes[1].plot([low, high], [low, high], color="#c0392b", linestyle="--", label="Ideal Fit (y = y_hat)")
    axes[1].set_title("Test Set: Actual vs Predicted Monthly Cost (MAD)")
    axes[1].set_xlabel("Actual Cost (MAD)")
    axes[1].set_ylabel("Predicted Cost (MAD)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out_path = OUTPUT_DIR / "gradient_descent_diagnostics.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    X, y = generate_cost_dataset(n_samples=360, seed=42)
    X_train, X_test, y_train, y_test = train_test_split_manual(X, y, test_ratio=0.2, seed=42)
    X_train_s, X_test_s, mean, std = standardize_fit_transform(X_train, X_test)

    # فحص أكبر قيمة ذاتية لمصفوفة Hessian لمعرفة حد الاستقرار النظري
    hessian = (2.0 / len(y_train)) * (X_train_s.T @ X_train_s)
    max_eig = float(np.max(np.linalg.eigvalsh(hessian)))
    print(f"[INFO] Hessian max eigenvalue: {max_eig:.4f} -> theoretical stability limit: alpha < {2.0 / max_eig:.4f}")

    alphas = [0.001, 0.05, 0.1, 0.55]
    results = {}
    print("\n=== Learning Rate Experiment ===")
    for lr in alphas:
        res = gradient_descent(X_train_s, y_train, lr=lr, epochs=1000)
        results[lr] = res
        final_mse = f"{res['history'][-1]:,.2f}" if res["history"] else "N/A"
        print(f"  alpha={lr:<5} | status={res['status']:<9} | steps={len(res['history']):<4} | final_MSE={final_mse}")

    best_gd = results[0.1]
    w_gd_orig, b_gd_orig = unscale_parameters(best_gd["w"], best_gd["b"], mean, std)

    w_ne_s, b_ne_s = normal_equation(X_train_s, y_train)
    w_ne_orig, b_ne_orig = unscale_parameters(w_ne_s, b_ne_s, mean, std)

    # التحقق الرياضي: Gradient Descent يطابق Normal Equation
    assert np.allclose(w_gd_orig, w_ne_orig, rtol=1e-4, atol=1e-2), "GD weights did not converge to Normal Equation!"
    assert np.isclose(b_gd_orig, b_ne_orig, rtol=1e-4, atol=1e-1), "GD intercept did not converge to Normal Equation!"

    comparison = pd.DataFrame({
        "parameter": ["fixed_cost_intercept"] + FEATURE_NAMES,
        "true_dgp": [TRUE_INTERCEPT] + TRUE_WEIGHTS.tolist(),
        "gradient_descent": [b_gd_orig] + w_gd_orig.tolist(),
        "normal_equation": [b_ne_orig] + w_ne_orig.tolist(),
    }).round(4)
    comparison.to_csv(OUTPUT_DIR / "parameter_comparison.csv", index=False)

    y_test_pred = X_test_s @ best_gd["w"] + best_gd["b"]
    metrics = regression_metrics(y_test, y_test_pred)
    chart_path = plot_diagnostics(results, y_test, y_test_pred)

    print("\n=== Parameter Recovery (MAD Units) ===")
    print(comparison.to_string(index=False))
    print("\n=== Test Set Metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"\n[OK] Diagnostic plot saved to: {chart_path}")


if __name__ == "__main__":
    main()