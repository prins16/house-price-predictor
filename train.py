"""CLI entry point to train and benchmark scikit-learn house price models."""

from ml_pipeline import DEFAULT_DATA_PATH, train_from_csv


def main() -> None:
    bundle = train_from_csv(DEFAULT_DATA_PATH, save=True)
    print(f"Dataset rows: {bundle['dataset_rows']} (train={bundle['train_rows']}, test={bundle['test_rows']})")
    print(f"Best model (5-fold CV R2): {bundle['best_model_name']}\n")
    print(f"{'Model':<22} {'CV R2':>9} {'Test R2':>9} {'MAE':>12} {'RMSE':>12} {'MAPE':>8}")
    print("-" * 76)
    for name, m in bundle["metrics"].items():
        print(
            f"{name:<22} "
            f"{m['cv_r2_mean']:>9.4f} "
            f"{m['r2']:>9.4f} "
            f"{m['mae']:>12,.0f} "
            f"{m['rmse']:>12,.0f} "
            f"{m['mape']*100:>7.2f}%"
        )


if __name__ == "__main__":
    main()
