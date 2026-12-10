import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = Path("model/attrition_model.joblib")
DEFAULT_INPUT = Path("employee_data.csv")
DEFAULT_OUTPUT = Path("employee_attrition_predictions.csv")
DROP_COLS = ["EmployeeId", "EmployeeCount", "Over18", "StandardHours", "Attrition"]


def categorize_risk(prob: float) -> str:
    if prob > 0.60:
        return "High Risk"
    if prob > 0.30:
        return "Medium Risk"
    return "Low Risk"


def predict_attrition(input_path: Path, output_path: Path, model_path: Path = MODEL_PATH) -> pd.DataFrame:
    if not model_path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di '{model_path}'. Jalankan notebook.ipynb terlebih dahulu untuk melatih dan menyimpan model."
        )
    if not input_path.exists():
        raise FileNotFoundError(f"File input tidak ditemukan di '{input_path}'.")

    model = joblib.load(model_path)
    df = pd.read_csv(input_path)

    # Jika menggunakan employee_data.csv yang memiliki kolom Attrition, fokus pada baris tanpa label (NaN)
    if "Attrition" in df.columns and df["Attrition"].isna().any():
        target_df = df[df["Attrition"].isna()].copy()
        print(f"Memilih {len(target_df)} baris karyawan tanpa label Attrition untuk diprediksi.")
    else:
        target_df = df.copy()
        print(f"Memprediksi seluruh {len(target_df)} baris data dari {input_path}.")

    feature_df = target_df.drop(columns=[c for c in DROP_COLS if c in target_df.columns])

    probabilities = model.predict_proba(feature_df)[:, 1]
    predictions = model.predict(feature_df)

    result_cols = [c for c in ["EmployeeId", "Age", "Department", "JobRole", "JobLevel", "MonthlyIncome", "OverTime", "YearsAtCompany"] if c in target_df.columns]
    result_df = target_df[result_cols].copy()
    rounded_proba = np.round(probabilities, 4)
    result_df["AttritionProbability"] = rounded_proba
    result_df["PredictedAttrition"] = predictions.astype(int)
    result_df["RiskCategory"] = [categorize_risk(p) for p in rounded_proba]
    result_df = result_df.sort_values("AttritionProbability", ascending=False)

    result_df.to_csv(output_path, index=False)
    return result_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Prediksi risiko attrition karyawan PT Jaya Jaya Maju.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path file CSV data karyawan.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Path file CSV output hasil prediksi.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path file model .joblib.")
    args = parser.parse_args()

    result_df = predict_attrition(args.input, args.output, args.model)

    print("\n=== Ringkasan Hasil Prediksi ===")
    print(f"Total karyawan diprediksi : {len(result_df)}")
    print(f"Diprediksi Bertahan (0)   : {(result_df['PredictedAttrition'] == 0).sum()}")
    print(f"Diprediksi Keluar (1)     : {(result_df['PredictedAttrition'] == 1).sum()}")
    print("\nDistribusi Kategori Risiko:")
    print(result_df["RiskCategory"].value_counts().to_string())
    print("\nTop 10 Karyawan dengan Risiko Attrition Tertinggi:")
    print(result_df.head(10).to_string(index=False))
    print(f"\nHasil lengkap disimpan ke: {args.output}")


if __name__ == "__main__":
    main()
