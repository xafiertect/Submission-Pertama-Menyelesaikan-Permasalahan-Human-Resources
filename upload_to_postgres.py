"""
Skrip untuk mengunggah dataset bersih HR Attrition & hasil prediksi ke PostgreSQL (Supabase / Neon).

Cara penggunaan:
    python upload_to_postgres.py --url "postgresql://USER:PASSWORD@HOST:5432/DATABASE"
atau dengan environment variable:
    export DATABASE_URL="postgresql://USER:PASSWORD@HOST:5432/DATABASE"
    python upload_to_postgres.py
"""

import argparse
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text


def upload_tables(db_url: str) -> None:
    clean_csv = Path("employee_data_clean.csv")
    pred_csv = Path("employee_attrition_predictions.csv")

    if not clean_csv.exists():
        raise FileNotFoundError("employee_data_clean.csv tidak ditemukan. Jalankan notebook.ipynb terlebih dahulu.")

    # Pastikan format driver kompatibel dengan psycopg2 atau psycopg (v3)
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql://", 1)
    if db_url.startswith("postgresql://"):
        try:
            import psycopg  # noqa: F401
        except ImportError:
            db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)

    engine = create_engine(db_url)

    with engine.connect() as conn:
        version = conn.execute(text("SELECT version();")).scalar()
        print(f"Koneksi PostgreSQL berhasil: {version[:60]}...")

    df_clean = pd.read_csv(clean_csv)
    df_clean.to_sql("employee_attrition", engine, if_exists="replace", index=False)
    print(f"Tabel 'employee_attrition' berhasil diunggah ({len(df_clean)} baris, {len(df_clean.columns)} kolom).")

    if pred_csv.exists():
        df_pred = pd.read_csv(pred_csv)
        df_pred.to_sql("employee_attrition_predictions", engine, if_exists="replace", index=False)
        print(f"Tabel 'employee_attrition_predictions' berhasil diunggah ({len(df_pred)} baris, {len(df_pred.columns)} kolom).")

    print("Selesai mengunggah seluruh tabel ke PostgreSQL.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unggah data HR Attrition ke Supabase/Neon PostgreSQL.")
    parser.add_argument("--url", default=os.environ.get("DATABASE_URL"), help="PostgreSQL connection URI.")
    args = parser.parse_args()

    if not args.url:
        raise ValueError("Berikan connection URI melalui --url atau environment variable DATABASE_URL.")

    upload_tables(args.url)


if __name__ == "__main__":
    main()
