from pathlib import Path
import pandas as pd

from pricing_engine.data_uci import make_sku_week_panel

RAW_PATH = Path("data/Online Retail.xlsx")
OUT_PATH = Path("data/processed/uci_sku_week.parquet")

def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Missing raw file: {RAW_PATH}")

    print("Loading raw UCI Online Retail…")
    df_raw = pd.read_excel(RAW_PATH)

    print("Building SKU-week panel…")
    panel = make_sku_week_panel(df_raw)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Writing parquet → {OUT_PATH}")
    panel.to_parquet(OUT_PATH, index=False)

    print("Done.")

if __name__ == "__main__":
    main()
