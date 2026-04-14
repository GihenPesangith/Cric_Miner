# benchmark.py
import pandas as pd
import json
import os

# --- File names (change if needed) ---
ODI_FILE = "odi_benchmarks.csv.csv"
TEST_FILE = "test_benchmarks.csv.csv"
T20_FILE = "t20_benchmarks.csv.csv"

def read_csv_safe(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path, dtype=str)  # read as strings to sanitize reliably

def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # strip whitespace from headers
    df.columns = [c.strip() for c in df.columns.astype(str)]

    # common typo fix
    if "Posistion" in df.columns:
        df.rename(columns={"Posistion": "Position"}, inplace=True)

    # map common alias names to canonical names
    alias_map = {
        "Position": ["Position", "position", "PositionNumber", "positionnumber", "pos"],
        "Average": ["Average", "Average ", "Avg", "avg"],
        "Strike_Rate": ["Strike_Rate", "Strike rate", "SR", "sr", "strike_rate", "StrikeRate"],
        "Runs": ["Runs", "runs", "R", "r", "Score", "score"],
        "Innings": ["Innings", "innings", "Inns", "inns"],
        "4s": ["4s", "X4s", "4S", "Fours", "fours"],
        "6s": ["6s", "X6s", "6S", "Sixes", "sixes"],
    }
    renames = {}
    for canon, candidates in alias_map.items():
        for cand in candidates:
            if cand in df.columns:
                renames[cand] = canon
                break
    df = df.rename(columns=renames)
    return df

def clean_numeric_columns(df: pd.DataFrame, cols):
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            continue
        s = df[c].astype(str).fillna("")
        s = s.str.replace(",", "", regex=False)  # remove commas
        s = s.str.replace(r"[^\d\.\-]", "", regex=True)  # keep only digits, dot, minus
        df[c] = pd.to_numeric(s, errors="coerce")
    return df

def build_benchmarks_from_df(df: pd.DataFrame, fmt_name: str):
    df = standardize_columns(df)
    numeric_cols = ["Average", "Strike_Rate", "Runs", "Innings", "4s", "6s", "Position"]
    df = clean_numeric_columns(df, numeric_cols)

    df = df.dropna(subset=["Position"])
    df["Position"] = df["Position"].astype(int)

    out = {}
    grouped = df.groupby("Position")
    for pos, g in grouped:
        avg_min = round(float(g["Average"].mean()), 2) if "Average" in g and g["Average"].notna().any() else 0.0
        sr_min  = round(float(g["Strike_Rate"].mean()), 2) if "Strike_Rate" in g and g["Strike_Rate"].notna().any() else 0.0
        x4s_min = int(g["4s"].median()) if "4s" in g and g["4s"].notna().any() else 0
        x6s_min = int(g["6s"].median()) if "6s" in g and g["6s"].notna().any() else 0
        runs_min = int((g["Runs"] / g["Innings"]).median()) if "Runs" in g and "Innings" in g and g["Runs"].notna().any() else 0

        # ✅ Adjust Average and SR by subtracting 10 for leniency
        avg_min = max(avg_min - 10, 0.0)
        sr_min = max(sr_min - 10, 0.0)

        out[int(pos)] = {
            "Avg_min": avg_min,
            "SR_min": sr_min,
            "X4s_min": x4s_min,
            "X6s_min": x6s_min,
            "Runs_min": runs_min
        }
    return out

def main():
    # read CSVs
    odi = read_csv_safe(ODI_FILE)
    test = read_csv_safe(TEST_FILE)
    t20 = read_csv_safe(T20_FILE)

    odi_bench = build_benchmarks_from_df(odi, "ODI")
    test_bench = build_benchmarks_from_df(test, "Test")
    t20_bench = build_benchmarks_from_df(t20, "T20")

    ROLE_BENCHMARKS = {"ODI": odi_bench, "Test": test_bench, "T20": t20_bench}

    # Write JSON for easy reuse
    out_path = "role_benchmarks.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ROLE_BENCHMARKS, f, indent=2)

    print("ROLE_BENCHMARKS generated and written to", out_path)
    print(json.dumps(ROLE_BENCHMARKS, indent=2))

if __name__ == "__main__":
    main()
