# app.py
import time
import os
import json
import numpy as np
import pandas as pd
import streamlit as st
from mlxtend.frequent_patterns import apriori as ml_apriori, association_rules
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import plotly.express as px
from datetime import date

st.set_page_config(page_title="🏏 CricMiner", layout="wide")

# -----------------------------------------------------------------------------
# 1. LOAD OPTIONAL EMBEDDED BENCHMARKS
# -----------------------------------------------------------------------------
ROLE_BENCHMARKS = {}
for candidate in ("benchmarks.json", "role_benchmarks.json"):
    if os.path.exists(candidate):
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                ROLE_BENCHMARKS = json.load(f)
            st.sidebar.success(f"Loaded embedded benchmarks from {candidate}")
            break
        except Exception as e:
            st.sidebar.warning(f"Found {candidate} but failed to read: {e}")
            ROLE_BENCHMARKS = {}
if not ROLE_BENCHMARKS:
    st.sidebar.info("No embedded benchmarks found — using built-in defaults.")

# -----------------------------------------------------------------------------
# 2. STYLING
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
body, .markdown-text-container { font-family: "Poppins", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
.small-card { background: #fff; border-radius: 12px; padding: 14px; box-shadow: 0 6px 18px rgba(39, 53, 75, 0.06); }
.help-block { background: #fff; padding: 12px; border-radius: 10px; box-shadow: 0 3px 10px rgba(0,0,0,0.04); }
.metric-box .stMetric { border-radius: 12px; padding: 14px; background: #f6f8fa; }
.dataframe th { background: linear-gradient(180deg, #2c3e50 0%, #2b3a45 100%); color: #fff; }
</style>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 3. HELPERS / SAMPLE DATA
# -----------------------------------------------------------------------------
def sample_players_df(match_type: str = "White Ball (ODI/T20)"):
    df = pd.DataFrame(
        {
            "Player": [
                "D Gihen","A Pahum","S Upek","T Himeth","A Caldera","F Jayasuriya",
                "G Kohli","H Smith","I Williamson","J Stokes",
            ],
            "Average": [52.3, 28.5, 41.2, 22.7, 35.5, 47.1, 58.9, 44.0, 39.6, 46.8],
            "Strike_rate": [45.2, 78.4, 70.5, 82.1, 76.3, 65.0, 90.4, 120.5, 110.2, 95.1],
            "Runs": [720, 420, 590, 380, 540, 680, 1200, 980, 860, 740],
            "X4s": [60, 28, 45, 22, 40, 55, 110, 95, 84, 68],
            "X6s": [18, 4, 12, 3, 10, 15, 30, 45, 28, 22],
        }
    )
    df["PositionNumber"] = [1, 4, 2, 6, 5, 1, 3, 4, 2, 5]
    df["MatchType"] = match_type
    return df

# -----------------------------------------------------------------------------
# 4. ESPNCRICINFO SCRAPER (FIXED & ROBUST)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=True)
def scrape_scorecard(url: str, match_type: str = "White Ball (ODI/T20)") -> pd.DataFrame:
    """
    Robust scraper for ESPNcricinfo scorecards using Selenium.
    FIXED: Handles dynamic classes and missing columns for single matches.
    """
    try:
        from bs4 import BeautifulSoup
    except Exception:
        raise RuntimeError("Missing dependency 'beautifulsoup4'. Install with: pip install beautifulsoup4")

    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.service import Service
        from selenium.webdriver.chrome.options import Options
        from webdriver_manager.chrome import ChromeDriverManager
    except Exception as e:
        raise RuntimeError(f"Selenium/Webdriver error: {e}")

    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36"
    )

    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    try:
        driver.get(url)
        time.sleep(4)  # Give JS time to render
        soup = BeautifulSoup(driver.page_source, "html.parser")
    finally:
        try:
            driver.quit()
        except Exception:
            pass

    all_rows = []
    # Find all tables on the page
    tables = soup.find_all("table")

    for table in tables:
        # Check headers to confirm it is a Batting Table (must have Runs and Balls)
        headers = [th.get_text(strip=True).lower() for th in table.find_all("th")]
        
        # Loose check for 'runs' (r) and 'balls' (b) columns
        has_runs = any(x in headers for x in ['r', 'runs'])
        has_balls = any(x in headers for x in ['b', 'balls'])
        
        if not (has_runs and has_balls):
            continue

        rows = table.find_all("tr")
        batting_pos = 1
        
        for row in rows:
            cols = row.find_all("td")
            # Scorecard rows usually have many columns (Player, Dismissal, R, B, M, 4s, 6s, SR)
            if len(cols) < 5:
                continue
                
            player_cell = cols[0]
            player_text = player_cell.get_text(" ", strip=True)
            
            # Filter out non-player rows
            ignored = ["extras", "total", "did not bat", "fall of wickets", "to bat"]
            if not player_text or any(x in player_text.lower() for x in ignored):
                continue
            
            # Skip if it's a header row repeated in body
            if "runs" in player_text.lower(): continue

            def clean_val(txt):
                return txt.replace("-", "0").replace(",", "").strip()

            try:
                col_texts = [c.get_text(strip=True) for c in cols]
                
                # Heuristics for Cricinfo Column Layout:
                # [Player] [Dismissal] [R] [B] ... [4s] [6s] [SR]
                
                # RUNS: Find the first pure number column after index 1
                runs = 0.0
                runs_found = False
                # Usually runs are at index 2 or 3
                for i in range(2, 6):
                    if i < len(col_texts) and col_texts[i].replace(".","").isdigit():
                        runs = float(clean_val(col_texts[i]))
                        runs_found = True
                        break
                
                # SR: Usually the very last column
                sr_text = clean_val(col_texts[-1])
                strike_rate = float(sr_text) if sr_text else 0.0
                
                # Boundaries: Usually 3rd from last (4s) and 2nd from last (6s)
                fours = 0.0
                sixes = 0.0
                if len(col_texts) >= 3:
                    fours = float(clean_val(col_texts[-3]))
                if len(col_texts) >= 2:
                    sixes = float(clean_val(col_texts[-2]))

                # Only add if we found data
                if runs_found or strike_rate > 0:
                    all_rows.append({
                        "Player": player_text,
                        "Average": np.nan, # Single match has no career average
                        "Strike_rate": strike_rate,
                        "Runs": runs,
                        "X4s": fours,
                        "X6s": sixes,
                        "PositionNumber": batting_pos,
                        "MatchType": match_type,
                    })
                    batting_pos += 1
            except Exception:
                continue

    return pd.DataFrame(all_rows)

# -----------------------------------------------------------------------------
# 5. SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
st.sidebar.title("Controls")
st.sidebar.caption("Select Match Type, then Upload CSV / Use Sample / or Scrape a scorecard.")

match_type = st.sidebar.radio(
    "Select Match Type (this tags the dataset):",
    ["White Ball (ODI/T20)", "Red Ball (Test)"],
    index=0,
)
st.session_state["match_type"] = match_type

file = st.sidebar.file_uploader("📂 Upload Player CSV (or use sample)", type=["csv"])
use_sample = st.sidebar.button("Use Sample Data")

st.sidebar.markdown("---")
st.sidebar.subheader("🏏 Load a match from ESPNcricinfo")
espn_url = st.sidebar.text_input("Paste FULL scorecard URL")
scrape_btn = st.sidebar.button("Scrape Scorecard")

st.sidebar.markdown("---")
st.sidebar.subheader("Association Rule Thresholds")
supp = st.sidebar.slider("Support (%)", 0.1, 10.0, 1.0, 0.1, help="Keep low (e.g. 1-2%) for single matches")
conf = st.sidebar.slider("Confidence (%)", 10, 100, 70, 5)
lift_min = st.sidebar.slider("Lift", 1.0, 5.0, 1.2, 0.1)
top_n = st.sidebar.slider("Top N Rules", 1, 20, 5, 1)

st.sidebar.markdown("---")
st.sidebar.subheader("Clustering (improved)")
clust_method = st.sidebar.selectbox(
    "Clustering method",
    ["Auto KMeans (silhouette)", "KMeans (fixed K)", "GaussianMixture", "Agglomerative"],
    index=0,
)
auto_k = st.sidebar.checkbox("Auto-select best K (silhouette)", value=True)
k_fixed = st.sidebar.slider("Fixed K (if not auto)", 2, 6, 3, 1)
use_pca = st.sidebar.checkbox("Use PCA (reduce noise)", value=True)
pca_n = st.sidebar.slider("PCA components", 2, 3, 2, 1)

# -----------------------------------------------------------------------------
# 6. DATA LOAD & NORMALIZATION (FIXED)
# -----------------------------------------------------------------------------
def _normalize_text(x: str) -> str:
    if x is None:
        return ""
    return " ".join(str(x).lower().strip().split())

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize columns and fix missing values for Single Match data.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()
    orig_cols = list(df.columns)
    norm_map = {_normalize_text(c): c for c in orig_cols}

    col_aliases = {
        "player": ["player", "name", "batsman", "batter", "player_name"],
        "average": ["average", "avg", "batting_avg", "batting average", "avg."],
        "strike_rate": ["strike_rate", "sr", "strike rate", "strike-rate", "sr%", "sr (%)"],
        "runs": ["runs", "r", "score", "total runs", "runs_scored"],
        "x4s": ["x4s", "4s", "fours", "no. of 4s", "boundaries_4s"],
        "x6s": ["x6s", "6s", "sixes", "no. of 6s", "boundaries_6s"],
        "positionnumber": [
            "positionnumber","position_number","position no","position_no","position",
            "batting_position","batting position","batting_order","batting order","order",
            "pos","positionnumber","slot"
        ],
    }

    out = {}
    for canonical, aliases in col_aliases.items():
        found = None
        for a in aliases:
            na = _normalize_text(a)
            if na in norm_map:
                found = norm_map[na]
                break
        out[canonical] = df[found] if found is not None else pd.Series([np.nan] * len(df), index=df.index)

    norm = pd.DataFrame(
        {
            "Player": out["player"].astype(str),
            "Average": pd.to_numeric(out["average"], errors="coerce"),
            "Strike_rate": pd.to_numeric(out["strike_rate"], errors="coerce"),
            "Runs": pd.to_numeric(out["runs"], errors="coerce"),
            "X4s": pd.to_numeric(out["x4s"], errors="coerce"),
            "X6s": pd.to_numeric(out["x6s"], errors="coerce"),
            "PositionNumber": pd.to_numeric(out["positionnumber"], errors="coerce"),
        }
    )

    # --- CRITICAL FIX START ---
    # For single matches, if a player scores 0, SR is often NaN.
    # We must FILL 0 instead of dropping, otherwise rules won't work.
    norm["Runs"] = norm["Runs"].fillna(0)
    norm["Strike_rate"] = norm["Strike_rate"].fillna(0)
    norm["X4s"] = norm["X4s"].fillna(0)
    norm["X6s"] = norm["X6s"].fillna(0)
    
    # Sanitize PositionNumber
    if "PositionNumber" in norm.columns:
        norm["PositionNumber"] = norm["PositionNumber"].round().clip(lower=1, upper=11)

    norm["MatchType"] = st.session_state.get("match_type", "Unknown")
    
    # Only drop rows where Player name is invalid/missing
    norm = norm[norm["Player"].str.lower() != "nan"]
    norm = norm[norm["Player"].str.strip() != ""]
    
    norm = norm.reset_index(drop=True)
    return norm

# Initialize session dataset
if "dataset" not in st.session_state:
    st.session_state.dataset = sample_players_df(match_type)

# Handle Scrape / Upload / Sample
if scrape_btn and espn_url.strip():
    with st.spinner("Downloading your scorecard…"):
        try:
            scraped = scrape_scorecard(espn_url.strip(), match_type=match_type)
            if scraped.empty:
                st.warning("No batting data found at that URL.")
            else:
                st.session_state.dataset = normalize_columns(scraped)
                st.success(f"✅ Scraped {len(scraped)} batting entries and tagged MatchType='{match_type}'.")
        except Exception as e:
            st.error(f"❌ Scraping failed: {e}")
elif file is not None:
    try:
        csv_df = pd.read_csv(file)
        norm = normalize_columns(csv_df)
        norm["MatchType"] = match_type
        st.session_state.dataset = norm
        st.success(f"File loaded successfully and tagged MatchType='{match_type}'.")
    except Exception as e:
        st.error(f"❌ Error reading file: {e}")
elif use_sample:
    st.session_state.dataset = sample_players_df(match_type)
    st.success(f"Using sample data tagged as MatchType='{match_type}'.")

df = st.session_state.dataset.copy()

# -----------------------------------------------------------------------------
# 7. BUCKETING (Context Aware)
# -----------------------------------------------------------------------------
def add_buckets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # 1. Handle Average:
    # If using scraped data (Single Match), Average is all NaN. 
    # We skip creating this column to avoid "Average=NaN" rules.
    has_average = df["Average"].notna().sum() > 0
    
    if has_average:
        df["average_cat"] = pd.cut(
            df["Average"].fillna(-1), bins=[-np.inf, 30, 45, 60, np.inf],
            labels=["Low", "Medium", "High", "Very High"]
        )

    # 2. Dynamic Binning (Single Match vs Career)
    is_t20 = "T20" in df["MatchType"].iloc[0] if not df.empty else False
    is_single_match = df["Runs"].max() < 300  # Heuristic

    # Strike Rate Bins
    if is_t20:
        sr_bins = [-np.inf, 100, 130, 160, np.inf]
    else:
        sr_bins = [-np.inf, 50, 70, 90, np.inf]
        
    # Run Bins (Critical for single match rules)
    if is_single_match:
        run_bins = [-np.inf, 10, 30, 50, np.inf] # Low thresholds for single game
    else:
        run_bins = [-np.inf, 400, 600, 800, np.inf] # Career thresholds

    df["strikerate_cat"] = pd.cut(df["Strike_rate"], bins=sr_bins, labels=["Low", "Medium", "High", "Very High"])
    df["runs_cat"] = pd.cut(df["Runs"], bins=run_bins, labels=["Low", "Medium", "High", "Very High"])
    
    # Boundaries
    if is_single_match:
        df["fours_cat"] = pd.cut(df["X4s"], bins=[-np.inf, 1, 3, 6, np.inf], labels=["Low", "Medium", "High", "Very High"])
        df["sixes_cat"] = pd.cut(df["X6s"], bins=[-np.inf, 0, 2, 4, np.inf], labels=["Low", "Medium", "High", "Very High"])
    else:
        df["fours_cat"] = pd.cut(df["X4s"], bins=[-np.inf, 20, 40, 60, np.inf], labels=["Low", "Medium", "High", "Very High"])
        df["sixes_cat"] = pd.cut(df["X6s"], bins=[-np.inf, 10, 20, 30, np.inf], labels=["Low", "Medium", "High", "Very High"])

    return df

proc = add_buckets(df)

# -----------------------------------------------------------------------------
# 8. ASSOCIATION RULES ENGINE
# -----------------------------------------------------------------------------
def make_transaction_ohe(proc_df: pd.DataFrame) -> pd.DataFrame:
    # Dynamically pick columns that exist (handles the missing average_cat case)
    potential_cols = ["average_cat","strikerate_cat","runs_cat","fours_cat","sixes_cat"]
    cols = [c for c in potential_cols if c in proc_df.columns]
    
    items_df = pd.DataFrame(index=proc_df.index)
    for c in cols:
        vals = proc_df[c].astype(object).astype(str)
        items_df[c] = c + "=" + vals
        
    exploded = items_df.apply(lambda r: list(r.values), axis=1)
    
    # Collect unique items (excluding 'nan')
    all_items = set()
    for row in exploded:
        for item in row:
            if "nan" not in item.lower():
                all_items.add(item)
    all_items = sorted(list(all_items))
    
    if not all_items:
        return pd.DataFrame()

    ohe = pd.DataFrame(False, index=items_df.index, columns=all_items, dtype=bool)
    for idx, row_items in exploded.items():
        for it in row_items:
            if it in ohe.columns:
                ohe.at[idx, it] = True
    return ohe

trans_ohe = make_transaction_ohe(proc)

def mine_rules(trans_ohe: pd.DataFrame, min_supp: float, min_conf: float, min_lift: float, top_n: int):
    cols = ["LHS", "RHS", "support", "confidence", "lift"]
    if trans_ohe is None or trans_ohe.empty or trans_ohe.shape[0] == 0:
        return pd.DataFrame(columns=cols)

    try:
        freq = ml_apriori(trans_ohe, min_support=min_supp, use_colnames=True)
        if freq is None or freq.empty:
            return pd.DataFrame(columns=cols)

        rules = association_rules(freq, metric="confidence", min_threshold=min_conf)
        if rules is None or rules.empty:
            return pd.DataFrame(columns=cols)

        rules = rules[
            (rules["support"] >= min_supp) &
            (rules["confidence"] >= min_conf) &
            (rules["lift"] >= min_lift)
        ].copy()
        
        if rules.empty:
            return pd.DataFrame(columns=cols)

        rules = rules.sort_values(by=["confidence", "lift", "support"], ascending=[False, False, False])
        rules["LHS"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(list(s))))
        rules["RHS"] = rules["consequents"].apply(lambda s: ", ".join(sorted(list(s))))
        view = rules[["LHS", "RHS", "support", "confidence", "lift"]].copy()
        return view.head(top_n).reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=cols)

min_supp = max(0.0001, supp / 100.0)
min_conf = conf / 100.0
rules_df = mine_rules(trans_ohe, min_supp, min_conf, lift_min, top_n)

# -------------------- Helper: parse & match --------------------
def parse_items_to_dict(items_str):
    items = [x.strip() for x in str(items_str).split(",") if x.strip()]
    pairs = []
    for it in items:
        if "=" in it:
            k, v = it.split("=", 1)
            pairs.append((k.strip(), v.strip()))
    return dict(pairs)

def rows_matching_rule(proc_df: pd.DataFrame, rule_row: pd.Series) -> pd.Index:
    if rule_row is None or rule_row.empty:
        return pd.Index([])

    lhs_dict = parse_items_to_dict(rule_row.get("LHS", ""))
    rhs_dict = parse_items_to_dict(rule_row.get("RHS", ""))
    cond = pd.Series(True, index=proc_df.index)
    for k, v in {**lhs_dict, **rhs_dict}.items():
        if k in proc_df.columns:
            cond &= (proc_df[k].astype(str) == v)
    return proc_df.index[cond]

# -----------------------------------------------------------------------------
# 9. CLUSTERING ENGINE (IMPROVED)
# -----------------------------------------------------------------------------
def cluster_df_improved(proc_df: pd.DataFrame, method_choice: str = "Auto KMeans (silhouette)",
                        auto_k_flag: bool = True, k_fixed: int = 3, use_pca_flag: bool = True, pca_components: int = 2):
    
    proc = proc_df.copy()
    features = ["Strike_rate", "Runs", "X4s", "X6s"]
    # Only use Average if valid
    if "Average" in proc.columns and proc["Average"].notna().sum() > 0:
        features.append("Average")

    # Ensure numeric and fill NaNs with 0
    numeric = proc[features].fillna(0)
    n_samples = numeric.shape[0]

    info = {"method": method_choice, "chosen_k": None, "silhouette": None, "notes": ""}

    if n_samples < 3:
        proc["Cluster"] = 1
        info["notes"] = "Too few samples for clustering."
        return proc, info

    scaler = StandardScaler()
    X = scaler.fit_transform(numeric.astype(float))

    if use_pca_flag:
        n_comp = min(pca_components, X.shape[1], n_samples)
        if n_comp >= 2:
            pca = PCA(n_components=n_comp, random_state=123)
            try:
                Xp = pca.fit_transform(X)
                X = Xp
                info["notes"] += f"PCA(n={n_comp}); "
            except Exception:
                info["notes"] += "PCA failed. "
        else:
            info["notes"] += "PCA skipped. "

    max_k = min(6, n_samples - 1)
    k_candidates = list(range(2, max_k + 1))
    best_k = k_fixed
    best_score = -1.0
    best_labels = None
    chosen_algorithm = method_choice

    def try_cluster_kmeans(Xmat, k):
        km = KMeans(n_clusters=k, random_state=123, n_init=20)
        return km.fit_predict(Xmat), km

    def try_cluster_gmm(Xmat, k):
        gm = GaussianMixture(n_components=k, random_state=123, n_init=3)
        return gm.fit_predict(Xmat), gm

    def try_cluster_agg(Xmat, k):
        agg = AgglomerativeClustering(n_clusters=k)
        return agg.fit_predict(Xmat), agg

    methods_to_try = []
    if "Gaussian" in method_choice:
        methods_to_try = [("gmm", try_cluster_gmm)]
    elif "Agglomerative" in method_choice:
        methods_to_try = [("agg", try_cluster_agg)]
    else:
        methods_to_try = [("kmeans", try_cluster_kmeans)]

    ks_to_evaluate = k_candidates if auto_k_flag else [max(2, min(k_fixed, max_k))]

    for name, func in methods_to_try:
        for k in ks_to_evaluate:
            try:
                labs, model = func(X, k)
                if len(set(labs)) < 2: continue
                
                sc = silhouette_score(X, labs)
                if sc > best_score:
                    best_score = sc
                    best_k = k
                    best_labels = labs
                    chosen_algorithm = name
            except Exception:
                continue

    if best_labels is None:
        # Fallback
        try:
            labs, _ = try_cluster_kmeans(X, max(2, min(k_fixed, max_k)))
            best_labels = labs
            best_k = max(2, min(k_fixed, max_k))
            best_score = -1
            info["notes"] += "Fallback KMeans used. "
        except:
            proc["Cluster"] = 1
            return proc, info

    proc.loc[numeric.index, "Cluster"] = (np.array(best_labels) + 1).astype(int)
    proc["Cluster"] = proc["Cluster"].astype(int)

    info["method"] = chosen_algorithm
    info["chosen_k"] = int(best_k)
    info["silhouette"] = float(best_score) if best_score is not None else None

    return proc, info

# Run Clustering
clustered_df, cluster_info = cluster_df_improved(proc, method_choice=clust_method,
                                                 auto_k_flag=auto_k, k_fixed=k_fixed,
                                                 use_pca_flag=use_pca, pca_components=pca_n)

# -------------------- Rule selection state --------------------
if "selected_rule_idx" not in st.session_state:
    st.session_state.selected_rule_idx = None

def get_selected_rule():
    idx = st.session_state.get("selected_rule_idx")
    if idx is None or rules_df is None or rules_df.empty:
        return None
    try:
        return rules_df.iloc[int(idx)]
    except Exception:
        return None

def filtered_players_by_selected_rule(proc_df, rules_df_local):
    sel = get_selected_rule()
    if sel is None:
        return proc_df.iloc[0:0]
    idx = rows_matching_rule(proc_df, sel)
    return proc_df.loc[idx]

filtered_df = filtered_players_by_selected_rule(clustered_df, rules_df)

# -----------------------------------------------------------------------------
# 10. ROLE PROFILES
# -----------------------------------------------------------------------------
def default_role_profiles(min_balls=500):
    if ROLE_BENCHMARKS:
        rows = []
        for fmt in ["Test", "ODI", "T20"]:
            fmt_map = ROLE_BENCHMARKS.get(fmt, ROLE_BENCHMARKS.get(fmt.lower(), {}))
            for pos in range(1, 7):
                vals = fmt_map.get(str(pos)) if fmt_map else None
                if vals is None:
                    vals = fmt_map.get(pos) if fmt_map else None
                if not vals:
                    continue
                rows.append({
                    "Format": fmt,
                    "Position": pos,
                    "MinBalls": min_balls,
                    "Avg_min": float(vals.get("Avg_min", np.nan)),
                    "SR_min": float(vals.get("SR_min", np.nan)),
                    "X4s_min": float(vals.get("X4s_min", np.nan)),
                    "X6s_min": float(vals.get("X6s_min", np.nan)),
                    "Runs_min": float(vals.get("Runs_min", np.nan)),
                })
        if rows:
            prof = pd.DataFrame(rows)
            return prof.sort_values(["Format", "Position"]).reset_index(drop=True)

    return pd.DataFrame(
        {
            "Format": ["Test"] * 6 + ["ODI"] * 6 + ["T20"] * 6,
            "Position": list(range(1, 7)) * 3,
            "MinBalls": [500] * 18,
            "Avg_min": [42, 42, 45, 38, 32, 28, 40, 38, 40, 35, 33, 30, 32, 30, 32, 28, 26, 24],
            "SR_min":  [45, 48, 50, 52, 55, 58, 90, 92, 92, 95, 100, 105, 125, 130, 130, 135, 140, 145],
            "X4s_min": [30, 28, 26, 20, 16, 12, 40, 38, 36, 30, 24, 20, 20, 18, 18, 14, 12, 10],
            "X6s_min": [2, 2, 2, 3, 4, 5, 8, 8, 10, 12, 14, 16, 12, 12, 14, 16, 18, 20],
            "Runs_min":[800,800,900,700,600,500,1000,950,950,850,800,700,500,480,500,450,420,400],
        }
    )

role_prof = default_role_profiles(min_balls=500)

def infer_position_number(df_in: pd.DataFrame):
    if "PositionNumber" in df_in.columns:
        return pd.to_numeric(df_in["PositionNumber"], errors="coerce")
    return pd.Series(np.nan, index=df_in.index)

def rolefit_evaluate(player_row: pd.Series, thr: pd.Series):
    metric_map = {"Average": "Avg_min", "Strike_rate": "SR_min", "X4s": "X4s_min", "X6s": "X6s_min", "Runs": "Runs_min"}
    pass_list, gaps, metrics = [], [], []
    for m, thr_col in metric_map.items():
        vnum = float(player_row.get(m, np.nan)) if pd.notna(player_row.get(m, np.nan)) else np.nan
        required = float(thr.get(thr_col, np.nan))
        passed = (vnum >= required) if pd.notna(vnum) and pd.notna(required) else False
        gap = required - vnum if pd.notna(vnum) else 0.0
        metrics.append(m); pass_list.append(passed); gaps.append(gap)
    return pd.DataFrame({"Metric": metrics, "Pass": pass_list, "Gap": gaps})

# -------------------- Single-Match evaluation --------------------
def match_mode_evaluate_nearby(work_df: pd.DataFrame, pos: int):
    if work_df is None or work_df.empty:
        return pd.DataFrame([])

    w = work_df.copy()
    
    # Ensure numeric
    for c in ["Runs", "Strike_rate", "X4s", "X6s"]:
        w[c] = pd.to_numeric(w[c], errors="coerce").fillna(0)

    if "PositionNumber" not in w.columns or w["PositionNumber"].isna().all():
        w["PositionNumber"] = np.arange(1, len(w) + 1)

    # Medians
    team_runs_med = w["Runs"].median(skipna=True)
    team_sr_med = w["Strike_rate"].median(skipna=True)
    team_4s_med = w["X4s"].median(skipna=True)
    team_6s_med = w["X6s"].median(skipna=True)

    def bound_rate(row):
        try:
            r = row.get("Runs", 0)
            if r <= 0: return 0.0
            return (row.get("X4s", 0) * 4 + row.get("X6s", 0) * 6) / r
        except Exception:
            return 0.0

    w["BoundaryRate"] = w.apply(bound_rate, axis=1)
    team_br_med = w["BoundaryRate"].median(skipna=True)

    rows = []
    # Nearby filter (optional, usually evaluating full team)
    for _, r in w.iterrows():
        score = 0.0
        if r["Runs"] >= team_runs_med: score += 1.0
        if r["Strike_rate"] >= team_sr_med: score += 1.0
        if r["X4s"] >= team_4s_med: score += 1.0
        if r["X6s"] >= team_6s_med: score += 1.0
        if r["BoundaryRate"] >= team_br_med: score += 0.5
        
        # Position bonus
        p_num = r.get("PositionNumber", -1)
        if abs(p_num - pos) <= 1: score += 0.5

        normalized = min(1.0, score / 4.5)

        if normalized >= 0.75:   label = "Excellent (Match)"
        elif normalized >= 0.5:  label = "Good (Match)"
        elif normalized >= 0.3:  label = "Watchlist (Match)"
        else:                    label = "Not a fit (Match)"

        rows.append({
            "Player": r.get("Player", ""),
            "PositionNumber": p_num,
            "Runs": r.get("Runs", 0),
            "Strike_rate": r.get("Strike_rate", 0),
            "X4s": r.get("X4s", 0),
            "MatchFitScore": round(normalized, 2),
            "Label": label,
        })
    return pd.DataFrame(rows).sort_values("MatchFitScore", ascending=False)

# -----------------------------------------------------------------------------
# 11. HEADER & DOWNLOAD
# -----------------------------------------------------------------------------
left, right = st.columns([0.8, 0.2])
with left:
    st.title("🏏 CricMiner")
with right:
    def to_csv_bytes(dfin: pd.DataFrame) -> bytes:
        return dfin.to_csv(index=False).encode("utf-8")

    download_df = filtered_df if (filtered_df is not None and not filtered_df.empty) else pd.DataFrame({"Message": ["No players"]})
    st.download_button(
        "Download Matched Players (Selected Rule)",
        data=to_csv_bytes(download_df),
        file_name=f"matched_players_selectedrule_{date.today()}.csv",
        use_container_width=True
    )

st.write("")

# -----------------------------------------------------------------------------
# 12. TABS
# -----------------------------------------------------------------------------
tabs = st.tabs(
    [
        "Overview",
        "Top Patterns",
        "Matched Players",
        "All Clusters",
        "Cluster Visualization",
        "Career/Season Role Fit",
        "Single-Match Role Fit",
        "Help & Instructions",
    ]
)

# ---- Overview ----
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Players", len(df))
    with c2:
        top_lift = "N/A" if rules_df is None or rules_df.empty else round(float(rules_df.iloc[0]["lift"]), 2)
        st.metric("Top Rule Lift", top_lift)
    with c3:
        cluster1_count = int((clustered_df["Cluster"] == 1).sum()) if "Cluster" in clustered_df.columns else 0
        st.metric("Cluster 1 Players", cluster1_count)
    with c4:
        if "Cluster" in clustered_df.columns and clustered_df["Cluster"].nunique() > 1:
            sil_score = cluster_info.get("silhouette", None)
            st.metric("Silhouette Score", round(sil_score, 3) if sil_score else "N/A")
        else:
            st.metric("Silhouette Score", "N/A")

    colA, colB = st.columns(2)
    with colA:
        st.subheader("Quick Tips")
        st.info("Use sample data if you don't have a CSV. Add your thresholds to discover strong profiles.")
        if cluster_info:
            st.caption(f"Clustering: {cluster_info.get('method')} • k={cluster_info.get('chosen_k')} • notes: {cluster_info.get('notes')}")
    with colB:
        st.subheader("Interactive")
        st.info("Select a rule in Top Patterns to display matched players in the Matched Players tab.")

# ---- Top Patterns ----
with tabs[1]:
    st.subheader("Top Association Rules")
    if rules_df is None or rules_df.empty:
        st.warning("No rules found with current thresholds.")
        if len(df) < 15:
            st.info("Tip: For single match scraped data (small dataset), reduce Support to 1-2%.")
        st.session_state.selected_rule_idx = None
    else:
        show_rules = rules_df.copy()
        st.dataframe(
            show_rules.style.format({"support": "{:.3f}", "confidence": "{:.3f}", "lift": "{:.3f}"}),
            use_container_width=True,
        )

        rule_options = []
        for i, r in show_rules.reset_index(drop=True).iterrows():
            txt = f"{r.LHS} ⇒ {r.RHS} (sup={r.support:.3f}, conf={r.confidence:.3f}, lift={r.lift:.3f})"
            rule_options.append((i, txt))

        display_list = ["(none)"] + [txt for _, txt in rule_options]
        sel = st.selectbox("Click a rule to view matched players and explanation:", display_list)
        if sel == "(none)":
            st.session_state.selected_rule_idx = None
        else:
            sel_idx = None
            for idx, txt in rule_options:
                if txt == sel:
                    sel_idx = idx
                    break
            st.session_state.selected_rule_idx = sel_idx

    st.markdown("#### Rule Explanation")
    sel_rule = get_selected_rule()
    if sel_rule is None and rules_df is not None and not rules_df.empty:
        st.caption("(No rule selected — showing top rule explanation)")
        sel_rule = rules_df.iloc[0]

    if sel_rule is not None:
        def humanize_rule_side(text):
            return text.replace("_cat=", " is ").replace("average_cat", "Average").replace("strikerate_cat", "Strike rate").replace("runs_cat", "Runs").replace("fours_cat", "Fours").replace("sixes_cat", "Sixes")
        lhs_text = humanize_rule_side(sel_rule["LHS"])
        rhs_text = humanize_rule_side(sel_rule["RHS"])
        st.success(f"**When** {lhs_text} **then** {rhs_text}.")
        col1, col2, col3 = st.columns(3)
        col1.info(f"**Support:** {sel_rule['support']:.3f}")
        col2.success(f"**Confidence:** {sel_rule['confidence']:.3f}")
        col3.warning(f"**Lift:** {sel_rule['lift']:.3f}")

# ---- Matched Players ----
with tabs[2]:
    st.subheader("Matched Players (Selected Rule)")
    filtered_df = filtered_players_by_selected_rule(clustered_df, rules_df)
    if filtered_df is None or filtered_df.empty:
        st.warning("No players match the currently selected rule or no rules generated.")
    else:
        show_cols = [c for c in ["Player","Average","Strike_rate","Runs","X4s","X6s","PositionNumber","Cluster"] if c in filtered_df.columns]
        st.dataframe(filtered_df[show_cols], use_container_width=True, height=420)

        players_list = filtered_df["Player"].tolist()
        sel_player = st.selectbox("View details for player", ["(none)"] + players_list)
        if sel_player != "(none)":
            p = filtered_df[filtered_df["Player"] == sel_player].iloc[0]
            st.markdown("##### Player Details")
            for fld, label, explain in [
                ("Average", "Average", "Batting average (runs per dismissal). Higher => more consistent scorer."),
                ("Strike_rate", "Strike Rate", "Runs per 100 balls — format suitability."),
                ("Runs", "Total Runs", "Career/season runs."),
                ("X4s", "Fours (X4s)", "Total boundaries (4s)."),
                ("X6s", "Sixes (X6s)", "Total sixes."),
                ("PositionNumber", "Position No", "Declared or inferred batting order position."),
                ("Cluster", "Cluster", "K-means cluster (1..3)."),
            ]:
                if fld in filtered_df.columns:
                    st.write(f"**{label}:** {p.get(fld, np.nan)}")
                    st.caption(explain)

# ---- All Clusters ----
with tabs[3]:
    st.subheader("All Clusters")
    show_cols = [c for c in ["Player","Average","Strike_rate","Runs","X4s","X6s","PositionNumber","Cluster"] if c in clustered_df.columns]
    st.dataframe(clustered_df[show_cols], use_container_width=True, height=420)

# ---- Cluster Visualization ----
with tabs[4]:
    st.subheader("Cluster Visualization")
    if "Cluster" not in clustered_df.columns or clustered_df.empty:
        st.warning("Not enough data to cluster.")
    else:
        # Smart X-Axis: Use Runs if Average is missing (common in single match data)
        avg_missing = clustered_df["Average"].isna().sum() >= (0.5 * len(clustered_df))
        xcol = "Runs" if avg_missing else "Average"
        fig = px.scatter(
            clustered_df, x=xcol, y="Strike_rate", color="Cluster", hover_data=["Player","PositionNumber"],
            labels={xcol: xcol, "Strike_rate": "Strike Rate"},
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Cluster Interpretation")
    st.write("- **Cluster 1:** Lower average & lower strike rate — often bowlers or tailenders.")
    st.write("- **Cluster 2:** Medium average & high SR — aggressive middle-order.")
    st.write("- **Cluster 3:** High average & moderate SR — reliable top-order batsmen.")

# ---- Career/Season Role Fit ----
with tabs[5]:
    st.subheader("Career/Season Role Fit (Embedded Benchmarks)")
    st.info("Compares players against absolute thresholds. Requires 'Average' data.")

    default_fmt = "ODI"
    fmt = st.selectbox("Format", ["Test", "ODI", "T20"], index=["Test","ODI","T20"].index(default_fmt))
    pos = st.number_input("Select Position (1–6)", min_value=1, max_value=6, value=3, step=1)
    filter_to_pos = st.checkbox("Filter to players at this position", value=True)

    if df.empty:
        st.warning("No players available.")
    else:
        thr = role_prof[(role_prof["Format"] == fmt) & (role_prof["Position"] == pos)]
        if thr.empty:
            st.error(f"No thresholds found for {fmt} - Position {pos}.")
        else:
            thr_row = thr.iloc[0]
            work = df.copy()
            work["PositionNumber"] = infer_position_number(work)

            if filter_to_pos and work["PositionNumber"].notna().any():
                before = len(work)
                work = work[pd.to_numeric(work["PositionNumber"], errors="coerce") == pos].copy()
                st.caption(f"Filtered to Position {pos}: {len(work)} / {before} players.")

            eval_rows = []
            for _, r in work.iterrows():
                res = rolefit_evaluate(r, thr_row)
                score = res["Pass"].mean()
                passed = ", ".join(res.loc[res["Pass"], "Metric"].tolist()) if res["Pass"].any() else ""
                gaps = "; ".join([f"{m} (need +{max(0, round(g, 1))})"
                                  for m, g, pa in zip(res["Metric"], res["Gap"], res["Pass"]) if not pa])
                eval_rows.append(
                    {
                        "Player": r["Player"], "PositionNumber": r.get("PositionNumber", np.nan),
                        "Average": r.get("Average", np.nan), "Strike_rate": r.get("Strike_rate", np.nan),
                        "X4s": r.get("X4s", np.nan), "X6s": r.get("X6s", np.nan), "Runs": r.get("Runs", np.nan),
                        "Score": round(float(score), 2), "Passed": passed, "Gaps": gaps,
                    }
                )
            rf_table = pd.DataFrame(eval_rows)

            def rec(score):
                if score >= 0.8: return "Excellent fit"
                if score >= 0.6: return "Good shortlist"
                if score >= 0.4: return "Watchlist"
                return "Not a fit yet"

            if not rf_table.empty:
                rf_table["Recommendation"] = rf_table["Score"].apply(rec)

            st.markdown("##### Thresholds for selected role")
            st.table(pd.DataFrame([thr_row[["Format","Position","MinBalls","Avg_min","SR_min","X4s_min","X6s_min","Runs_min"]]]))

            st.markdown("##### Role Fit Summary (Career/Season)")
            st.dataframe(rf_table, use_container_width=True, height=420)

            csv_bytes = rf_table.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Role-Fit Report (Career/Season)",
                data=csv_bytes,
                file_name=f"role_fit_career_{fmt}_pos{pos}_{date.today()}.csv",
                use_container_width=True
            )

# ---- Single-Match Role Fit ----
with tabs[6]:
    st.subheader("Single-Match Role Fit")
    st.info("Evaluates players in a single match vs. team medians. Ideal for scraped scorecards. (Average not used.)")

    default_pos = 3
    pos_match = st.number_input("Select Position for Match Evaluation", min_value=1, max_value=11, value=default_pos, step=1, key="match_pos")

    if df.empty:
        st.warning("No match data available.")
    else:
        work = clustered_df.copy()
        work["PositionNumber"] = infer_position_number(work)
        eval_df = match_mode_evaluate_nearby(work, int(pos_match))
        if eval_df.empty:
            st.warning("Evaluation returned no players.")
        else:
            st.markdown("##### Role Fit Summary (Single Match)")
            st.dataframe(eval_df, use_container_width=True, height=420)
            csv_bytes = eval_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Role-Fit Report (Single Match)",
                data=csv_bytes,
                file_name=f"role_fit_single_match_pos{pos_match}_{date.today()}.csv",
                use_container_width=True
            )

# ---- Help & Instructions ----
with tabs[7]:
    st.subheader("How to use this dashboard (for selectors, coaches, and non-DS users)")
    st.markdown(
        """
1. **Select Match Type first** — Choose *White Ball (ODI/T20)* or *Red Ball (Test)* in the sidebar.  
   The dataset you upload or scrape will be tagged with this MatchType.

2. **Upload your data or use sample** — If you don't have a CSV, click *Use Sample Data* in the sidebar.  
   Fields must include **Player, Average, Strike_rate, Runs, X4s, X6s** (case-insensitive).  
   Optional: **PositionNumber** (aliases accepted: position_number, position_no, position, batting_position, pos).

3. **Role Recommender Tabs (both always visible)**
   - **Career/Season Role Fit** — compares players against absolute thresholds from embedded benchmarks (or fallback defaults).
   - **Single-Match Role Fit** — compares players to team medians in that single match (ideal for scraped scorecards). Note: Single Match Mode does **not** use Average.

4. **Association Rules** — Use the sidebar sliders to mine batting patterns. Select a rule in *Top Patterns* to show *Matched Players*.

5. **Clustering improvements** — Use the Clustering section in the sidebar to:
   - toggle **Auto-select best K** (uses silhouette over candidate K)
   - pick a fixed K if you prefer
   - choose among KMeans, GaussianMixture, or Agglomerative
   - toggle PCA to reduce noise before clustering

6. **Downloads** — Download matched players (top-right) or Role-Fit reports from each Role Fit tab.

**Notes:** - Silhouette scores can be unstable on very small datasets; use larger datasets for reliable cluster validation.  
- PCA often helps when features are correlated; try toggling PCA on/off and observe silhouette changes.
"""
    )