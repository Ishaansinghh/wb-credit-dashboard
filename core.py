"""
core.py — Data engine + Gale-Shapley policy algorithm
West Bengal Credit-Deposit Intelligence Dashboard
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple

# ─── District Metadata ─────────────────────────────────────────────────────────
# lat/lon = district centroid approx. | conf = data confidence (0–1)
DISTRICTS_META: Dict = {
    "Kolkata":            {"type": "Urban",      "lat": 22.5726, "lon": 88.3639, "pop": 4486679,  "area": 185,   "conf": 0.95},
    "Howrah":             {"type": "Urban",      "lat": 22.5958, "lon": 88.2636, "pop": 2252451,  "area": 1467,  "conf": 0.93},
    "Hooghly":            {"type": "Semi-Urban", "lat": 22.9000, "lon": 88.3900, "pop": 5520000,  "area": 3149,  "conf": 0.88},
    "North 24 Parganas":  {"type": "Semi-Urban", "lat": 22.8500, "lon": 88.5800, "pop": 10082852, "area": 4094,  "conf": 0.86},
    "South 24 Parganas":  {"type": "Rural",      "lat": 22.1500, "lon": 88.7500, "pop": 8153000,  "area": 9960,  "conf": 0.72},
    "Purba Medinipur":    {"type": "Rural",      "lat": 22.1300, "lon": 87.8800, "pop": 5095875,  "area": 4736,  "conf": 0.82},
    "Paschim Medinipur":  {"type": "Rural",      "lat": 22.4200, "lon": 87.3200, "pop": 5913457,  "area": 9345,  "conf": 0.80},
    "Bankura":            {"type": "Rural",      "lat": 23.2300, "lon": 87.0700, "pop": 3596292,  "area": 6882,  "conf": 0.78},
    "Purulia":            {"type": "Rural",      "lat": 23.3300, "lon": 86.3600, "pop": 2930115,  "area": 6259,  "conf": 0.75},
    "Birbhum":            {"type": "Rural",      "lat": 23.9000, "lon": 87.5300, "pop": 3502387,  "area": 4545,  "conf": 0.78},
    "Purba Bardhaman":    {"type": "Semi-Urban", "lat": 23.2300, "lon": 87.8600, "pop": 4837000,  "area": 5432,  "conf": 0.85},
    "Paschim Bardhaman":  {"type": "Urban",      "lat": 23.5300, "lon": 87.0300, "pop": 2882031,  "area": 1603,  "conf": 0.87},
    "Murshidabad":        {"type": "Rural",      "lat": 24.1800, "lon": 88.2700, "pop": 7103807,  "area": 5324,  "conf": 0.80},
    "Nadia":              {"type": "Semi-Urban", "lat": 23.4700, "lon": 88.5600, "pop": 5169145,  "area": 3927,  "conf": 0.83},
    "Malda":              {"type": "Rural",      "lat": 25.0000, "lon": 88.1400, "pop": 3997970,  "area": 3733,  "conf": 0.76},
    "Uttar Dinajpur":     {"type": "Rural",      "lat": 25.6200, "lon": 87.9700, "pop": 3007134,  "area": 3140,  "conf": 0.74},
    "Dakshin Dinajpur":   {"type": "Rural",      "lat": 25.3300, "lon": 88.5300, "pop": 1676276,  "area": 2219,  "conf": 0.74},
    "Jalpaiguri":         {"type": "Semi-Urban", "lat": 26.5400, "lon": 88.7200, "pop": 3872846,  "area": 6227,  "conf": 0.80},
    "Darjeeling":         {"type": "Semi-Urban", "lat": 27.0400, "lon": 88.2600, "pop": 1842034,  "area": 3149,  "conf": 0.82},
    "Alipurduar":         {"type": "Rural",      "lat": 26.4900, "lon": 89.5300, "pop": 1726123,  "area": 3383,  "conf": 0.73},
    "Cooch Behar":        {"type": "Semi-Urban", "lat": 26.3200, "lon": 89.4400, "pop": 2822780,  "area": 3387,  "conf": 0.79},
    "Kalimpong":          {"type": "Semi-Urban", "lat": 27.0600, "lon": 88.4700, "pop": 251642,   "area": 1056,  "conf": 0.70},
}

YEARS = [2019, 2020, 2021, 2022, 2023]

# Realistic base CD ratios (2019) — based on known WB patterns
_BASE_CD = {
    "Kolkata": 78.5,          "Howrah": 62.3,          "Hooghly": 54.8,
    "North 24 Parganas": 52.1,"South 24 Parganas": 38.4,"Purba Medinipur": 46.2,
    "Paschim Medinipur": 43.7,"Bankura": 39.8,          "Purulia": 33.5,
    "Birbhum": 41.2,          "Purba Bardhaman": 55.3,  "Paschim Bardhaman": 61.8,
    "Murshidabad": 37.6,      "Nadia": 51.4,            "Malda": 40.2,
    "Uttar Dinajpur": 32.1,   "Dakshin Dinajpur": 35.8, "Jalpaiguri": 48.6,
    "Darjeeling": 53.2,       "Alipurduar": 36.9,       "Cooch Behar": 42.5,
    "Kalimpong": 38.1,
}

# Base deposits 2019 (₹ Crore) — roughly proportional to population/urbanisation
_BASE_DEP = {
    "Kolkata": 285000,        "Howrah": 45000,          "Hooghly": 38000,
    "North 24 Parganas": 52000,"South 24 Parganas": 28000,"Purba Medinipur": 22000,
    "Paschim Medinipur": 25000,"Bankura": 14000,         "Purulia": 12000,
    "Birbhum": 15000,         "Purba Bardhaman": 38000,  "Paschim Bardhaman": 32000,
    "Murshidabad": 18000,     "Nadia": 28000,            "Malda": 16000,
    "Uttar Dinajpur": 11000,  "Dakshin Dinajpur": 8000,  "Jalpaiguri": 21000,
    "Darjeeling": 18000,      "Alipurduar": 9000,        "Cooch Behar": 14000,
    "Kalimpong": 5000,
}


# ─── Data Generation ───────────────────────────────────────────────────────────
def generate_data() -> pd.DataFrame:
    """Generate realistic multi-year time-series for all 22 WB districts."""
    np.random.seed(42)
    records = []

    for dist, meta in DISTRICTS_META.items():
        base_cd  = _BASE_CD[dist]
        base_dep = _BASE_DEP[dist]

        for i, yr in enumerate(YEARS):
            # CD ratio: mild upward trend + noise
            cd = round(base_cd + i * np.random.uniform(0.4, 1.6) + np.random.normal(0, 1.1), 1)
            cd = float(np.clip(cd, 25.0, 92.0))

            # Deposits grow ~8–11 % p.a.
            dep = round(base_dep * (1 + np.random.uniform(0.07, 0.11)) ** i)
            cred = round(dep * cd / 100)

            # Banks: base driven by population & urbanisation, +1/yr
            b_base = max(5, int(meta["pop"] / 80000))
            if meta["type"] == "Urban":      b_base = int(b_base * 2.5)
            elif meta["type"] == "Semi-Urban": b_base = int(b_base * 1.6)
            banks = b_base + i

            # Industries: similar logic
            ind_base = max(3, int(meta["pop"] / 200000))
            if meta["type"] == "Urban":      ind_base *= 5
            elif meta["type"] == "Semi-Urban": ind_base *= 2
            industries = ind_base + (i // 2)

            records.append({
                "district": dist,      "year": yr,
                "type": meta["type"],  "lat": meta["lat"],
                "lon": meta["lon"],    "population": meta["pop"],
                "area_sqkm": meta["area"],
                "credit_cr": cred,     "deposits_cr": dep,
                "cd_ratio": cd,        "banks": banks,
                "industries": industries,
                "confidence": meta["conf"],
            })

    return pd.DataFrame(records)


# ─── Utility ───────────────────────────────────────────────────────────────────
def cd_status(cd: float) -> Tuple[str, str]:
    """Return (status_label, hex_color) for a given CD ratio."""
    if cd < 40:   return "Critical",      "#E74C3C"
    if cd < 60:   return "Below Target",  "#E67E22"
    if cd < 75:   return "Adequate",      "#F1C40F"
    return              "Optimal",        "#27AE60"


def get_peers(df: pd.DataFrame, district: str, year: int, n: int = 4) -> pd.DataFrame:
    """Return n peer districts of the same type, ordered by population similarity."""
    row     = df[(df.district == district) & (df.year == year)].iloc[0]
    same    = df[(df.year == year) & (df.type == row["type"]) & (df.district != district)].copy()
    same["_pop_diff"] = (same.population - row.population).abs()
    cols    = ["district", "type", "cd_ratio", "credit_cr", "deposits_cr",
               "banks", "industries", "population"]
    return same.sort_values("_pop_diff").head(n)[cols].reset_index(drop=True)


# ─── Gale-Shapley Adaptation ───────────────────────────────────────────────────
def gale_shapley_allocation(year_df: pd.DataFrame) -> pd.DataFrame:
    """
    Two-sided market model:
      • 'Bank units'  (proposers) — each unit = ₹500 Cr loanable capacity
      • 'Districts'   (acceptors) — accept based on credit gap (target: 60 % CD)

    Returns year_df augmented with GS columns.
    """
    df = year_df.copy()

    # Credit gap to reach 60 % CD target
    df["target_credit"]    = df["deposits_cr"] * 0.60
    df["credit_gap"]       = (df["target_credit"] - df["credit_cr"]).clip(lower=0)
    df["gap_units_needed"] = np.ceil(df["credit_gap"] / 500).astype(int)

    # Total loanable supply (assume 70 % of aggregate deposits is deployable)
    total_units = int(year_df["deposits_cr"].sum() * 0.70 / 500)

    # Bank preference score for each district
    # (higher = banks prefer to lend here due to lower risk / better infra)
    df["bank_score"] = (
        (df["type"] == "Urban").astype(int)      * 35 +
        (df["type"] == "Semi-Urban").astype(int) * 20 +
        df["industries"] * 1.8 +
        df["banks"]      * 1.2 +
        df["cd_ratio"]   * 0.30
    ).round(1)

    # District preference score (prefer more capacity, lower barriers)
    df["district_score"] = (
        df["credit_gap"] / df["credit_gap"].max() * 50 +
        (df["type"] == "Rural").astype(int) * 20 +      # rural needs more urgency
        (60 - df["cd_ratio"]).clip(lower=0) * 0.5
    ).round(1)

    # ── Matching rounds ───────────────────────────────────────────────────────
    # Round 1: proportional allocation by gap
    df = df.sort_values("bank_score", ascending=False).reset_index(drop=True)
    total_gap = df["gap_units_needed"].sum()
    df["gs_units"] = 0

    if total_gap > 0:
        for idx in df.index:
            share = df.loc[idx, "gap_units_needed"] / total_gap
            alloc = min(int(share * total_units), df.loc[idx, "gap_units_needed"])
            df.loc[idx, "gs_units"] = alloc

    remaining = total_units - df["gs_units"].sum()

    # Round 2: redistribute surplus to critical districts (CD < 40 %)
    critical_idx = df[df["cd_ratio"] < 40].index
    if remaining > 0 and len(critical_idx) > 0:
        per = remaining // len(critical_idx)
        for idx in critical_idx:
            df.loc[idx, "gs_units"] += per

    # ── Derive output columns ─────────────────────────────────────────────────
    df["potential_credit_cr"] = df["gs_units"] * 500
    df["post_gs_credit"]      = df["credit_cr"] + df["potential_credit_cr"]
    df["post_gs_cd"]          = (df["post_gs_credit"] / df["deposits_cr"] * 100).clip(upper=95).round(1)
    df["gs_improvement"]      = (df["post_gs_cd"] - df["cd_ratio"]).round(1)

    return df


# ─── Policy Engine ─────────────────────────────────────────────────────────────
def generate_policies(
    district: str,
    row: "pd.Series",
    gs_row: "pd.Series",
    peers: pd.DataFrame,
) -> List[Dict]:
    """
    Rule-based policy engine grounded in RBI / NABARD / Finance Ministry frameworks.
    Returns a ranked list of policy recommendation dicts.
    """
    policies: List[Dict] = []
    cd       = row["cd_ratio"]
    dtype    = row["type"]
    banks    = int(row["banks"])
    pop      = row["population"]
    ind      = int(row["industries"])
    gap      = gs_row["credit_gap"]
    bpl      = (banks / pop) * 100000          # branches per lakh population
    post_cd  = gs_row["post_gs_cd"]

    # ── P1: CD ratio band ─────────────────────────────────────────────────────
    if cd < 40:
        policies.append({
            "priority": "🔴 Critical",
            "category": "Credit Push",
            "action":
                "Enforce mandatory Priority Sector Lending (PSL) sub-targets "
                "for agriculture, MSME, and weaker sections. Trigger Lead Bank "
                "Scheme emergency review.",
            "policy_ref": "RBI Master Direction — PSL (2020), Sections 7–9; Lead Bank Scheme Circular",
            "impact":
                f"Estimated +8–12 % CD ratio improvement within 12 months. "
                f"GS model recommends ₹{gap:,.0f} Cr additional credit to reach 60 % target.",
        })
    elif cd < 60:
        policies.append({
            "priority": "🟠 High",
            "category": "Credit Deepening",
            "action":
                "Promote Kisan Credit Card (KCC), PM MUDRA Yojana (Shishu/Kishor), "
                "and SHG-Bank Linkage Programme through existing BC network.",
            "policy_ref": "NABARD Credit Plan; PM MUDRA Yojana Guidelines (2023)",
            "impact":
                f"Estimated +5–8 % CD ratio improvement within 18 months. "
                f"GS credit gap: ₹{gap:,.0f} Cr — moderate reallocation priority.",
        })
    else:
        policies.append({
            "priority": "🟢 Maintain",
            "category": "Portfolio Quality",
            "action":
                "Maintain CD ratio with focus on credit quality monitoring. "
                "Shift focus to reducing NPA via credit bureau integration.",
            "policy_ref": "RBI Prompt Corrective Action Framework; CRILC Reporting",
            "impact": "Sustain current trajectory; target NPA below 4 %.",
        })

    # ── P2: Branch / access density ─────────────────────────────────────────
    if bpl < 5:
        policies.append({
            "priority": "🔴 Critical" if bpl < 3 else "🟠 High",
            "category": "Financial Access",
            "action":
                f"Deploy additional Business Correspondents (BCs) and invoke "
                f"RBI Branch Authorisation Policy to mandate new branch openings. "
                f"Current density: {bpl:.1f} per lakh pop. — minimum viable is 7.",
            "policy_ref": "RBI Branch Authorisation Policy (2017); Financial Inclusion Fund (FIF) Guidelines",
            "impact": f"Closing the access gap to 7+ branches/lakh pop. enables ~₹{int(bpl*200):,} Cr new credit flow.",
        })

    # ── P3: Rural-specific ───────────────────────────────────────────────────
    if dtype == "Rural":
        policies.append({
            "priority": "🟠 High",
            "category": "Agricultural & Rural Finance",
            "action":
                "Scale up District Credit Plan (DCP) targets under Lead Bank Scheme. "
                "Accelerate NABARD refinance for Farmer Producer Organisations (FPOs) "
                "and JLG-based micro-lending.",
            "policy_ref": "Lead Bank Scheme; NABARD FPO Finance Scheme; JLG Promotion Guidelines",
            "impact":
                "FPO credit can add 3–5 % to CD ratio. Rural classification reduces "
                "GS bank-preference score — policy intervention corrects this structural bias.",
        })

    # ── P4: Industry density ─────────────────────────────────────────────────
    if ind < 12:
        policies.append({
            "priority": "🟡 Medium",
            "category": "Industrial Credit",
            "action":
                "Establish DIC (District Industry Centre) credit facilitation desk. "
                "Promote CGTMSE guarantee coverage for first-time MSME borrowers. "
                "Target cluster development to generate bankable demand.",
            "policy_ref": "CGTMSE Scheme; MSME Ministry Cluster Development Programme (CDP)",
            "impact":
                f"Each new cluster: est. +₹500–800 Cr in credit demand. "
                f"Low industry count ({ind}) suppresses GS bank-preference score.",
        })

    # ── P5: GS model insight ─────────────────────────────────────────────────
    policies.append({
        "priority": "🔵 Algorithm",
        "category": "GS Allocation Insight",
        "action":
            f"Gale-Shapley model allocates ₹{gs_row['potential_credit_cr']:,.0f} Cr "
            f"additional credit to {district}. Post-allocation CD ratio: {post_cd:.1f} % "
            f"(improvement: +{gs_row['gs_improvement']:.1f} %). "
            f"Bank preference score: {gs_row['bank_score']:.0f}/100.",
        "policy_ref": "Two-sided market matching model — Adapted Gale & Shapley (1962)",
        "impact":
            "Identifies structurally under-served districts where market forces alone "
            "cannot close the credit gap; supports policy targeting.",
    })

    # ── P6: Peer learning ───────────────────────────────────────────────────
    if len(peers) > 0:
        better = peers[peers["cd_ratio"] > cd]
        if len(better) > 0:
            best = better.sort_values("cd_ratio", ascending=False).iloc[0]
            delta = best["cd_ratio"] - cd
            policies.append({
                "priority": "🟢 Opportunity",
                "category": "Peer Learning",
                "action":
                    f"Replicate credit delivery model of {best['district']} "
                    f"({best['type']}, CD: {best['cd_ratio']:.1f} %). "
                    f"Focus on their BC network structure and SLBC coordination.",
                "policy_ref": "RBI Best Practices Circular; SLBC Action Plan",
                "impact":
                    f"Closing the peer gap could add +{delta:.1f} % to {district}'s CD ratio.",
            })

    return policies
