# -*- coding: utf-8 -*-
"""
Digital Twin / Predictive Degradation - Core module (Streamlit-friendly)

- Contains ONLY functions/constants.
- Never auto-runs downloads/simulations on import.
- Robust JSON parsing (handles dict wrappers & API errors).
- Provides safe fallbacks so Streamlit doesn't crash.
"""

import os
import io
import math
import json
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path


# ======================================================
# API SETTINGS
# ======================================================


SENSOR_ID_NAME = os.getenv("SENSOR_ID", "Raspberry-Test")

BASE_URL = os.getenv("BASE_URL", "http://textailes.athenarc.gr:5000")
API_KEY = os.getenv("API_KEY", "")
DATA_DIR = Path(os.getenv("DATA_DIR", "/app/data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

SENSOR_DATA_FILE = DATA_DIR / "raspberry_readings.json"
OUTPUT_JSON_FILE = DATA_DIR / "DigitalTwin_Output_fi.json"


class ApiUnauthorizedError(PermissionError):
    pass


def download_raspberry_readings(output_file=None, sensor_id=None):
    """
    Downloads readings from API and saves JSON.
    If unauthorized/failed, raises a clear exception.
    """

    output_file = Path(output_file) if output_file else SENSOR_DATA_FILE
    sensor_id = sensor_id or SENSOR_ID_NAME    


    url = f"{BASE_URL}/sensor-readings"
    params = {"sensor_id": sensor_id}

    headers = {}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    try:
        response = requests.get(url, params=params, headers=headers, timeout=60)
    except Exception as e:
        raise ConnectionError(f"API request failed: {e}")

    # Save raw payload to file for debugging regardless
    try:
        payload = response.json()
    except Exception:
        payload = {"raw_text": response.text}

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    if response.status_code == 401:
        raise ApiUnauthorizedError("401 Unauthorized from API (invalid/missing token or wrong auth header).")

    if not (200 <= response.status_code < 300):
        raise RuntimeError(f"API error status={response.status_code}, payload={payload}")

    return output_file


def _extract_readings_list(data):
    """
    Normalize possible API payloads into a list[dict] readings.
    Accepts:
      - list[dict]
      - dict with a key holding list (data/results/items/readings/...)
    Raises ValueError if not possible.
    """
    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        # common wrappers
        for key in ["data", "results", "items", "readings", "sensor_readings"]:
            if key in data and isinstance(data[key], list):
                return data[key]
        # error dict
        raise ValueError(f"JSON is dict not list. Keys={list(data.keys())}. Payload={data}")

    raise ValueError(f"Unexpected JSON type: {type(data)}")


def process_sensor_json(input_file=None):
    """
    Reads JSON file and extracts humidity, temperature, timestamps.
    Returns: df, rh_series, temp_series, timestamps
    Never throws the pandas scalar-index error; instead raises clear ValueError.
    """
    input_file = Path(input_file) if input_file else SENSOR_DATA_FILE
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    readings = _extract_readings_list(data)
    df = pd.DataFrame(readings)

    required = {"timestamp", "humidity", "temperature"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected fields {missing}. Columns found: {list(df.columns)}")

    df = df.sort_values("timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])

    # Extract series
    rh_series = pd.to_numeric(df["humidity"], errors="coerce").dropna().astype(float).tolist()
    temp_series = pd.to_numeric(df["temperature"], errors="coerce").dropna().astype(float).tolist()
    timestamps = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()

    if len(rh_series) == 0 or len(temp_series) == 0:
        raise ValueError("Parsed sensor data but RH/Temp series is empty after cleaning.")

    return df, rh_series, temp_series, timestamps


def sample_sensor_data(n=30, seed=7):
    """
    Always-available fallback data so the app runs even if API is unauthorized.
    """
    rng = np.random.default_rng(seed)
    # RH around 55-75 with some variation
    rh = np.clip(rng.normal(loc=62, scale=8, size=n), 20, 95).tolist()
    # Temp around 22-28
    temp = np.clip(rng.normal(loc=25, scale=2.5, size=n), 10, 40).tolist()
    # fake timestamps
    base = pd.Timestamp("2026-03-02 10:00:00")
    ts = [(base + pd.Timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S") for i in range(n)]
    df = pd.DataFrame({"timestamp": ts, "humidity": rh, "temperature": temp})
    return df, rh, temp, ts


# ======================================================
# MATERIAL + ENVIRONMENT PROFILES
# ======================================================
MATERIAL_PROFILES = {
    "cotton": {
        "mechanical_risk": {"safe_rh_range": (40, 60), "safe_temp_range": (15, 25)},
        "chemical_risk": {"rh_threshold": 65, "temp_threshold": 28},
        "thermal_k": 0.06
    },
    "silk": {
        "mechanical_risk": {"safe_rh_range": (40, 60), "safe_temp_range": (15, 25)},
        "chemical_risk": {"rh_threshold": 65, "temp_threshold": 28},
        "thermal_k": 0.06
    },
    "wool": {
        "mechanical_risk": {"safe_rh_range": (40, 60), "safe_temp_range": (15, 25)},
        "chemical_risk": {"rh_threshold": 65, "temp_threshold": 28},
        "thermal_k": 0.06
    }
}

ENVIRONMENT_CLASSES = {
    "AA": {"rh": (45, 55), "temp": (20, 25)},
    "A":  {"rh": (40, 60), "temp": (15, 25)},
    "B":  {"rh": (30, 70), "temp": (5, 30)},
    "C":  {"rh": (25, 75), "temp": (5, 30)},
    "D":  {"rh": (0, 75),  "temp": (5, 30)},
}
RISK_SCORES = {"AA": 1, "A": 2, "B": 3, "C": 4, "D": 5}


def classify_environment(rh, temp):
    for cls, lim in ENVIRONMENT_CLASSES.items():
        rmin, rmax = lim["rh"]
        tmin, tmax = lim["temp"]
        if rmin <= rh <= rmax and tmin <= temp <= tmax:
            return cls
    return "D"


def compute_harm_scores(rh_series, temp, material, w_mech=1.0, w_chem=1.0, w_bio=1.0):
    prof = MATERIAL_PROFILES[material]
    safe_rh = prof["mechanical_risk"]["safe_rh_range"]
    safe_t = prof["mechanical_risk"]["safe_temp_range"]
    rh_thr = prof["chemical_risk"]["rh_threshold"]
    t_thr = prof["chemical_risk"]["temp_threshold"]

    N = len(rh_series)

    mech_days = sum(1 for r in rh_series if not (safe_rh[0] <= r <= safe_rh[1])) \
                + (1 if not (safe_t[0] <= temp <= safe_t[1]) else 0)
    mech = mech_days / max(1, N)

    chem = (sum(1 for r in rh_series if r > rh_thr) / max(1, N)) \
           + (0.2 if temp > t_thr else 0.0)

    longest, curr = 0, 0
    for r in rh_series:
        if r > 65:
            curr += 1
            longest = max(longest, curr)
        else:
            curr = 0
    bio = longest / max(1, N)

    diffs = [abs(rh_series[i] - rh_series[i - 1]) for i in range(1, N)]
    fluc = sum(1 for d in diffs if d > 8.0) / max(1, len(diffs))

    total = w_mech * mech + w_chem * chem + w_bio * bio + 0.5 * fluc

    return {
        "mechanical": mech,
        "chemical": chem,
        "biological": bio,
        "fluctuation": fluc,
        "total": total
    }


def per_day_adjust(rh_series, temp, suggestion, effect="offset"):
    rh_series = list(rh_series)
    adj = []
    adj_temp = temp

    if suggestion == "dehumidifier":
        for v in rh_series:
            dv = -10 if v > 60 else (-5 if v > 55 else 0)
            adj.append(float(np.clip(v + dv, 0, 100)))
    elif suggestion == "heater":
        adj_temp = temp + 5
        adj = [float(np.clip(v - 5, 0, 100)) for v in rh_series]
    else:
        adj = [float(v) for v in rh_series]

    return adj, float(adj_temp)


def evaluate_environmental_choice(
    material, rh_series, temp, effect="offset",
    w_mech=1.0, w_chem=1.0, w_bio=1.0,
    light_harm=0.0, w_light=1.0
):
    candidates = ["dehumidifier", "heater", "nothing"]
    scored = []

    for opt in candidates:
        rh_adj, t_adj = per_day_adjust(rh_series, temp, opt, effect)
        harm = compute_harm_scores(rh_adj, t_adj, material, w_mech, w_chem, w_bio)

        env_class = classify_environment(float(np.mean(rh_adj)), float(t_adj))
        cls_score = RISK_SCORES[env_class]

        total_no_light = harm["total"] + 0.2 * cls_score
        total = total_no_light + w_light * float(light_harm)

        harm["light"] = float(light_harm)
        harm["total_no_light"] = total_no_light
        harm["total_with_light"] = total

        scored.append((opt, total, env_class, rh_adj, t_adj, harm))

    scored.sort(key=lambda x: x[1])
    best = scored[0]

    return {
        "suggestion": best[0],
        "score": best[1],
        "class": best[2],
        "adjusted_rh_series": best[3],
        "adjusted_temp": best[4],
        "harm_breakdown": best[5],
    }


# ======================================================
# DEGRADATION MODEL
# ======================================================
DEG_RULES = {
    "Cotton": [(60, 0.0), (75, 0.2), (100, 0.5)],
    "Silk":   [(60, 0.1), (75, 0.4), (100, 0.7)],
    "Wool":   [(60, 0.0), (75, 0.15), (100, 0.4)]
}


def daily_deg_from_rh(rh, fabric):
    for max_rh, rate in DEG_RULES[fabric]:
        if rh <= max_rh:
            return rate
    return DEG_RULES[fabric][-1][1]


def run_simulation_series(fabric, rh_series, temp, thermal_k=0.06):
    total = 0.0
    rows = []
    for i, rh in enumerate(rh_series, start=1):
        base = daily_deg_from_rh(rh, fabric)
        mult = math.exp(thermal_k * (temp - 20))
        d = base * mult
        total += d
        rows.append({
            "Day": i,
            "RH (%)": float(rh),
            "Daily Degradation (%)": round(float(d), 3),
            "Total Degradation So Far (%)": round(float(total), 2),
        })
    return pd.DataFrame(rows)


def adjust_rh_series(rh_series, scenario="stable", delta=0.05):
    arr = np.array(rh_series, dtype=float)
    if scenario == "deterioration":
        return np.clip(arr * (1 + delta), 0, 100)
    elif scenario == "dehumidifier":
        return np.clip(arr * (1 - delta), 0, 100)
    else:
        return arr


# ======================================================
# LIGHT HARM
# ======================================================
def compute_light_harm_from_df(df_light, bg_choice="ignore", dose_limit=50.0):
    if df_light is None or bg_choice == "ignore":
        return {"harm_score": 0.0, "damage_level": "Ignored", "dose": None, "dE": None, "bg_used": "ignored"}

    col = "Black" if bg_choice == "black" else "White"
    dE = df_light[f"DE00 {col}"].iloc[-1]
    dose = df_light[f"Dose [Mlx·h] {col}"].iloc[-1]
    harm = min(1.0, float(dose) / float(dose_limit))

    return {
        "harm_score": harm,
        "damage_level": "Visible" if float(dE) > 3 else "Slight",
        "dose": float(dose),
        "dE": float(dE),
        "bg_used": bg_choice
    }


# ======================================================
# JSON OUTPUT
# ======================================================
def generate_output_json_ui(
    fabric, temp, rh_series, rh_adj, df_orig, df_adj,
    eval_res, light_res, effect_model="offset",
    weights=None, bg_choice="ignore", dose_limit=None,
    projection_years=5, timestamps=None,
    output_file = None
):

    output_file = Path(output_file) if output_file else OUTPUT_JSON_FILE
    def make_serializable(obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, (list, tuple, np.ndarray)):
            return [make_serializable(i) for i in obj]
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        return obj

    base_deg = float(df_adj["Total Degradation So Far (%)"].iloc[-1])
    projection = []
    monthly_rate = base_deg / max(1, len(df_adj))

    for m in range(6, projection_years * 12 + 1, 6):
        proj_deg = round(base_deg + monthly_rate * m, 2)
        projection.append({
            "months": m,
            "predicted_total_degradation": proj_deg,
            "expected_class": eval_res["class"]
        })

    scenario_summary = {}
    if "scenarios" in eval_res:
        for sc, data in eval_res["scenarios"].items():
            scenario_summary[sc] = {
                "adjusted_RH_series": make_serializable(data.get("adjusted_RH_series", [])),
                "final_total_deg": float(data["final_total_deg"])
            }

    output = {
        "timestamp": datetime.now().isoformat(),
        "module": "Digital Twin / Predictive Degradation",
        "user_inputs": {
            "fabric": str(fabric),
            "temperature_C": float(temp),
            "projection_years": int(projection_years),
            "effect_model": str(effect_model),
            "weights": make_serializable(weights),
            "light_background": str(bg_choice),
            "dose_limit_Mlxh": float(dose_limit) if dose_limit is not None else None
        },
        "simulation_summary": {
            "suggested_action": eval_res["suggestion"],
            "environment_class": eval_res["class"],
            "average_RH": float(np.mean(rh_series)) if len(rh_series) else None
        },
        "harm_assessment": make_serializable(eval_res["harm_breakdown"]),
        "simulation_results": {
            "timestamps": make_serializable(timestamps),
            "original_total_deg": float(df_orig["Total Degradation So Far (%)"].iloc[-1]),
            "adjusted_total_deg": float(df_adj["Total Degradation So Far (%)"].iloc[-1]),
            "original_RH_series": make_serializable(rh_series),
            "adjusted_RH_series": make_serializable(rh_adj),
        },
        "light_analysis": make_serializable(light_res),
        "long_term_projection": projection,
        "scenarios": scenario_summary
    }

    serializable_output = make_serializable(output)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(serializable_output, f, indent=2, ensure_ascii=False)

    return serializable_output


# ======================================================
# MAIN PIPELINE
# ======================================================
def run_full_simulation(
    fabric, avg_temp, rh_series, timestamps, effect_model,
    w_mech=1.0, w_chem=1.0, w_bio=1.0, w_light=1.0,
    bg_choice="ignore", dose_limit=50.0, projection_years=5,
    make_plots=True,
    output_file = None
):
    # Light analysis placeholder
    output_file = Path(output_file) if output_file else OUTPUT_JSON_FILE
    df_light = None
    light_res = compute_light_harm_from_df(df_light, bg_choice=bg_choice, dose_limit=dose_limit)

    # Evaluate environment
    eval_res = evaluate_environmental_choice(
        fabric.lower(),
        rh_series,
        avg_temp,
        effect_model,
        w_mech,
        w_chem,
        w_bio,
        light_res["harm_score"],
        w_light
    )

    rh_adj = eval_res["adjusted_rh_series"]

    # Baseline and adjusted
    df_orig = run_simulation_series(fabric, rh_series, avg_temp)
    df_adj = run_simulation_series(fabric, rh_adj, avg_temp)

    # Scenarios
    scenarios = {}
    for sc in ["stable", "deterioration", "dehumidifier"]:
        adj_rh = adjust_rh_series(rh_series, sc)
        df_sim = run_simulation_series(fabric, adj_rh, avg_temp)
        scenarios[sc] = {"adjusted_rh": adj_rh.tolist(), "df": df_sim}

    eval_res["scenarios"] = {
        sc: {
            "adjusted_RH_series": data["adjusted_rh"],
            "final_total_deg": float(data["df"]["Total Degradation So Far (%)"].iloc[-1])
        }
        for sc, data in scenarios.items()
    }

    # Plots -> return figs (Streamlit will display)
    fig_rh = None
    fig_deg = None

    if make_plots:
        fig_rh = plt.figure(figsize=(8, 4))
        plt.plot(rh_series, "o-", label="Original RH")
        plt.plot(rh_adj, "s-", label="Adjusted RH")
        plt.legend()
        plt.title("RH Comparison")
        plt.grid(True)

        fig_deg = plt.figure(figsize=(8, 4))
        for sc, data in scenarios.items():
            plt.plot(data["df"]["Day"], data["df"]["Total Degradation So Far (%)"], label=sc.capitalize())
        plt.legend()
        plt.title("Degradation per Scenario")
        plt.grid(True)

    weights = {"mechanical": w_mech, "chemical": w_chem, "biological": w_bio, "light": w_light}

    out_json = generate_output_json_ui(
        fabric, avg_temp, rh_series, rh_adj, df_orig, df_adj,
        eval_res, light_res, effect_model,
        weights, bg_choice, dose_limit,
        projection_years=projection_years,
        timestamps=timestamps,
        output_file=output_file
    )

    return {
        "df_orig": df_orig,
        "df_adj": df_adj,
        "eval_res": eval_res,
        "light_res": light_res,
        "output_json": out_json,
        "fig_rh": fig_rh,
        "fig_deg": fig_deg
    }