import os
import sys
import shutil
import glob
import pandas as pd
import numpy as np
import joblib
import json
import logging
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import GestureMLClassifier, SENSOR_CHANNELS, extract_window_features

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_subject_json(sub_id: str, df_results: pd.DataFrame) -> dict:
    """
    Build a compact, frontend-ready JSON payload for a single subject so the
    Next.js dashboard works 100% statically without any backend or Parquet reader.
    """
    total_frames = len(df_results)
    if total_frames == 0:
        return {
            "subjectId": str(sub_id),
            "totalFrames": 0,
            "activityStats": [],
            "timeline": [],
            "liveSamples": [],
        }

    activity_map = {}
    timeline = []
    live_samples = []

    timeline_step = max(1, total_frames // 200)
    live_step = max(1, total_frames // 24)

    for i, row in enumerate(df_results.itertuples(index=False)):
        act = str(row.activity)
        conf = float(row.confidence)
        local_imp = [round(float(v), 4) for v in row.local_imp]
        attention = [round(float(v), 4) for v in row.attention]

        if act not in activity_map:
            activity_map[act] = {"count": 0, "totalConf": 0.0, "totalImp": [0.0] * 8}
        activity_map[act]["count"] += 1
        activity_map[act]["totalConf"] += conf
        for j in range(min(8, len(local_imp))):
            activity_map[act]["totalImp"][j] += local_imp[j]

        if i % timeline_step == 0 and len(timeline) < 200:
            # Downsample attention to 20 bins
            attn_arr = np.array(attention, dtype=float)
            if len(attn_arr) >= 20:
                attn_20 = [round(float(x), 4) for x in attn_arr.reshape(20, -1).mean(axis=1)]
            else:
                attn_20 = attention[:20]
            timeline.append({
                "index": i,
                "activity": act,
                "confidence": round(conf, 4),
                "attention": attn_20,
                "local_imp": local_imp,
            })

        if i % live_step == 0 and len(live_samples) < 24:
            raw_win = np.vstack(row.raw_window).astype(float)
            # Downsample 200 -> 40 points (stride 5) for lightweight live playback
            if raw_win.ndim == 2 and len(raw_win) > 40:
                raw_compact = [[round(float(v), 3) for v in pt] for pt in raw_win[::5]]
            else:
                raw_compact = [[round(float(v), 3) for v in pt] for pt in raw_win]
            live_samples.append({
                "index": i,
                "activity": act,
                "confidence": round(conf, 4),
                "local_imp": local_imp,
                "raw_window": raw_compact,
            })

    activity_stats = []
    for name, d in activity_map.items():
        cnt = d["count"]
        activity_stats.append({
            "name": name,
            "count": cnt,
            "avgConf": round(d["totalConf"] / cnt, 4),
            "avgImp": [round(v / cnt, 4) for v in d["totalImp"]],
        })

    return {
        "subjectId": str(sub_id),
        "totalFrames": total_frames,
        "activityStats": activity_stats,
        "timeline": timeline,
        "liveSamples": live_samples,
    }


def sync_outputs_to_dashboard():
    """Copy ML benchmark/regression/clustering/association JSONs and PNGs to public/data/outputs."""
    src_out = "data/outputs"
    dst_out = "next-dashboard/public/data/outputs"
    os.makedirs(dst_out, exist_ok=True)
    if not os.path.exists(src_out):
        return
    for ext in ("*.json", "*.png"):
        for fpath in glob.glob(os.path.join(src_out, ext)):
            shutil.copy2(fpath, os.path.join(dst_out, os.path.basename(fpath)))
    logger.info(f"Synced ML outputs & plots to {dst_out}")


def export_json_from_parquet():
    """Fast conversion of existing data/results/sub_*.parquet files to static JSON for Cloudflare Pages."""
    os.makedirs("next-dashboard/public/data/results", exist_ok=True)
    # Remove any legacy .parquet files from next-dashboard/public/data/results
    for old_pq in glob.glob("next-dashboard/public/data/results/*.parquet"):
        os.remove(old_pq)

    pq_files = sorted(glob.glob("data/results/sub_*.parquet"))
    for pq in tqdm(pq_files, desc="Exporting Subject JSONs"):
        sub = os.path.basename(pq).replace("sub_", "").replace(".parquet", "")
        df_results = pd.read_parquet(pq)
        payload = build_subject_json(sub, df_results)
        with open(f"next-dashboard/public/data/results/sub_{sub}.json", "w") as f:
            json.dump(payload, f, separators=(",", ":"))

    for meta in ("global_stats.json", "manifest.json"):
        src = os.path.join("data/results", meta)
        dst = os.path.join("next-dashboard/public/data/results", meta)
        if os.path.exists(src):
            shutil.copy2(src, dst)

    sync_outputs_to_dashboard()
    logger.info("Static JSON export complete.")


def precompute():
    os.makedirs("data/results", exist_ok=True)
    os.makedirs("next-dashboard/public/data/results", exist_ok=True)
    for old_pq in glob.glob("next-dashboard/public/data/results/*.parquet"):
        os.remove(old_pq)

    logger.info("Loading Machine Learning assets...")
    le = joblib.load('data/processed/label_encoder.pkl')
    scaler = joblib.load('data/processed/scaler.pkl')
    feat_scaler = joblib.load('data/processed/feat_scaler.pkl')

    model_path = "models/best_model.joblib"
    if not os.path.exists(model_path):
        logger.error(f"Model {model_path} not found. Please run main.py training first.")
        return

    model = GestureMLClassifier.load(model_path)
    base_channel_attributions = model.get_sensor_channel_attributions()
    base_attr_vector = np.array([base_channel_attributions[s] for s in SENSOR_CHANNELS])

    logger.info("Loading processed full dataset...")
    df = pd.read_csv("data/processed/processed_full_dataset.csv")
    sensors = SENSOR_CHANNELS
    WINDOW_SIZE = 200
    STRIDE = 100

    subjects = df['user_id'].unique()

    global_activity = {}
    global_imp = [0.0] * 8
    imp_count = 0
    total_frames = 0
    subject_summaries = []

    for sub in tqdm(subjects, desc="Precomputing ML Inference Across Subjects"):
        sub_df = df[df['user_id'] == sub].copy()
        sub_df[sensors] = scaler.transform(sub_df[sensors])
        data = sub_df[sensors].values

        results = []
        windows = []
        for i in range(0, len(data) - WINDOW_SIZE, STRIDE):
            windows.append(data[i:i + WINDOW_SIZE])

        if not windows:
            continue

        windows = np.array(windows)
        feat_windows = extract_window_features(windows)
        feat_windows = feat_scaler.transform(feat_windows)
        probs = model.predict_proba(feat_windows, is_extracted=True)
        preds = np.argmax(probs, axis=1)

        for k in range(len(windows)):
            window = windows[k]
            idx = preds[k]
            conf = float(probs[k][idx])
            act_name = le.classes_[idx]

            window_energy = np.sum(window**2, axis=1)
            attention = (window_energy / (window_energy.sum() + 1e-8)).tolist()

            window_vars = np.var(window, axis=0)
            local_raw = window_vars * base_attr_vector
            local_imp = (local_raw / (local_raw.sum() + 1e-8)).tolist()

            results.append({
                "activity": act_name,
                "confidence": conf,
                "attention": attention,
                "local_imp": local_imp,
                "raw_window": window.tolist()
            })

            total_frames += 1
            if act_name not in global_activity:
                global_activity[act_name] = {"count": 0, "totalConf": 0.0}
            global_activity[act_name]["count"] += 1
            global_activity[act_name]["totalConf"] += conf

            for ch in range(8):
                global_imp[ch] += local_imp[ch]
            imp_count += 1

        df_results = pd.DataFrame(results)
        df_results.to_parquet(f"data/results/sub_{sub}.parquet", compression='snappy', engine='pyarrow', version='1.0')

        # Write compact static JSON for Cloudflare Pages / backend-free frontend
        payload = build_subject_json(str(sub), df_results)
        with open(f"next-dashboard/public/data/results/sub_{sub}.json", "w") as f:
            json.dump(payload, f, separators=(",", ":"))

        if not df_results.empty:
            sub_act_counts = df_results['activity'].value_counts()
            top_activity = sub_act_counts.index[0] if len(sub_act_counts) > 0 else "unknown"
            avg_conf = df_results['confidence'].mean()
        else:
            top_activity = "unknown"
            avg_conf = 0.0

        subject_summaries.append({
            "id": str(sub),
            "totalFrames": len(results),
            "topActivity": top_activity,
            "avgConf": float(avg_conf)
        })

    activity_breakdown = []
    for name, d in global_activity.items():
        activity_breakdown.append({
            "name": name,
            "count": d["count"],
            "avgConf": float(d["totalConf"] / d["count"]) if d["count"] > 0 else 0.0
        })
    activity_breakdown.sort(key=lambda x: x["count"], reverse=True)

    avg_sensor_imp = [float(v / imp_count) if imp_count > 0 else 0.0 for v in global_imp]

    global_stats = {
        "totalSubjects": len(subjects),
        "totalFrames": total_frames,
        "activityBreakdown": activity_breakdown,
        "avgSensorImp": avg_sensor_imp,
        "subjectSummaries": sorted(subject_summaries, key=lambda x: x["id"])
    }

    with open("data/results/global_stats.json", 'w') as f:
        json.dump(global_stats, f, indent=2)
    with open("data/results/manifest.json", 'w') as f:
        json.dump({"subjects": [str(s) for s in sorted(subjects)]}, f, indent=2)

    with open("next-dashboard/public/data/results/global_stats.json", 'w') as f:
        json.dump(global_stats, f, indent=2)
    with open("next-dashboard/public/data/results/manifest.json", 'w') as f:
        json.dump({"subjects": [str(s) for s in sorted(subjects)]}, f, indent=2)

    sync_outputs_to_dashboard()
    logger.info("ML Global stats, JSON datasets, and inference manifests generated successfully.")


if __name__ == "__main__":
    if "--json-only" in sys.argv:
        export_json_from_parquet()
    else:
        precompute()
