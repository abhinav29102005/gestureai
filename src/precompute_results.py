import os
import sys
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

def precompute():
    os.makedirs("data/results", exist_ok=True)
    os.makedirs("next-dashboard/public/data/results", exist_ok=True)
    logger.info("Loading Machine Learning assets...")
    le = joblib.load('data/processed/label_encoder.pkl')
    scaler = joblib.load('data/processed/scaler.pkl')
    
    # Load trained production ML classifier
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
        # Batch window extraction for efficiency
        windows = []
        for i in range(0, len(data) - WINDOW_SIZE, STRIDE):
            windows.append(data[i:i+WINDOW_SIZE])
            
        if not windows:
            continue
            
        windows = np.array(windows) # (M, 200, 8)
        
        # Batch ML feature extraction & prediction
        feat_windows = extract_window_features(windows)
        probs = model.predict_proba(feat_windows, is_extracted=True) # (M, num_classes)
        preds = np.argmax(probs, axis=1)
        
        for k in range(len(windows)):
            window = windows[k]
            idx = preds[k]
            conf = float(probs[k][idx])
            act_name = le.classes_[idx]
            
            # Temporal kinetic energy envelope (Millisecond gesture localization)
            window_energy = np.sum(window**2, axis=1)
            attention = (window_energy / (window_energy.sum() + 1e-8)).tolist()
            
            # Local sensor channel importance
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
        df_results.to_parquet(f"next-dashboard/public/data/results/sub_{sub}.parquet", compression='snappy', engine='pyarrow', version='1.0')
        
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
        
    logger.info("ML Global stats and inference manifests generated successfully.")

if __name__ == "__main__":
    precompute()
