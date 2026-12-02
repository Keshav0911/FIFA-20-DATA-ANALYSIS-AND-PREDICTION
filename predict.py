"""Assign FIFA 20 outfield players to skill-based clusters using the saved model.

Usage:
    python predict.py data/players_20.csv --out outputs/predicted_clusters.csv
"""
import argparse
import re

import joblib
import numpy as np
import pandas as pd

WORK_RATE = {"Low": 0.0, "Medium": 0.5, "High": 1.0}


def parse_rating(x):
    if pd.isna(x):
        return np.nan
    m = re.match(r"^\s*(\d+)", str(x))
    return float(m.group(1)) if m else np.nan


def prepare(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    df = df.rename(columns={"club": "club_name"}).copy()
    for c in ["ls", "st", "rs", "lw", "lf", "cf", "rf", "rw"]:
        if c in df.columns:
            df[c] = df[c].apply(parse_rating)
    df["primary_position"] = df["player_positions"].astype(str).str.split(",").str[0].str.strip()
    df = df[df["primary_position"] != "GK"].copy()          # model is for outfield players
    wr = df["work_rate"].astype(str).str.split("/", expand=True)
    df["attack_work_rate"] = wr[0].str.strip().map(WORK_RATE)
    df["defense_work_rate"] = wr[1].str.strip().map(WORK_RATE)
    df["preferred_foot_enc"] = (df["preferred_foot"] == "Right").astype(int)
    feats = bundle["rating_features"] + bundle["style_features"]
    df[feats] = df[feats].fillna(df[feats].median())
    return df


def predict_cluster(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    R = df[bundle["rating_features"]].values.astype(float)
    X = np.hstack([bundle["scaler_rating"].transform(R - R.mean(axis=1, keepdims=True)),
                   bundle["scaler_style"].transform(df[bundle["style_features"]].values.astype(float))])
    return bundle["cluster_model"].predict(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="players CSV in the FIFA 20 format")
    ap.add_argument("--model", default="models/fifa20_cluster_model.joblib")
    ap.add_argument("--out", default="outputs/predicted_clusters.csv")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    df = prepare(pd.read_csv(args.csv, low_memory=False), bundle)
    df["cluster"] = predict_cluster(df, bundle)
    df["cluster_name"] = df["cluster"].map(bundle["cluster_names"])
    cols = [c for c in ["short_name", "primary_position", "overall", "club_name", "cluster", "cluster_name"] if c in df.columns]
    df[cols].to_csv(args.out, index=False)
    print(df["cluster_name"].value_counts().to_string())
    print(f"\nSaved {len(df):,} predictions to {args.out}")


if __name__ == "__main__":
    main()
