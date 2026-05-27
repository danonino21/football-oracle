"""
=============================================================
 SCRIPT: MODELO DE ML — PREDICCIÓN DE CAMPEÓN
=============================================================
A partir de los datos de la primera mitad de temporada,
predice qué equipo tiene más probabilidades de ser campeón.
=============================================================
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report
import joblib
import os
import json

DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# ── FUNCIÓN: CALCULAR TABLA DE POSICIONES ─────────────────────
def compute_standings(df_matches: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula la tabla de posiciones a partir de los partidos.
    Devuelve un DataFrame con métricas por equipo.
    """
    records = []

    for _, row in df_matches.iterrows():
        home, away = row["home_team"], row["away_team"]
        hg,   ag   = row["home_goals"], row["away_goals"]
        res        = row["result"]

        # Local
        records.append({
            "team":      home,
            "is_home":   1,
            "gf":        hg,   # goles a favor
            "ga":        ag,   # goles en contra
            "points":    3 if res == "H" else (1 if res == "D" else 0),
            "win":       1 if res == "H" else 0,
            "draw":      1 if res == "D" else 0,
            "loss":      1 if res == "A" else 0,
        })
        # Visitante
        records.append({
            "team":      away,
            "is_home":   0,
            "gf":        ag,
            "ga":        hg,
            "points":    3 if res == "A" else (1 if res == "D" else 0),
            "win":       1 if res == "A" else 0,
            "draw":      1 if res == "D" else 0,
            "loss":      1 if res == "H" else 0,
        })

    df = pd.DataFrame(records)
    grouped = df.groupby("team").agg(
        games        = ("points", "count"),
        points       = ("points", "sum"),
        wins         = ("win",    "sum"),
        draws        = ("draw",   "sum"),
        losses       = ("loss",   "sum"),
        goals_for    = ("gf",     "sum"),
        goals_against= ("ga",     "sum"),
        home_points  = ("points", lambda x: x[df.loc[x.index, "is_home"] == 1].sum()),
    ).reset_index()

    grouped["goal_diff"]     = grouped["goals_for"] - grouped["goals_against"]
    grouped["points_pg"]     = grouped["points"]  / grouped["games"]  # puntos por partido
    grouped["gf_pg"]         = grouped["goals_for"] / grouped["games"]
    grouped["ga_pg"]         = grouped["goals_against"] / grouped["games"]
    grouped["win_rate"]      = grouped["wins"]  / grouped["games"]
    grouped["draw_rate"]     = grouped["draws"] / grouped["games"]
    grouped["position"]      = grouped["points"].rank(ascending=False, method="min")

    return grouped.set_index("team")

# ── FUNCIÓN: FORMA RECIENTE (últimos N partidos) ───────────────
def compute_recent_form(df_matches: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """
    Calcula la forma de los últimos N partidos para cada equipo.
    Devuelve puntos promedio en esos N partidos.
    """
    df_sorted = df_matches.sort_values("date")
    team_form = {}

    all_teams = set(df_sorted["home_team"]).union(set(df_sorted["away_team"]))

    for team in all_teams:
        team_matches = df_sorted[
            (df_sorted["home_team"] == team) | (df_sorted["away_team"] == team)
        ].tail(n)

        pts_list = []
        for _, row in team_matches.iterrows():
            if row["home_team"] == team:
                pts = 3 if row["result"] == "H" else (1 if row["result"] == "D" else 0)
            else:
                pts = 3 if row["result"] == "A" else (1 if row["result"] == "D" else 0)
            pts_list.append(pts)

        team_form[team] = np.mean(pts_list) if pts_list else 0.0

    return pd.Series(team_form, name="recent_form_avg")

# ── FUNCIÓN: CONSTRUIR FEATURES ────────────────────────────────
def build_features(df: pd.DataFrame, league: str, cutoff_matchday: int = 19) -> pd.DataFrame:
    """
    Para una liga dada, construye las features de cada equipo
    usando solo partidos hasta la jornada de corte.

    Retorna un DataFrame con equipos como filas y features como columnas.
    """
    df_league = df[df["league"] == league].copy()
    max_md    = df_league["matchday"].max()

    # Detectar mitad de temporada automáticamente
    if cutoff_matchday is None:
        cutoff_matchday = max_md // 2

    df_first_half = df_league[df_league["matchday"] <= cutoff_matchday]
    df_full       = df_league  # para saber quién ganó la liga

    # Tabla a mitad de temporada
    standings  = compute_standings(df_first_half)
    form_5     = compute_recent_form(df_first_half, n=5)
    form_10    = compute_recent_form(df_first_half, n=10)

    # Quién ganó la liga (máx puntos al final)
    final_standings = compute_standings(df_full)
    champion        = final_standings["points"].idxmax()

    features = standings.join(form_5).join(form_10.rename("form_10_avg"))
    features["is_champion"] = (features.index == champion).astype(int)
    features["league"]      = league
    features["cutoff_md"]   = cutoff_matchday
    features["max_md"]      = max_md

    return features.reset_index()

# ── FEATURES SELECCIONADAS PARA EL MODELO ─────────────────────
FEATURE_COLS = [
    "points", "wins", "draws", "losses",
    "goals_for", "goals_against", "goal_diff",
    "points_pg", "gf_pg", "ga_pg",
    "win_rate", "draw_rate",
    "home_points", "position",
    "recent_form_avg", "form_10_avg",
]

# ── MAIN ──────────────────────────────────────────────────────
def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Cargar datos
    csv_path = os.path.join(DATA_DIR, "matches.csv")
    df = pd.read_csv(csv_path, parse_dates=["date"])
    print(f"✅ Dataset cargado: {len(df)} partidos\n")

    leagues = df["league"].unique()

    # ── 1. CONSTRUIR DATASET DE FEATURES ─────────────────────
    all_features = []
    for league in leagues:
        max_md     = df[df["league"] == league]["matchday"].max()
        cutoff_md  = max_md // 2
        feats      = build_features(df, league, cutoff_md)
        all_features.append(feats)
        print(f"  {league}: corte en jornada {cutoff_md}/{max_md}, "
              f"campeón = {feats[feats['is_champion']==1]['team'].values[0]}")

    df_feats = pd.concat(all_features, ignore_index=True)
    df_feats.to_csv(os.path.join(DATA_DIR, "features.csv"), index=False)
    print(f"\n💾 Features guardadas: {len(df_feats)} filas\n")

    # ── 2. ENTRENAR MODELO ────────────────────────────────────
    X = df_feats[FEATURE_COLS].fillna(0)
    y = df_feats["is_champion"]

    print(f"  Balance de clases: {y.value_counts().to_dict()}")
    print(f"  (1 campeón por liga × {len(leagues)} ligas = {y.sum()} campeones)\n")

    # Pipeline: escalado + Random Forest balanceado
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    RandomForestClassifier(
            n_estimators      = 300,
            max_depth         = 6,
            min_samples_leaf  = 2,
            class_weight      = "balanced",   # maneja el desbalanceo
            random_state      = 42,
        )),
    ])

    # Cross-validation (k=3 porque el dataset es pequeño)
    cv     = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc")
    print(f"  ROC-AUC (CV 3-fold): {scores.mean():.3f} ± {scores.std():.3f}")
    print("  (Con más temporadas de datos reales este score mejora mucho)\n")

    # Entrenar en todo el dataset
    pipeline.fit(X, y)

    # ── 3. IMPORTANCIA DE FEATURES ────────────────────────────
    rf        = pipeline.named_steps["clf"]
    importances = pd.Series(rf.feature_importances_, index=FEATURE_COLS)
    print("🏆 Top 8 features más importantes:")
    print(importances.sort_values(ascending=False).head(8).round(3).to_string())

    # ── 4. PREDICCIÓN PARA CADA LIGA ─────────────────────────
    print("\n\n📊 PROBABILIDADES DE CAMPEONATO (a mitad de temporada):\n")
    predictions = []

    for league in leagues:
        df_league = df_feats[df_feats["league"] == league].copy()
        X_league  = df_league[FEATURE_COLS].fillna(0)

        proba    = pipeline.predict_proba(X_league)[:, 1]  # P(campeón)
        # Normalizar para que sumen 100% dentro de la liga
        proba_norm = proba / proba.sum()

        df_league = df_league.copy()
        df_league["win_prob"]      = proba
        df_league["win_prob_norm"] = proba_norm
        df_league = df_league.sort_values("win_prob_norm", ascending=False)

        print(f"  ── {league} ──")
        top5 = df_league[["team","points","position","win_prob_norm"]].head(5)
        top5["win_prob_norm"] = (top5["win_prob_norm"] * 100).round(1)
        top5.columns = ["Equipo", "Pts (mitad)", "Pos", "P(campeón) %"]
        print(top5.to_string(index=False))
        print()
        predictions.append(df_league)

    df_preds = pd.concat(predictions, ignore_index=True)
    df_preds.to_csv(os.path.join(DATA_DIR, "predictions.csv"), index=False)
    print(f"💾 Predicciones guardadas en data/predictions.csv")

    # ── 5. GUARDAR MODELO ─────────────────────────────────────
    model_path = os.path.join(MODELS_DIR, "champion_model.pkl")
    joblib.dump(pipeline, model_path)
    print(f"💾 Modelo guardado en: {model_path}")

    # Guardar también las columnas de features (necesario para el script 3)
    meta = {"feature_cols": FEATURE_COLS}
    with open(os.path.join(MODELS_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f)

    return pipeline, df_preds

if __name__ == "__main__":
    model, preds = main()
