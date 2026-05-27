"""
=============================================================
 SERVIDOR FLASK — Football Oracle API
=============================================================
Corre con:  python app.py
Abre en:    http://localhost:5000
 
Endpoints:
  GET /                          → dashboard HTML
  GET /api/matches               → todos los partidos (matches.csv)
  GET /api/matches?league=La+Liga
  GET /api/monte-carlo           → resultados Monte Carlo por liga
  GET /api/predictions           → predicciones ML por equipo
  GET /api/standings?league=...  → tabla de posiciones calculada al vuelo
  GET /api/status                → estado del sistema (archivos disponibles)
=============================================================
"""
 
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
import json
import os
 
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
VIZ_DIR   = os.path.join(BASE_DIR, "viz")
 
app = Flask(__name__, static_folder=VIZ_DIR)
CORS(app)
 
# ── HELPERS ──────────────────────────────────────────────────
 
def load_matches() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "matches.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=["date"])
    df["date"] = df["date"].astype(str)
    return df
 
def load_json(filename: str) -> dict | list | None:
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
 
def compute_standings(df: pd.DataFrame) -> list[dict]:
    """Calcula tabla de posiciones desde un DataFrame de partidos."""
    records = []
    for _, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        hg, ag, res = row["home_goals"], row["away_goals"], row["result"]
        records += [
            {"team": h, "gf": hg, "ga": ag,
             "pts": 3 if res=="H" else (1 if res=="D" else 0),
             "w": int(res=="H"), "d": int(res=="D"), "l": int(res=="A")},
            {"team": a, "gf": ag, "ga": hg,
             "pts": 3 if res=="A" else (1 if res=="D" else 0),
             "w": int(res=="A"), "d": int(res=="D"), "l": int(res=="H")},
        ]
 
    df_r = pd.DataFrame(records)
    if df_r.empty:
        return []
 
    grouped = df_r.groupby("team").agg(
        played=("pts","count"), points=("pts","sum"),
        wins=("w","sum"), draws=("d","sum"), losses=("l","sum"),
        gf=("gf","sum"), ga=("ga","sum")
    ).reset_index()
    grouped["gd"] = grouped["gf"] - grouped["ga"]
    grouped = grouped.sort_values(["points","gd","gf"], ascending=False).reset_index(drop=True)
    grouped["position"] = grouped.index + 1
    return grouped.to_dict(orient="records")
 
 
# ── RUTAS ─────────────────────────────────────────────────────
 
@app.route("/")
def index():
    """Sirve el dashboard HTML."""
    return send_from_directory(VIZ_DIR, "dashboard.html")
 
# -- /api/status
@app.route("/api/status")
def status():
    files = ["matches.csv", "predictions.csv",
             "monte_carlo_results.json", "features.csv"]
    info = {}
    for f in files:
        path = os.path.join(DATA_DIR, f)
        info[f] = {
            "exists": os.path.exists(path),
            "size_kb": round(os.path.getsize(path)/1024, 1) if os.path.exists(path) else 0,
        }
 
    df = load_matches()
    return jsonify({
        "status": "ok",
        "files": info,
        "total_matches": len(df),
        "leagues": sorted(df["league"].unique().tolist()) if not df.empty else [],
    })
 
# -- /api/matches
@app.route("/api/matches")
def matches():
    df = load_matches()
    if df.empty:
        return jsonify({"error": "matches.csv no encontrado. Corre 01_fetch_data.py"}), 404
 
    league = request.args.get("league")
    if league:
        df = df[df["league"] == league]
 
    matchday = request.args.get("matchday", type=int)
    if matchday:
        df = df[df["matchday"] == matchday]
 
    limit = request.args.get("limit", type=int)
    if limit:
        df = df.head(limit)
 
    return jsonify({
        "count": len(df),
        "matches": df.to_dict(orient="records"),
    })
 
# -- /api/standings
@app.route("/api/standings")
def standings():
    df = load_matches()
    if df.empty:
        return jsonify({"error": "matches.csv no encontrado"}), 404
 
    league = request.args.get("league")
    if not league:
        # devuelve todas las ligas
        result = {}
        for lg in df["league"].unique():
            df_lg = df[df["league"] == lg]
            result[lg] = compute_standings(df_lg)
        return jsonify(result)
 
    df_lg = df[df["league"] == league]
    if df_lg.empty:
        return jsonify({"error": f"Liga '{league}' no encontrada"}), 404
 
    # Soporte para tabla a mitad de temporada
    cutoff = request.args.get("cutoff_matchday", type=int)
    if cutoff:
        df_lg = df_lg[df_lg["matchday"] <= cutoff]
 
    return jsonify({
        "league": league,
        "standings": compute_standings(df_lg),
    })
 
# -- /api/monte-carlo
@app.route("/api/monte-carlo")
def monte_carlo():
    data = load_json("monte_carlo_results.json")
    if data is None:
        return jsonify({"error": "monte_carlo_results.json no encontrado. Corre 03_monte_carlo.py"}), 404
 
    league = request.args.get("league")
    if league:
        if league not in data:
            return jsonify({"error": f"Liga '{league}' no encontrada"}), 404
        # ordenar por probabilidad descendente
        sorted_data = dict(sorted(data[league].items(), key=lambda x: -x[1]))
        return jsonify({"league": league, "probabilities": sorted_data})
 
    # todas las ligas
    return jsonify(data)
 
# -- /api/predictions
@app.route("/api/predictions")
def predictions():
    path = os.path.join(DATA_DIR, "predictions.csv")
    if not os.path.exists(path):
        return jsonify({"error": "predictions.csv no encontrado. Corre 02_ml_model.py"}), 404
 
    df = pd.read_csv(path)
    league = request.args.get("league")
    if league:
        df = df[df["league"] == league]
 
    top_n = request.args.get("top", type=int, default=10)
    df = df.sort_values("win_prob_norm", ascending=False).groupby("league").head(top_n)
 
    # columnas relevantes para el frontend
    cols = ["league","team","points","position","win_prob_norm",
            "recent_form_avg","goals_for","goals_against","goal_diff"]
    cols = [c for c in cols if c in df.columns]
 
    return jsonify({
        "count": len(df),
        "predictions": df[cols].to_dict(orient="records"),
    })
 
# -- /api/summary  (todo junto para el dashboard con 1 sola llamada)
@app.route("/api/summary")
def summary():
    league = request.args.get("league")
    df = load_matches()
    mc = load_json("monte_carlo_results.json")
 
    pred_path = os.path.join(DATA_DIR, "predictions.csv")
    preds = pd.read_csv(pred_path) if os.path.exists(pred_path) else pd.DataFrame()
 
    result = {}
    leagues = sorted(df["league"].unique().tolist()) if not df.empty else []
 
    for lg in (leagues if not league else [league]):
        df_lg = df[df["league"] == lg] if not df.empty else pd.DataFrame()
        md_max = int(df_lg["matchday"].max()) if not df_lg.empty else 0
 
        # tabla completa
        standings = compute_standings(df_lg)
 
        # monte carlo top 10
        mc_lg = {}
        if mc and lg in mc:
            mc_lg = dict(sorted(mc[lg].items(), key=lambda x: -x[1])[:10])
 
        # predicciones ML top 10
        ml_lg = []
        if not preds.empty and lg in preds["league"].values:
            cols = ["team","points","position","win_prob_norm","recent_form_avg"]
            cols = [c for c in cols if c in preds.columns]
            ml_lg = (preds[preds["league"]==lg][cols]
                     .sort_values("win_prob_norm", ascending=False)
                     .head(10).to_dict(orient="records"))
 
        result[lg] = {
            "total_matchdays": md_max,
            "total_matches": len(df_lg),
            "standings": standings,
            "monte_carlo": mc_lg,
            "ml_predictions": ml_lg,
        }
 
    return jsonify(result)
 
 
# ── RUN ───────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀 Football Oracle API arrancando...")
    print(f"   Dashboard: http://localhost:5000")
    print(f"   API:       http://localhost:5000/api/status\n")
    app.run(debug=True, port=5000)
 