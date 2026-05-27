"""
=============================================================
 SCRIPT: SIMULACIÓN DE MONTE CARLO
=============================================================
Simula el resto de la temporada N veces para estimar la
distribución de probabilidad del campeonato.

SUPUESTOS DE LA SIMULACIÓN:
- Se simulan N=10.000 temporadas completas (segunda mitad).
- En cada simulación, los goles de cada partido se generan
  con distribución de Poisson donde:
    λ_home = (media histórica goles home del equipo A)
             × (media histórica goles concedidos away del equipo B)
             / (media global goles por partido de la liga)
  Este es el modelo de Dixon-Coles simplificado (sin el factor
  de corrección para resultados de 0-0 y 1-0), que es el estándar
  de referencia en el mundo académico para predicción de fútbol.
- Home advantage se incorpora multiplicando λ_home × 1.15
  (factor de ventaja local estimado del dataset).
- Empates se resuelven como en las ligas reales: sin desempate
  en la tabla, solo criterio de puntos → diferencia de goles → GF.
- Las probabilidades de campeonato son las frecuencias relativas
  de cuántas veces cada equipo terminó primero en las N simulaciones.
=============================================================
"""

import pandas as pd
import numpy as np
import json
import os

DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

N_SIMULATIONS = 10_000
RANDOM_SEED   = 42
HOME_ADVANTAGE = 1.15  # multiplicador de goles para el equipo local


# ── FUNCIÓN: CALCULAR LAMBDAS (fuerza de ataque/defensa) ──────
def compute_team_strengths(df_played: pd.DataFrame) -> dict:
    """
    Calcula la fuerza de ataque y defensa de cada equipo
    basada en los partidos ya jugados.
    """
    teams = list(set(df_played["home_team"]) | set(df_played["away_team"]))
    strengths = {}

    global_avg_home = df_played["home_goals"].mean()
    global_avg_away = df_played["away_goals"].mean()

    for team in teams:
        home_matches = df_played[df_played["home_team"] == team]
        away_matches = df_played[df_played["away_team"] == team]

        # Ataque: promedio de goles marcados
        att_home = home_matches["home_goals"].mean() if len(home_matches) > 0 else global_avg_home
        att_away = away_matches["away_goals"].mean() if len(away_matches) > 0 else global_avg_away

        # Defensa: promedio de goles concedidos (menor = mejor)
        def_home = home_matches["away_goals"].mean() if len(home_matches) > 0 else global_avg_away
        def_away = away_matches["home_goals"].mean() if len(away_matches) > 0 else global_avg_home

        strengths[team] = {
            "att_home": max(att_home, 0.1),  # evitar lambda=0
            "att_away": max(att_away, 0.1),
            "def_home": max(def_home, 0.1),
            "def_away": max(def_away, 0.1),
        }

    return strengths, global_avg_home, global_avg_away


# ── FUNCIÓN: SIMULAR UN PARTIDO ───────────────────────────────
def simulate_match(home: str, away: str, strengths: dict,
                   global_avg_home: float, global_avg_away: float,
                   rng: np.random.Generator) -> tuple[int, int]:
    """
    Predice el resultado de un partido usando el modelo de Poisson.
    Retorna (goles_home, goles_away).
    """
    s_h = strengths.get(home, {})
    s_a = strengths.get(away, {})

    # λ = (ataque del equipo) × (defensa del rival) / (media global)
    lambda_home = (s_h.get("att_home", global_avg_home) *
                   s_a.get("def_away", global_avg_home) /
                   global_avg_home) * HOME_ADVANTAGE

    lambda_away = (s_a.get("att_away", global_avg_away) *
                   s_h.get("def_home", global_avg_away) /
                   global_avg_away)

    home_goals = rng.poisson(lambda_home)
    away_goals = rng.poisson(lambda_away)

    return int(home_goals), int(away_goals)


# ── FUNCIÓN: SIMULAR SEGUNDA MITAD DE LA TEMPORADA ────────────
def simulate_second_half(df_played: pd.DataFrame,
                          df_pending: pd.DataFrame,
                          strengths: dict,
                          global_avg_home: float,
                          global_avg_away: float,
                          rng: np.random.Generator) -> pd.DataFrame:
    """
    Toma la tabla actual (con partidos ya jugados) y simula
    el resultado de los partidos pendientes.
    Devuelve la tabla final de posiciones.
    """
    # Puntos acumulados en la primera mitad
    points = {}
    gf_total = {}
    ga_total = {}

    all_teams = list(set(df_played["home_team"]) | set(df_played["away_team"]))
    for team in all_teams:
        points[team]   = 0
        gf_total[team] = 0
        ga_total[team] = 0

    for _, row in df_played.iterrows():
        h, a, hg, ag = row["home_team"], row["away_team"], row["home_goals"], row["away_goals"]
        gf_total[h] += hg; ga_total[h] += ag
        gf_total[a] += ag; ga_total[a] += hg
        if hg > ag:
            points[h] += 3
        elif hg < ag:
            points[a] += 3
        else:
            points[h] += 1; points[a] += 1

    # Simular partidos pendientes
    for _, row in df_pending.iterrows():
        h, a = row["home_team"], row["away_team"]
        hg, ag = simulate_match(h, a, strengths, global_avg_home, global_avg_away, rng)

        gf_total[h] += hg; ga_total[h] += ag
        gf_total[a] += ag; ga_total[a] += hg

        if hg > ag:
            points[h] += 3
        elif hg < ag:
            points[a] += 3
        else:
            points[h] += 1; points[a] += 1

    # Construir tabla final (criterio: pts → diff_goles → goles_favor)
    standings = pd.DataFrame({
        "team":    list(points.keys()),
        "points":  [points[t]   for t in points],
        "gd":      [gf_total[t] - ga_total[t] for t in points],
        "gf":      [gf_total[t] for t in points],
    })
    standings = standings.sort_values(["points","gd","gf"], ascending=False)

    return standings.iloc[0]["team"]  # retorna el campeón


# ── MAIN ──────────────────────────────────────────────────────
def main():
    df = pd.read_csv(os.path.join(DATA_DIR, "matches.csv"), parse_dates=["date"])
    leagues = df["league"].unique()

    all_results = {}

    for league in leagues:
        df_league = df[df["league"] == league].copy()
        max_md     = df_league["matchday"].max()
        cutoff_md  = max_md // 2

        df_played  = df_league[df_league["matchday"] <= cutoff_md]
        df_pending = df_league[df_league["matchday"] >  cutoff_md]

        n_pending = len(df_pending)
        print(f"⚙️  {league}: {len(df_played)} jugados | {n_pending} por simular")

        # Calcular fuerzas de cada equipo
        strengths, avg_h, avg_a = compute_team_strengths(df_played)

        # Contar victorias en las simulaciones
        champion_counts = {}
        rng = np.random.default_rng(RANDOM_SEED)

        for sim in range(N_SIMULATIONS):
            champion = simulate_second_half(
                df_played, df_pending, strengths, avg_h, avg_a, rng
            )
            champion_counts[champion] = champion_counts.get(champion, 0) + 1

        # Convertir a probabilidades
        proba = {team: count / N_SIMULATIONS
                 for team, count in sorted(champion_counts.items(),
                                           key=lambda x: -x[1])}

        all_results[league] = proba

        # Mostrar top 5
        print(f"\n  🏆 Top 5 candidatos al título — {league}:")
        for i, (team, prob) in enumerate(list(proba.items())[:5], 1):
            bar = "█" * int(prob * 50)
            print(f"  {i}. {team:<30} {prob*100:5.1f}%  {bar}")
        print()

    # Guardar resultados
    out_path = os.path.join(DATA_DIR, "monte_carlo_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"💾 Resultados Monte Carlo guardados en: {out_path}")
    print(f"   (Basado en {N_SIMULATIONS:,} simulaciones por liga)")

    return all_results

if __name__ == "__main__":
    results = main()
