"""
=============================================================
 SCRIPT: DESCARGA DE DATOS — football-data.org API
=============================================================
Obtiene todos los partidos de las 5 grandes ligas europeas
y los guarda en un CSV/JSON para uso offline.
=============================================================
"""

import requests
import pandas as pd
import json
import time
import os
import random
from datetime import datetime, timedelta

# ── CONFIGURACIÓN ────────────────────────────────────────────
API_KEY     = "9ac77133bce04470b00c333fda2c10cb"   # Regístrate gratis en football-data.org
BASE_URL    = "https://api.football-data.org/v4"
SEASON      = 2023
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "data")

# Las 5 grandes ligas con su código interno de football-data.org
LEAGUES = {
    "Premier League":   "PL",   # Inglaterra
    "La Liga":          "PD",   # España
    "Bundesliga":       "BL1",  # Alemania
    "Serie A":          "SA",   # Italia
    "Ligue 1":          "FL1",  # Francia
}

# ── FUNCIÓN: LLAMADA A LA API ─────────────────────────────────
def fetch_matches(league_code: str, season: int) -> list[dict]:
    """Descarga todos los partidos de una liga/temporada."""
    url     = f"{BASE_URL}/competitions/{league_code}/matches"
    headers = {"X-Auth-Token": API_KEY}
    params  = {"season": season}

    response = requests.get(url, headers=headers, params=params, timeout=10)

    if response.status_code == 200:
        return response.json().get("matches", [])
    elif response.status_code == 429:
        print("  ⚠️  Rate limit alcanzado, esperando 60s...")
        time.sleep(60)
        return fetch_matches(league_code, season)  # reintenta
    else:
        print(f"  ✗ Error {response.status_code}: {response.text[:200]}")
        return []

# ── FUNCIÓN: PARSEAR PARTIDO ──────────────────────────────────
def parse_match(match: dict, league_name: str) -> dict:
    """Extrae los campos relevantes de un partido crudo de la API."""
    score    = match.get("score", {})
    full     = score.get("fullTime", {})
    half     = score.get("halfTime", {})

    home_goals = full.get("home")
    away_goals = full.get("away")

    # Resultado: H (home win), D (draw), A (away win)
    if home_goals is not None and away_goals is not None:
        if home_goals > away_goals:
            result = "H"
        elif home_goals < away_goals:
            result = "A"
        else:
            result = "D"
    else:
        result = None

    return {
        "match_id":       match.get("id"),
        "league":         league_name,
        "season":         SEASON,
        "matchday":       match.get("matchday"),
        "date":           match.get("utcDate", "")[:10],  # solo YYYY-MM-DD
        "status":         match.get("status"),
        "home_team":      match["homeTeam"]["name"],
        "away_team":      match["awayTeam"]["name"],
        "home_goals":     home_goals,
        "away_goals":     away_goals,
        "home_goals_ht":  half.get("home"),   # goles al descanso
        "away_goals_ht":  half.get("away"),
        "result":         result,              # H / D / A
        "winner":         score.get("winner"), # HOME_TEAM / DRAW / AWAY_TEAM
    }


# ── MAIN ──────────────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_matches = []

    use_real_api = API_KEY != "TU_API_KEY_AQUI"

    if use_real_api:
        print("🔑 Usando API real de football-data.org\n")
        for league_name, code in LEAGUES.items():
            print(f"📥 Descargando {league_name} ({code})...")
            matches_raw = fetch_matches(code, SEASON)
            parsed      = [parse_match(m, league_name) for m in matches_raw]
            all_matches.extend(parsed)
            print(f"   ✓ {len(parsed)} partidos obtenidos")
            time.sleep(7)  # respeta el rate limit (10 req/min)
    else:
        print("⚠️  Sin API key, genera una API key en https://www.football-data.org/client/register\n")
        exit()

    # Convertir a DataFrame
    df = pd.DataFrame(all_matches)
    df = df[df["status"] == "FINISHED"].copy()  # solo partidos jugados
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["league", "date"]).reset_index(drop=True)

    print(f"\n✅ Total de partidos: {len(df)}")
    print(df.groupby("league")["match_id"].count().rename("partidos"))

    # Guardar CSV
    csv_path = os.path.join(OUTPUT_DIR, "matches.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n💾 CSV guardado en: {csv_path}")

    # Guardar JSON
    json_path = os.path.join(OUTPUT_DIR, "matches.json")
    df["date"] = df["date"].astype(str)  # JSON no maneja datetime
    df.to_json(json_path, orient="records", indent=2, force_ascii=False)
    print(f"💾 JSON guardado en: {json_path}")

    return df

if __name__ == "__main__":
    df = main()
    print("\n📋 Primeras filas del dataset:")
    print(df.head(5).to_string())
