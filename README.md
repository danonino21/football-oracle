# ⚽ Football Oracle — Predictor de Campeones

Proyecto de ML + Monte Carlo para predecir el campeón de las 5 grandes ligas
europeas usando datos de `football-data.org`.

---

## Estructura del proyecto

```
football_predictor/
├── data/
│   ├── matches.csv              ← Dataset de partidos (generado por script 1)
│   ├── matches.json             ← Mismo dataset en JSON
│   ├── features.csv             ← Features calculadas para el modelo ML
│   ├── predictions.csv          ← Predicciones del modelo por equipo
│   └── monte_carlo_results.json ← Resultados de las simulaciones
├── models/
│   ├── champion_model.pkl       ← Modelo Random Forest entrenado
│   └── model_meta.json          ← Metadatos (columnas de features)
├── scripts/
│   ├── 01_fetch_data.py         ← Descarga datos de la API (o genera sintéticos)
│   ├── 02_ml_model.py           ← Entrena el modelo de ML
│   └── 03_monte_carlo.py        ← Simulación de Monte Carlo
└── viz/
    └── dashboard.html           ← Dashboard interactivo
```

---

## Cómo ejecutar

### 1. Instalar dependencias
```bash
pip install requests pandas numpy scikit-learn matplotlib seaborn joblib
```

### 2. Ejecutar los scripts en orden
```bash
python scripts/01_fetch_data.py    # Descarga datos → data/matches.csv
python scripts/02_ml_model.py      # Entrena modelo → models/champion_model.pkl
python scripts/03_monte_carlo.py   # Simula → data/monte_carlo_results.json
```

### 3. Ver el dashboard
http://localhost:5000

---

## Supuestos del modelo

### Datos
- **Temporada**: 2023/24
- **Bundesliga**: 34 jornadas (18 equipos); resto: 38 jornadas (20 equipos)

### Modelo ML (Script 2)
- "Mitad de temporada" = primeras 19 jornadas (o 17 para la Bundesliga)
- Features: puntos, diferencia de goles, forma últimos 5/10 partidos, posición, etc.
- Algoritmo: Random Forest con `class_weight='balanced'` (maneja el desbalanceo
  natural: solo 1 campeón por liga)
- Validación: Cross-validation 3-fold estratificado (ROC-AUC ~0.99 con datos sintéticos;
  con datos reales de 5+ temporadas se espera ~0.85–0.92)

### Monte Carlo (Script 3)
- **N = 2.000 simulaciones** por liga (10.000 en la versión completa)
- Modelo de Poisson para goles: λ = (ataque_equipo × defensa_rival) / media_global
- **Home advantage**: multiplicador de 1.15x para el equipo local
  (estimado de la distribución de goles en el dataset)
- Basado en el modelo de **Dixon-Coles simplificado** (sin corrección de baja puntuación)
- Desempate en tabla: puntos → diferencia de goles → goles a favor

---




