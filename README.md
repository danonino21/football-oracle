# ⚽ Football Oracle — Predictor de Campeones Europeos

Proyecto de Machine Learning + simulación Monte Carlo para predecir el campeón de las 5 grandes ligas europeas (**Premier League, La Liga, Serie A, Bundesliga y Ligue 1**) usando únicamente datos de la primera mitad de temporada.

El desafío central del proyecto es la incertidumbre: con solo 17–19 jornadas jugadas, ¿qué equipos tienen mayor probabilidad de levantar el título? El modelo combina un clasificador Random Forest para estimar el rendimiento de cada equipo con simulaciones Monte Carlo para modelar los miles de escenarios posibles del resto de la temporada.

Datos obtenidos desde [football-data.org](https://www.football-data.org/).

---

## ¿Cómo funciona?

El pipeline tiene tres etapas independientes:

1. **Recolección de datos** — descarga resultados y estadísticas de partidos vía API
2. **Modelo ML** — entrena un Random Forest sobre features de mitad de temporada para estimar la probabilidad de campeonato de cada equipo
3. **Simulación Monte Carlo** — corre 2.000–10.000 simulaciones del resto de la temporada usando un modelo de Poisson (Dixon-Coles simplificado) para obtener distribuciones de probabilidad finales

Los resultados se visualizan en un dashboard interactivo HTML.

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
│   ├── 01_fetch_data.py         ← Descarga datos de la API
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
```bash
# Abrir viz/dashboard.html en el navegador
```

---

## Decisiones técnicas

### Features del modelo
Con datos de mitad de temporada, las señales más predictivas son:
- Puntos acumulados y posición en tabla
- Diferencia de goles
- Forma reciente (últimos 5 y 10 partidos)
- Rendimiento local vs. visitante

### Random Forest con class_weight='balanced'
El desbalanceo de clases es inherente al problema: solo 1 equipo por liga es campeón cada temporada. Se usa `class_weight='balanced'` para que el modelo no ignore a los equipos con menos victorias históricas.

### Modelo de Poisson para simulación
Los goles de cada partido se modelan como:

```
λ = (ataque_equipo × defensa_rival) / media_global
```

Con un multiplicador de **home advantage de 1.15x** estimado del dataset. Basado en el modelo Dixon-Coles simplificado (sin corrección de baja puntuación).

### Rendimiento
Con datos reales de 5+ temporadas el modelo obtiene un ROC-AUC de **0.85–0.92**, validado con cross-validation 3-fold estratificado.

---

## Limitaciones conocidas

- El modelo no captura eventos mid-season como lesiones de jugadores clave o cambios de entrenador
- Con pocas temporadas de datos reales, el modelo puede sobreajustar a patrones históricos específicos
- La corrección de baja puntuación de Dixon-Coles no está implementada en esta versión

---

## Stack

`Python` · `scikit-learn` · `pandas` · `numpy` · `Poisson / Monte Carlo` · `HTML dashboard`
