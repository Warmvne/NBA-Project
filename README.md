# NBA Load Management — Injury Risk ML Model

> **Goal**: predict which NBA players are at risk of a significant game-count drop the following season, enabling smarter, data-driven load management decisions.

---

## Background

"Load management" — resting star players to preserve their long-term health — is now standard NBA practice, but current decisions rely heavily on intuition and blanket policies. This project builds a machine-learning pipeline that quantifies **individual injury risk** from historical workload and performance data, then translates that risk into concrete rest/play recommendations.

---

## Datasets

| Source | Description | Key Tables / Files |
|--------|-------------|-------------------|
| [NBA Players Stats](https://www.kaggle.com/datasets/drgilermo/nba-players-stats) | Per-season stats 1950–2017 (Basketball-Reference) | `Players.csv`, `Seasons_Stats.csv` |
| [Basketball SQLite DB](https://www.kaggle.com/datasets/wyattowalsh/basketball) | Comprehensive game-level NBA database | `game`, `player`, `common_player_info`, … |

Both are downloaded automatically via `kagglehub` when you run the notebook.

---

## Project Structure

```
NBA-Project/
├── LOAD_MANAGEMENT_NBA.ipynb   # Main notebook (all analysis + ML)
└── README.md
```

---

## Notebook Outline

### Data Exploration
| Section | Content |
|---------|---------|
| I — NBA Player Stats | Load `Players.csv`, inspect demographics, handle nulls |
| II — NBA Database | Connect to SQLite, explore `team` / `player` tables |
| Seasons_Stats | Load per-season advanced stats, clean traded-player duplicates |

### ML Pipeline
| Section | Content |
|---------|---------|
| III — Feature Engineering | Per-game rates (MPG, PPG, RPG, APG), workload lags, career-load proxy, position encoding |
| IV — Target Variable | Proxy injury label: played ≥55 games but dropped ≥15 games the next season |
| V — Model Training | Temporal train/test split (pre-2010 train, 2010+ test); Logistic Regression, Random Forest, Gradient Boosting; ROC-AUC comparison; feature importances |
| VI — Recommendations | Risk-score every player, assign Low / Medium / High tier, output actionable recommendations |

---

## Features Used

| Feature | Description |
|---------|-------------|
| `Age` | Player age at season start |
| `G`, `GP_pct` | Games played, as a fraction of 82 |
| `MPG`, `GS_pct` | Minutes per game; share of starts |
| `PPG`, `RPG`, `APG` | Scoring / rebounding / assist rates |
| `USG%`, `PER`, `WS`, `BPM` | Advanced load/efficiency metrics |
| `G_prev`, `MPG_prev`, `PPG_prev` | Previous-season workload (lag) |
| `MP_career`, `seasons_played` | Accumulated career mileage |
| `Pos_enc` | Ordinal position (PG=0 → C=4) |

---

## Target Variable

```
injury_next = 1  if  G ≥ 55  AND  G_next < G − 15
```

This proxy captures the most common observable signal for injury/forced rest: a high-workload season followed by a meaningful game-count crash.

---

## Risk Tiers & Recommendations

| Tier | Risk Score | Recommended Action |
|------|------------|--------------------|
| **High** | ≥ 0.55 | REST — cap MPG, sit back-to-backs |
| **Medium** | 0.35 – 0.55 | MONITOR — cap at 32 MPG, weekly review |
| **Low** | < 0.35 | PLAY — normal workload |

---

## How to Run

### Option 1 — Google Colab (recommended)
Click the badge at the top of the notebook. Datasets are fetched automatically.

### Option 2 — Local

**Requirements**
```
python >= 3.9
pandas numpy matplotlib seaborn scikit-learn kagglehub
```

**Install**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn kagglehub
```

**Kaggle credentials** — place your `kaggle.json` token at `~/.kaggle/kaggle.json` (or set `KAGGLE_USERNAME` / `KAGGLE_KEY` environment variables) before running.

**Run**
```bash
jupyter notebook LOAD_MANAGEMENT_NBA.ipynb
```

---

## Key Results

- **Best model**: Gradient Boosting (typically AUC ≈ 0.72–0.76 on 2010+ seasons)
- **Top predictive features**: `Age`, `seasons_played`, `MPG`, `G_prev`, `MP_career`
- The model correctly flags the well-known pattern: older players logging heavy minutes after a high-usage prior season are the highest-risk group

---

## Limitations & Next Steps

- **Proxy label** — real injury data (game-logs with injury tags) would improve label quality
- **Modern era gap** — `Seasons_Stats.csv` ends at 2017; plugging in the SQLite `game` table would extend coverage to present
- **Back-to-back density** — scheduling features (days of rest, travel) are strong predictors not yet included
- **Position-specific models** — centres and point guards have different injury profiles; stratified models could help
