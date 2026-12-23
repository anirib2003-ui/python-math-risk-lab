# Python & Math Financial Risk Lab

Laboratoire de 3 projets autonomes dédiés aux **mathématiques appliquées**, au **calcul vectorisé (NumPy)** et à l'**ingestion via API** pour la modélisation des risques financiers et de trésorerie en contexte marocain (MAD).

> **Stack technique** : Python · NumPy · Pandas · Requests · Matplotlib · Git  
> **Choix méthodologique** : aucune dépendance à `scikit-learn` ou `scipy` afin de maîtriser explicitement l'algèbre linéaire, le calcul différentiel et la simulation stochastique « sous le capot ».

---

## Structure du dépôt

```text
python-math-risk-lab/
├── 01_fx_risk_api_pipeline/
│   ├── fx_pipeline.py
│   ├── data/
│   └── outputs/fx_risk_report.png
├── 02_linear_regression_numpy/
│   ├── linear_regression_scratch.py
│   └── outputs/gradient_descent_diagnostics.png
├── 03_monte_carlo_liquidity/
│   ├── monte_carlo_liquidity.py
│   └── outputs/monte_carlo_liquidity.png
├── requirements.txt
└── .gitignore