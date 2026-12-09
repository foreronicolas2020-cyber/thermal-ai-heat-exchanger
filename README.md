# Thermal AI 01 — Hybrid heat exchanger intelligence

**Engineering portfolio · Demonstration prototype · Synthetic data only**

A countercurrent liquid-liquid heat exchanger digital-model prototype predicts fouling 14 days ahead and evaluates when to clean over a 90-day planning horizon. Built for a future industrial process-intelligence consultancy. It is not a deployed plant digital twin, safety system, or guaranteed savings estimate.


## Results at a glance

[Open the notebook in Google Colab](https://colab.research.google.com/github/foreronicolas2020-cyber/thermal-ai-heat-exchanger/blob/main/Thermal_AI_01.ipynb) · [Executive case](reports/EXECUTIVE_CASE.md) · [Model metrics](data/model_metrics.csv) · [Offline dashboard source](dashboard.html)

| Model | Held-out MAE (10^-6 m² K/W) | R² |
|---|---:|---:|
| Persistence | 151.90 | 0.8776 |
| Causal trend | 26.18 | 0.9951 |
| ML only | 22.69 | 0.9964 |
| **Hybrid** | **21.24** | **0.9969** |

The hybrid reduces error by 18.9% versus causal trend on this synthetic test. Eight local automated engineering checks passed. The illustrative economic scenario chooses cleaning on day 2, with a modeled cost difference of COP 86.16M over 90 days; this is not realized savings. The data is entirely synthetic.

## Reproduce
```bash
python -m pip install -r requirements.txt
python src/thermal_ai.py data
python -m unittest discover -s tests -v
```
Open `dashboard.html` in a modern browser (offline). The standalone Colab notebook reproduces the experiments without importing this repository. Python model is executed offline; dashboard scenario analysis uses its selected example forecast rate, not a live ML retraining service.

## Engineering approach
Countercurrent exchanger, steady single-phase liquid flow, constant Cp = 4180 J/(kg K), heat losses ignored, 80 m² common area, clean U reference 700 W/(m² K). All are illustrative design assumptions, not site data. The clean U changes with flow via a synthetic power-law calibration; estimate it from real clean campaigns for deployment. Qh = mh Cp(Thi-Tho); Qc = mc Cp(Tco-Tci). Both positive as heat transfers hot to cold. Reconcile average Q only when closure discrepancy is <=5%, both duty estimates positive and terminal driving forces positive. U = Q/(A LMTD); Rf = 1/U - 1/Uclean. Rf is a lumped effective resistance on a single area basis, not a measured deposit thickness. Small noise-induced negative Rf is bounded at zero while retaining the raw estimate. Larger invalid readings are flagged, never silently imputed.

The simulated plant uses countercurrent epsilon-NTU and an illustrative, monotonic deposition law dependent on temperature, flow and a dimensionless solids proxy. Independent campaign factors and sensor perturbations create variability. Data: 30 independent 150-day campaigns; 1 snapshot/day. None originate from a real plant.

## ML
Forecast observed Rf 14 days in the future. Compare persistence, physical-state trend extrapolation, gradient-boosted trees and a hybrid (trend baseline + learned residual). Every feature is available on prediction day: observed Rf, causal past 7-day growth estimate (trailing median), age, flows, inlet temperatures, solids proxy. No future values, injected-fault flag or simulation truth are features. Train campaigns 0–19; validate 20–24; test 25–29. Model selection and empirical error-radius calibration use only validation. Metrics on held-out campaigns: observed target and separate synthetic truth MAE. The error band is empirical, not a guaranteed confidence interval; serial dependence and small validation group count limit calibration.

## Economic decision support
Evaluate day 0 through 89 plus no cleaning with fixed current flows and temperatures, forecast average fouling growth extrapolated linearly, one full-day outage and reset to residual Rf = 0.00004 m² K/W. Calculate replacement heat relative to clean duty: max(0,Qclean-Qfouled) × operating hours × tariff; W converted to kW. Assumed delivered replacement heat tariff 180 COP/kWh-th, 20 h/day, cleaning expenditure 2.5M COP, cleaning-day all-inclusive opportunity cost 2M COP. On cleaning day only these costs apply; no duplicate utility charge. No discounting (short planning horizon). No cleaning is a candidate, and optimization returns the lowest modeled total cost. No extra cleanings, hydraulic pressure drop, product quality, capacity constraints, uncertainty in cost, or execution safety are modeled. Extend for repeated campaigns, actual outage windows, changing operating conditions and thermal/hydraulic constraints before any plant use.

## Files

The raw and processed CSV datasets, cleaning scenarios and PNG plot are regenerated locally by the Python pipeline and `python build_deliverables.py`; the benchmark metrics, report, data dictionary and summary are committed. The notebook includes the self-contained model and text results; rerun it to regenerate charts.

- data/synthetic_campaigns.csv: raw synthetic observations plus simulation ground truth
- data/diagnostics.csv: calculated duty, closure, U, effective Rf, quality flags, causal features and forecast targets
- data/model_metrics.csv: model comparison, micro-Rf units (10⁻⁶ m² K/W)
- data/heldout_predictions.csv: independent test campaign predictions
- data/cleaning_scenarios.csv: cost per hypothetical clean day
- data/summary.json: reproducible run
- src/thermal_ai.py: model and pipeline
- tests/test_thermal.py: unit tests
- reports/: summary and plots
- dashboard.html: offline scenario comparison
- Thermal_AI_01.ipynb: self-contained bilingual engineering notebook

## Industrial pilot checklist
Obtain site approval and tagged historical flow, temperature and pressure drop measurements; verify units and calibration; get exchanger geometry, clean baseline and historical clean events; assess heat-loss and phase-change validity; evaluate temporal and cross-asset transfer; calibrate economics with utility costs and outage constraints; verify recommendations with process, operations and maintenance engineers; run advisory-only shadow mode; compare with normalized baselines. Never bypass existing alarms, interlocks, or approved cleaning procedures.

Industry inspiration: [Hexxcell](https://www.hexxcell.com/) (hybrid thermal twins); [AspenTech hybrid models](https://www.aspentech.com/en/solutions/aspen-hybrid-models). Independent educational implementation; not affiliated.
