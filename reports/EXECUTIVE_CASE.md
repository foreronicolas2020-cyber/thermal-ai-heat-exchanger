# Thermal AI 01 | Executive technical case

**Status: working synthetic proof of concept. No field validation.**

## Business question
When should a heat exchanger be cleaned to balance lost heat recovery and maintenance costs?

## Test design
4,500 synthetic daily snapshots, 30 independent campaigns. 20 training campaigns (2,491 usable samples), 5 validation (614), 5 test (620). The model is selected using validation error only. A 5% energy closure filter flagged all 49 deliberately injected large outlet-sensor errors in this simulation; this is not a fault-detection sensitivity estimate for real sensors.

## Test outcomes
| Forecast method | MAE in 10^-6 m² K/W | R² |
|---|---:|---:|
| Persistence | 151.90 | 0.87756 |
| Causal trend | 26.18 | 0.99510 |
| ML only | 22.69 | 0.99643 |
| Hybrid | 21.24 | 0.99688 |

The hybrid reduces held-out MAE by 18.9% compared with trend and 6.4% compared with ML alone. Empirical validation radius: 50.09 micro-Rf; held-out coverage 94.5%. A small synthetic set with recurring deposition mechanisms cannot establish generalization to real plants.

## Economic demonstration
On synthetic campaign 25, day 75: Rf = 0.0011834 m² K/W; 14-day forecast = 0.0013713 m² K/W. Using 180 COP/kWh-th delivered replacement heat, 20 operating hours/day, 2.5M COP cleaning cost, 2M COP all-inclusive outage and fixed current conditions:
- Best simulated option: day 2 from now.
- Modeled 90-day cost: 74.28M COP.
- Modeled cost without cleaning: 160.44M COP.
- Modeled difference: 86.16M COP.

These large numbers follow from the chosen 80 m² exchanger, operating duty, synthetic fouling trajectory and hypothetical tariff. They are NOT an estimate for any specific plant, a quote or achieved savings. The optimizer asks whether one intervention is favorable under the stated counterfactual and omits fixed costs common to both alternatives.

## Acceptance criteria for a future pilot (proposed)
1. Close normalized energy balances on steady operating windows within instrument uncertainty.
2. Establish a clean U reference and evaluate drift across loads and campaigns.
3. Beat persistence and trend baselines on time-ordered field holdout by a pre-agreed MAE margin.
4. Assess false alerts, prediction coverage, pressure drop and utility availability.
5. Demonstrate prospective, normalized benefit versus baseline; review cleaning feasibility and costs with operations/maintenance.
6. Operate advisory-only until formally reviewed; do not alter control or interlocks.

## First commercial deliverable
A diagnostic report for one exchanger, cleaned data, calculation trace, degradation chart and scenario planner. Offer a limited-scope pilot before adding automated ingestion and monitoring.
