# Data dictionary
All observations are simulated. No proprietary site data.

| Column | Meaning | Unit |
|---|---|---|
| campaign | Independent simulated cleaning campaign | integer ID |
| age_day | Days since synthetic campaign starts | day |
| m_hot, m_cold | Measured mass flow, hot/cold | kg/s |
| th_in, tc_in, th_out, tc_out | Measured inlet/outlet temperatures | °C |
| solids_proxy | Dimensionless synthetic deposition driver; assumed observable | 1 |
| rf_true | Simulated resistance (evaluation only) | m² K/W |
| q_true_w | Ideal heat duty (evaluation only) | W |
| u_true | Ideal effective U (evaluation only) | W/m² K |
| fault_injected | Artificial temperature sensor fault flag (evaluation only) | bool |
| q_hot_w, q_cold_w | Hot/cold energy balance duty estimates | W |
| q_reconciled_w | Arithmetic average of two duty estimates | W |
| closure | Relative discrepancy in duty measurements | fraction |
| lmtd_k | Countercurrent logarithmic mean driving force | K |
| u_obs, u_clean | Inferred effective and assumed clean U | W/m² K |
| rf_raw, rf_obs | Raw effective resistance and nonnegative accepted estimate | m² K/W |
| valid | Physics and quality flag | bool |
| rate_7d | Trailing median of seven-day resistance growth | m² K/(W day) |
| target_rf_14d | Estimated resistance 14 days later | m² K/W |
| target_true_14d | Ground truth 14 days later (evaluation only) | m² K/W |
| Persistence, Trend baseline, ML, Hybrid | 14-day forecasts in independent test | m² K/W |
| pred_lo, pred_hi | Empirical selected-model prediction band | m² K/W |
| clean_day | Day of one possible cleaning; 90 is no clean | day |
| cost_cop | Total hypothetical 90-day operating cost as defined in README | COP |

The forecast model uses only current/past sensor-derived features. Target columns must not be fed back as features. Missing values in diagnostic/target columns are intentional and indicate rejected/incomplete records.
