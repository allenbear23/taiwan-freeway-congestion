# Variant Search Report

Candidate variants (feature/model/data) to improve Taiwan freeway congestion prediction.

Total candidates: 47

| # | Name | Type | Description | Expected impact | Impl. cost | Data availability | Rationale |
|---|---|---|---|---|---|---|---|
| 1 | CWA typhoon proximity features | data | Fetch CWA typhoon alerts/paths and compute distance-to-typhoon-center and days-to-landfall for Taiwan. | high | med | needs fetch | Typhoon proximity is a dominant exogenous shock to freeway demand; CWA provides historical typhoon data. |
| 2 | Taiwan Tourism Bureau daily visitors | data | Daily visitor counts for major attractions (e.g., Yilan, Hualien) as demand proxy for holiday travel. | med | high | manual | Tourism demand proxies leisure traffic on N5; no machine-readable daily file yet (monthly only). |
| 3 | School calendar / vacation breaks | data | Encode semester start/end, winter/summer break, exam weeks as binary/counts. | med | med | manual | School breaks shift family travel timing; currently only coarse holiday topology is used. |
| 4 | CPC weekly fuel price | data | Weekly retail gasoline/diesel price level and week-over-week change. | low | low | available | Fuel cost affects discretionary long-distance trips; CPC open-data JSON is keyless. |
| 5 | Election dates | data | Binary flags for national/local election days and adjacent weekends. | low | low | available | Elections create one-off travel surges; dates are public and easy to encode. |
| 6 | Concert/sports/mega events | data | Event calendar with venue, expected attendance, distance to corridor. | med | high | manual | Mega events (concerts, marathons) create localized demand spikes; no structured national file exists. |
| 7 | Air quality (AQI) D-1 | data | Daily AQI and PM2.5 at stations along corridors, lagged 1 day. | low | med | available | Poor air quality may suppress/re-route trips; MOENV API provides hourly history. |
| 8 | HSR/TRA capacity & ridership | data | High-speed rail / TRA holiday extra trains and load factors as competing-mode proxy. | med | high | manual | Mode substitution strongly affects freeway demand; only monthly aggregates are public. |
| 9 | VD (vehicle detector) hourly data | data | Hourly volume/speed from Freeway Bureau VD for N2 and additional corridors. | high | high | manual | Enables N2 corridor and finer spatial coverage; requires separate VD feed not in TDCS. |
| 10 | TDCS M06A OD matrix | data | Origin-destination trip counts by gantry pair for OD-based features. | high | med | needs fetch | M06A is currently disabled (m06a-days=0); OD structure captures trip purpose better than corridor aggregates. |
| 11 | Road work / construction schedule | data | Planned lane closures, work zones, and their date/time ranges. | med | high | manual | Construction reduces capacity and creates bottlenecks; schedules are PDF announcements. |
| 12 | Toll rate & free-toll policy | data | Effective toll rates, free-toll windows, and N3 discount eligibility. | low | low | available | Already partially used via policy file; finer rate tiers could help. |
| 13 | Truck ban hours | data | Heavy-vehicle restriction windows during holidays (e.g., N5 truck ban). | med | low | available | Truck bans free capacity and alter mixed-flow composition; rules are published. |
| 14 | Weather forecast (not reanalysis) | data | Forward-looking forecast precip/temp/wind instead of ERA5 reanalysis D-1. | med | med | needs fetch | Decisions are made on forecasts; CWA forecast API provides 3-day ahead. |
| 15 | Traffic accident data | data | Daily accident counts/locations on corridors as shock features. | med | med | available | Accidents cause non-recurrent congestion; police open-data provides incident logs. |
| 16 | Corridor x slot x holiday interactions | feature | Interaction terms between corridor_id, time_slot, and holiday/event flags. | med | low | available | Captures corridor-specific diurnal-holiday patterns; top gain features are corridor/slot driven. |
| 17 | Granular target encoding | feature | Target encoding with keys (corridor, slot, event, weekday, month) and leave-one-out. | med | low | available | More granular keys than current HISTORY_LEVELS may capture niche patterns. |
| 18 | Fourier seasonality features | feature | Sin/cos terms for annual (day-of-year) and weekly cycles at multiple harmonics. | med | low | available | Smooths sparse holiday samples and captures annual seasonality beyond slot_sin. |
| 19 | Holiday countdown features | feature | Days since last holiday and days to next holiday, plus bridge-day flags. | med | low | available | Anticipation/relief effects around holidays are strong in current top features. |
| 20 | Lagged weather (D-2/D-3/week) | feature | Extend weather lags to 2-7 days and prior-weekend cumulative precipitation. | med | low | available | Weather persistence and antecedent soil moisture affect travel decisions. |
| 21 | Weather forecast features | feature | Use CWA 3-day forecast precip/temp as ex-ante predictors (beyond ERA5 D-1). | med | med | needs fetch | Forecast better matches traveler information than reanalysis. |
| 22 | Moon phase | feature | Lunar phase (new/full/quarter) and illumination fraction. | low | low | available | Lunar already computed; moon phase may proxy night-driving/leisure demand. |
| 23 | Sunrise/sunset glare | feature | Solar elevation/azimuth at slot time; low-angle glare hours. | low | low | available | Glare affects speed and crash risk; computable from lat/lon/date/time. |
| 24 | School break indicator | feature | Binary is_school_break plus days-to-break-start/end. | med | med | manual | School calendars shift family travel; bridges gap between holidays. |
| 25 | Payday features | feature | Days since/to payday (e.g., 5th/25th) and month-end salary effects. | low | low | available | Payday affects discretionary travel; calendar already encodes some. |
| 26 | Bridge days (adjusted workdays) | feature | Flags for adjusted workdays/holidays (makeup Saturdays). | med | low | available | Makeup workdays create unusual traffic; calendar file has notes. |
| 27 | Typhoon proximity features | feature | Distance to nearest typhoon, max wind, rainfall forecast during event window. | high | med | needs fetch | Directly modulates holiday-period demand and safety. |
| 28 | Event magnitude features | feature | Expected attendance, distance to corridor, duration for mega events. | med | high | manual | Quantifies event impact beyond binary flags. |
| 29 | XGBoost classifier | model | Train XGBoost (multi:softprob) with current feature set for comparison/blending. | med | low | available | XGBoost often matches LightGBM; provides diversity for ensembles. |
| 30 | CatBoost classifier | model | CatBoost with native categorical handling for corridor/event IDs. | med | low | available | CatBoost handles categoricals and may improve tail recall. |
| 31 | LightGBM alt objectives | model | LightGBM with multiclassova, ordinal, and focal-loss objectives. | high | low | available | Objective choice directly targets severe-class recall and calibration. |
| 32 | Two-stage severe classifier | model | Stage-1 binary severe vs non-severe, stage-2 level among non-severe. | high | med | available | Directly optimizes the severe recall metric where current model is weak (0.65). |
| 33 | Per-corridor models | model | Train separate models per corridor instead of one pooled model. | med | low | available | N1_SB severe recall is only 0.25; corridor-specific models may fix tail. |
| 34 | Stacking / blending | model | Blend LightGBM + XGBoost + CatBoost with learned weights. | med | med | available | Ensemble diversity can lift Macro F1 and reduce variance. |
| 35 | Quantile regression (monotonic) | model | Quantile regression for travel-time MAE with monotonic constraints on key features. | med | med | available | Improves P50/P90 interval quality and enforces physical monotonicity. |
| 36 | Conformal prediction sets (classification) | model | Conformal sets for congestion level with coverage guarantee. | med | med | available | Extends conformal from regression to classification for operational alerts. |
| 37 | Time-series cross-validation | model | Replace single split with rolling time-series CV for robust tuning. | low | low | available | Reduces overfit to specific holiday years; improves generalization. |
| 38 | Sample weighting by recency | model | Weight training samples by recency (exponential decay toward test period). | med | low | available | Traffic patterns drift; recent holidays are more representative. |
| 39 | Feature selection (SHAP/permutation) | model | Prune features via SHAP/permutation importance to reduce noise (V2 has 119). | med | low | available | V2 has 119 features; pruning may recover F1 lost to noise. |
| 40 | Hyperparameter tuning (Optuna) | model | Bayesian optimization over LightGBM/XGBoost params beyond 20 random trials. | med | med | available | Current tuning is 20 random trials; Optuna can find better configs. |
| 41 | Ordinal regression | model | Ordinal regression for congestion levels respecting level order. | med | med | available | Levels are ordered; ordinal loss may improve adjacent-level errors. |
| 42 | More corridors (N1_NB, N3, N5 full) | data | Add N1_NB, N3, and full N5 range to training/targets. | high | med | needs fetch | More corridors improve generalization and sample size; TDCS covers N1/N3/N5. |
| 43 | Non-holiday weekdays as control | data | Include regular (non-holiday) weekdays to learn baseline traffic. | med | low | available | Current data is holiday-heavy; controls improve level calibration. |
| 44 | 5-minute resolution panel | data | Use 5-min instead of 15-min aggregation for finer targets. | med | high | available | Higher temporal resolution; section_5m.parquet already exists. |
| 45 | Section-level targets | data | Predict per-section congestion instead of corridor aggregate. | high | med | available | section_15m.parquet exists; spatial targets capture bottlenecks. |
| 46 | Travel time instead of speed | data | Use travel_time_min as target instead of speed_kmh level. | med | low | available | Travel time is user-centric; already present in panel. |
| 47 | Volume-to-capacity ratio | data | Compute V/C using segment capacity estimates as target/feature. | med | med | available | V/C is standard congestion measure; capacity needs calibration. |
