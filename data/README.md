# Data

Not redistributed in this repository (dataset license terms). The notebook expects raw
CIC-IDS-2018 (and, for the cross-dataset section, CIC-IDS-2017) CSVs.

## CIC-IDS-2018 (primary, d=83 features)

Source: Canadian Institute for Cybersecurity, University of New Brunswick.
https://www.unb.ca/cic/datasets/ids-2018.html

Six protocol strata used in the paper are derived from these CIC-IDS-2018 attack labels
(see `_PROTO_LABELS` in `scripts/02_data_pipeline_cic_ids_2018.py`):

| Stratum | Attack labels |
|---|---|
| http | DoS Hulk, DoS GoldenEye, DoS Slowloris, Infiltration (NMAP/Communication/Dropbox), Web Attack (Brute Force/XSS/SQL) — incl. "- Attempted" variants |
| dns | DDoS-HOIC |
| ssh | SSH-BruteForce |
| ftp | FTP-BruteForce - Attempted |
| tcpother | Botnet Ares (incl. Attempted) |
| udpother | DDoS-LOIC-HTTP, DDoS-LOIC-UDP (incl. Attempted) |

## CIC-IDS-2017 (cross-dataset eval, d=78 features, zero-padded to 83)

Same source institution: https://www.unb.ca/cic/datasets/ids-2017.html

## Expected layout (verified by running `scripts/01_config_imports.py` + `02_*.py`)

The notebook does **not** read from a top-level `data/` folder — it derives paths from
`HADESConfig.base_path` (default `ASOC_Project/`, set in Cell 1):

```
<base_path>/                              # default: ASOC_Project/
└── datasets/
    ├── CIC-IDS-2018/
    │   └── raw/
    │       └── *TrafficForML_CICFlowMeter.csv   # raw CICFlowMeter CSVs, as downloaded
    └── CIC-IDS-2017/
        ├── *.npy                                 # pre-normalised split (Condition A, Cell 10)
        └── MachineLearningCVE/*.csv               # raw CSVs (Condition B, Cell 10)
```

Confirmed by actually running `01_config_imports.py` then `02_data_pipeline_cic_ids_2018.py`
in this environment (no GPU, no data): Cell 1 completes and prints
`data_dir = base_path / "datasets/CIC-IDS-2018"`; Cell 2 then raises a clean, expected
`FileNotFoundError: CSV directory not found: ASOC_Project/datasets/CIC-IDS-2018/raw` —
i.e. it is looking in exactly this location. Either set `HADESConfig.base_path` to wherever
you keep `datasets/`, or place `datasets/` directly under the repo root as `ASOC_Project/`.

Preprocessing (log1p on the 21 heavy-tailed features, QuantileTransform→N(0,1), median
imputation of inf/NaN using train-split statistics only) is implemented in
`scripts/02_data_pipeline_cic_ids_2018.py` and must not be re-derived by hand — it is fit
on the train split only and applied to val/test to avoid leakage (see the R2-3c
feature-leakage audit cell for the corresponding check).
