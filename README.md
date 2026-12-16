# House Price Estimation from Online Real Estate Listings

Capstone project of the course Introduction to Data Science (IT4142E), Hanoi University of Science and Technology, Group 3.

The project estimates the **asking price** of detached houses in Ho Chi Minh City (boundaries from 01/07/2025) from 19,273 listings of two websites, Nhà Tốt and Alonhadat, collected in October to December 2026.

| | Question | Answer |
|---|---|---|
| RQ1 | Which attributes are associated with the asking price? | For the price per m², location is clearly first. For the total price, size and location: in the final model, shuffling the land attributes or the location attributes raises the MAPE by 47 points each |
| RQ2 | Do area-level price features improve the estimate? | Supported in part: lower error in cross-validation, not on the Holdout Test (MdAPE) |
| RQ3 | Do geographic features improve it further? | Not enough evidence: small and unstable changes |

## Results

Final model: LightGBM with 36 features, trained on ln(price). MdAPE (median absolute percentage error) is the primary metric; MAE and RMSE are in billion VND.

| Model | Evaluation | MdAPE | MAPE | MAE | RMSE | R² |
|---|---|---|---|---|---|---|
| Median price of the training data | Holdout Test | 38.95 % | 69.74 % | 4.73 | 15.98 | −0.03 |
| Final model | Development, mean of 5 folds | 12.64 % | 19.40 % | 2.08 | 13.39 | 0.48 |
| **Final model** | **Holdout Test (3,829 listings)** | **12.11 %** | **18.40 %** | **1.82** | **9.66** | **0.62** |

On the Holdout Test, 43.7 % of the estimates are within 10 % of the asking price, 69.0 % within 20 % and 94.6 % within 50 %.

![Models, feature sets and searches](phase10_modeling/figures/fig_10_1_model_comparison.png)

**Two uses of the Holdout Test.** It was opened first for the best model of a small grid search (MdAPE 12.80 %). A wider random search on Development then gave a better model, which was evaluated on the same Test data. The final model has the lower MdAPE (12.11 % against 12.80 %) and MAPE, but a higher RMSE on the Test (9.66 against 8.45). Each setting was fixed before its evaluation, but the second result is not the result of an untouched test set. Both are in `phase10_modeling/tables/holdout_results.csv`.

## Pipeline

Run the programs from this folder, in this order. Each one reads the saved output of the previous ones (folder `out/`) and writes its tables and figures next to the code.

| Phase | Program | Result |
|---|---|---|
| Collection | `src/collect/crawl_nhatot.py`, `append_new_nhatot.py`, `crawl_alonhadat.py` | raw listings |
| 1 Cleaning | `02_clean_raw/clean_nhatot.py`, then `clean_alonhadat.py`, `price_text.py` | 18,385 and 888 clean listings; reasons for removal; check of the price against the text |
| 2 Source EDA | `phase2_source_eda/eda_source.py` | comparison of the two sources |
| 3 Integration | `phase3_integration/integrate.py` | one table with official address names and estimated house groups |
| 4 Splitting | `phase4_splitting/split.py` | Development (15,444) and Holdout Test (3,829), split by house group; `compare_splits.py` compares two methods |
| 5 EDA | `phase5_eda/eda.ipynb` | analysis of Development |
| 6 Preprocessing | no program | decision: missing values and outliers stay as they are |
| 7 Features | `phase7_feature_engineering/osm_map.py`, `build_features.py`, `check_area_prices.py` | estimated floor area, street coordinates, checks of the area-level prices |
| 8 Encoding | `phase8_encoding/check.py` | checks of the data types for the three libraries (`prepare.py`) |
| 9 Selection | `phase9_feature_selection/select_features.py` | permutation importance; the feature sets are in `final_features.py` |
| 10 Modeling | `phase10_modeling/`: `grid_search.py`, `random_search.py`, `compare.py` | tuning and comparison of LightGBM, XGBoost and CatBoost |
| | `importance.py`, `errors.py` | feature importance and error analysis of the final model |
| | `final_model.py first\|final rehearse\|train\|test`, `holdout.py` | training on all Development listings and Holdout Test |
| | `inference.py` | use of the saved model on new listings |
| Demo | `demo/app.py` | Streamlit form for one listing (see below) |

The three feature sets are nested: **Baseline** (28), **+ area-level price features** (32), **+ geographic features** (36). Area-level prices are target encodings with empirical Bayes smoothing; they are learned from the training part of each fold only, out-of-fold for the training listings. All folds are divided by estimated house group.

## Installation

```
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The notebook runs from its own folder: `cd phase5_eda && jupyter nbconvert --to notebook --execute --inplace eda.ipynb`. Phase 7 needs the map extract [vietnam-250101.osm.pbf](https://download.geofabrik.de/asia/vietnam-250101.osm.pbf) in `phase7_feature_engineering/out/`. The searches and the importance train many models; we ran them on a server with 40 cores. All other programs run on a laptop.

## Demo

```
.venv/bin/pip install -r demo/requirements.txt
.venv/bin/streamlit run demo/app.py
```

The user gives the address, the house type, the land area and, if known, some other facts, and pastes the title and the description of the listing. The program reads the remaining attributes from the text with the rules of Phase 1, calculates the area-level and street features and shows the estimated asking price. Only the ward (since July 2025), the house type and the land area are required; what is not stated stays missing. The model also uses the district before July 2025: the program finds it from the ward with the official conversion table and asks only for the 17 of 167 wards that join parts of several districts. The coordinates of the website are not asked, so these two features are always missing in the demo. For 1,000 Development listings this changed the estimate by +1.7 % in the median (middle half: −1.1 % to +4.5 %).

The demo needs two files that are not in this repository: `phase10_modeling/out/final_model/model.pkl` and `phase7_feature_engineering/out/osm_map.pkl`. It does not need the other libraries of `requirements.txt` (XGBoost, CatBoost, ...).

## What is not in this repository

- **Raw listings and all tables with listing texts** (folders `out/`). The texts were written by private persons. [01_raw_data/README.md](01_raw_data/README.md) gives the expected files with their checksums.
- **The trained model**, because it holds price levels of single streets and is larger than 100 MB. `final_model.py final train` makes it again.

The tables in this repository are aggregates. In the tables by ward and street, prices are left out where an area has fewer than five listings. `split_assignment.csv` and `ward_text_evidence.csv` hold listing numbers but no descriptions, prices or contacts.

## Limits

- Asking prices, not sale prices; listings of about two months.
- More than 95 % of the listings come from Nhà Tốt, so the results describe mainly that website.
- House groups are estimated; two listings of the same house that were not recognised can be in different sets.
- The same five folds were used to compare features, settings and models, so the cross-validation error of the chosen model can be a little too low.
- Cleaning and the comparison of the sources came before the split and used all listings; no rule uses the price to judge another attribute.

Map data: © OpenStreetMap contributors (ODbL). Administrative units: National Statistics Office of Vietnam and Resolution 1685/NQ-UBTVQH15.
