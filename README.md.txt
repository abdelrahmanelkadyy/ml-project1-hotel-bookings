# GTC ML Project 1 - Hotel Bookings (Data Cleaning & Preprocessing)

## Project objective
Prepare the `hotel_bookings.csv` dataset for a machine learning model that predicts booking cancellations. This notebook focuses on cleaning and preprocessing (no model training).

## Cleaning steps summary
1. Loaded data with `pandas` and explored `.info()` and `.describe()`.
2. Visualized missingness with `missingno`.
3. Imputed missing values:
   - `company`, `agent` → filled with `0`
   - `country` → filled with most frequent country (mode)
   - `children` → filled with median
4. Dropped exact duplicate rows.
5. Detected outliers for `adr` and `lead_time` using boxplots and z-scores. 
   - Capped extreme `adr` values at **1000** to avoid skewing models.
6. Converted `reservation_status_date` to datetime.
7. Engineered features:
   - `total_guests = adults + children + babies`
   - `total_nights = stays_in_weekend_nights + stays_in_week_nights`
   - `is_family` flag (1 if children or babies present)
8. Encoded categories:
   - One-hot encoding for low-cardinality columns (`meal`, `market_segment`, `distribution_channel`)
   - Frequency encoding for `country` (created `country_freq`)
9. Removed leakage by dropping `reservation_status` and `reservation_status_date`.
10. Split dataset: train (80%) / test (20%) with `random_state=42`.

## Challenges faced
- Some columns have sparse/missing data (e.g., `company`, `agent`) — chosen to fill with 0 since missing indicates no associated entity.
- A few extreme ADR values required capping to prevent undue influence in downstream models.
- Balancing preserving information vs. avoiding data leakage (dropped reservation status columns).

## Final dataset size
- Original shape: (use notebook cell to print `df.shape` before/after cleaning)
- Final cleaned dataset shape: `(rows, columns)` — this is printed in the notebook (see `Final shape:`).

## Files in this repo
- `hotel_bookings.ipynb` — Colab notebook with step-by-step cleaning and visualizations.
- `hotel_bookings.csv` — original dataset uploaded as required.
- `hotel_bookings_cleaned.csv` — cleaned dataset (optional, included if saved).
