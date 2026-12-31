# Used Car Price Prediction System

A Flask application that trains price-regression models from the used-car CSV
files in `dataset/`. It provides prediction explanations and uncertainty ranges,
dataset-based car recommendations and comparisons, model diagnostics, and
SQLite-backed prediction history with PDF reports and CSV export.

## Dataset

Place the extracted Kaggle CSV file(s) in the existing `dataset/` folder. The
training script inspects each CSV, selects the most usable file containing a
positive numeric selling-price column, and discovers its input features. A
combined/all-records file is preferred when the usable record counts tie. City
exports should not be concatenated with a combined file because they may repeat
the same listings.

For the dataset used while building this project, the selected file is
`UsedCars_Combined.csv`, with `price` as the target and the available car
attributes discovered directly from its columns. Features such as transmission
or previous-owner count are shown only if they exist in the selected dataset.

The project also includes `dataset/UsedCars_CarDekho_v4.csv`, from Kaggle's
[Vehicle dataset](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)
(dataset version 4, file `car details v4.csv`). Its Make/Model, Price, Year,
Kilometer, Fuel Type, and Location fields are mapped to the project's common
vehicle fields; transmission, ownership, seller, and available technical
specifications are retained. The trainer merges this source with the existing
combined CSV and removes exact duplicate records during cleaning. The source
page identifies the dataset as Open Database License (ODbL) 1.0
([license terms](https://opendatacommons.org/licenses/odbl/1-0/)). If
redistributing the merged database or a derivative, review ODbL attribution and
share-alike requirements.

## Setup

From the project directory (the directory containing `dataset/`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python app.py
```

Open <http://127.0.0.1:5000>. Retrain after replacing or updating the CSV files.
The fitted preprocessing/model pipelines, evaluation metadata, and recommendation
listing snapshot are written to `models/`; the prediction history database is
created in `database/`.

Create a personal account from the login page using your email, username, and
password. Sign in with all three credentials; passwords are stored as hashes in
the local SQLite database. There is no shared demo account.

## Dataset and model handling

- The target is identified from the actual CSV headers; malformed, non-positive,
  and missing target values are excluded.
- The original combined listings are retained and merged with the bundled
  Cardekho source after mapping fields and coercing numeric specifications.
  Records missing a field are imputed within the training pipeline.
- Exact duplicate listings are removed using all non-ID columns, so repeated
  exports with different row IDs do not inflate training or evaluation.
- Empty/index-like columns and constant or empty features are excluded; remaining
  missing values are imputed within the model pipeline.
- Numeric and categorical features are inferred from the selected data.
- Car-model groups are separated between training and the final test partition.
  Five-fold grouped cross-validation is used to tune tree models and select the
  lowest-validation-MAE model without using the final test scores for selection.
- Car age and mileage per year are derived from the source year and distance fields.
  Raw-price and log-price variants of tuned Random Forest and Extra Trees models
  are compared with Linear Regression, Decision Tree, and a median-price baseline.
  Imputation, scaling, and one-hot encoding are fit inside each model pipeline.
- Evaluation reports grouped CV MAE, held-out MAE/RMSE/R², median absolute error,
  MAPE, and the share of predictions within 10% and 20%. Model choice uses grouped
  cross-validation MAE only; the held-out test data is for independent evaluation.
  The dashboard includes actual-vs-predicted values, residual analysis, learning
  curves, train/test performance, and test-set permutation importance by model.
- The displayed price range is calibrated from grouped out-of-fold errors; its
  observed coverage on the final held-out test set is also reported. It is an
  empirical uncertainty range, not a guarantee.
- SHAP feature contributions are calculated for individual predictions and a
  dataset sample. Explanations for log-price models are on the log-price scale,
  not rupees. SHAP charts are explanatory, not causal.
- Recommendations filter the available CSV listings by an optional minimum and
  maximum price (including decimal amounts) and supported preferences, then
  compare each listing's price with a grouped out-of-fold estimate. Best-value
  ranking prioritizes the largest listing-price discount versus the model
  estimate, with newer and lower-mileage listings as tie-breakers. Users can also
  rank by newer year or low mileage, and filter by fuel type where present.
  Recommendations and car comparisons use actual CSV
  records and model predictions; they are based on the dataset snapshot, not live
  marketplace listings. The dataset has no listing dates, so freshness and
  availability cannot be verified.
- `full_model_name`, model, fuel, and other columns are not invented if absent.
- Prediction history supports text/date filters, individual deletion, CSV export,
  and downloadable PDF reports. The existing SQLite database is retained.

## Routes and tests

- `/predict` and `POST /api/predict`: predictions, SHAP explanations, similar
  dataset vehicles, out-of-range input warnings, and report links.
- `/recommendations` and `POST /api/recommendations`: filter and rank dataset
  records within a budget.
- `/compare` and `POST /api/compare`: compare two or three dataset vehicles.
- `/performance` and `/analysis`: model diagnostics and retained-data analysis.
- `/history`, `DELETE /api/history/<id>`, and `GET /api/history/export.csv`:
  SQLite prediction history management.
- `GET /api/history/<id>/report.pdf`: generate a prediction PDF from its saved
  specifications and selected model.

Run automated route, input-validation, model/preprocessing, recommendation,
comparison, PDF, and history tests after training:

```powershell
python -m unittest discover -s tests -v
```

## Project layout

```text
dataset/                 Place source CSV file(s) here
models/                  Trained model pipelines and metadata
templates/               Flask/Jinja pages
static/css/style.css     Responsive interface styles
static/css/enhancements.css Recommendation and evaluation styles
static/js/script.js      Charts and prediction/history interactions
database/                SQLite prediction history
train_model.py           Dataset inspection and training
model_utils.py           Shared feature engineering for training and inference
app.py                   Flask routes and prediction API
tests/                   Automated application tests
```
