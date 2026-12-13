# Data Mining for Movie Preferences, Audience Segmentation, and Viewing Trends

Course project for DSAI 422: Data Mining (Fall 2026), using the [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) dataset: 1,000,209 ratings from 6,040 users on a catalogue of 3,883 movies.

The goal is to understand audience preferences from rating behaviour in ways that could help a streaming platform recommend and promote movies, while taking privacy and bias into account.

## Project status

| Part | Notebook | Topic | Status |
|---|---|---|---|
| 1 | `notebooks/01_EDA.ipynb` | Exploratory data analysis | Complete |
| 2 | `notebooks/02_Preprocessing.ipynb` | Cleaning, integration, features, splits | Complete |
| 3 | `notebooks/03_Association_Mining.ipynb` | Movies and genres liked together | Complete |
| 4 | `notebooks/04_Classification.ipynb` | Age group prediction | Complete |
| 5 | `notebooks/05_Clustering.ipynb` | Audience segments | Complete |
| 6 | `notebooks/06_Outlier_Detection.ipynb` | Unusual rating profiles | Complete |
| 7 | `notebooks/07_Time_Series.ipynb` | Rating activity over time and forecasting | Complete |

`src/utils.py` is a placeholder. Run the notebooks as described below, or all of them with `python run_all.py`.

## How it works

```text
data/raw/ml-1m/          original files (you download these)
        |
        |-- Part 1: EDA ----------------> results/{figures,tables}/eda/
        |
        `-- Part 2: Preprocessing ------> results/{figures,tables}/preprocessing/
                    |
                    v
            data/processed/             baskets, user profiles, splits
                    |
                    |-- Part 3: Association mining --> results/{figures,tables}/association/
                    |-- Part 4: Classification ------> results/{figures,tables}/classification/
                    |-- Part 5: Clustering ----------> results/{figures,tables}/clustering/
                    |       |
                    |       `-- Part 6: Outlier detection --> results/{figures,tables}/outliers/
                    `-- Part 7: Time series ---------> results/{figures,tables}/time_series/
```

### Part 1: Exploratory data analysis
Checks data quality and describes ratings, genres, users and activity over time, including cosine and Jaccard similarity.

### Part 2: Preprocessing
Joins the three source files, validates keys, investigates outliers, encodes genres, and builds user profiles from full histories and from each user's first 5, 10 and 20 ratings. It creates a stratified 60/20/20 split at user level (seed 42) and exports everything to `data/processed/`.

### Part 3: Association rule mining
Each user is one transaction. Items are movies rated 4 or higher, or genres that make up at least 10% of the user's liked movies. Apriori and FP-Growth (from `mlxtend`) and an ECLAT implementation written in the notebook are run on the same baskets. The notebook compares their itemsets and runtimes, identifies closed and maximal itemsets, evaluates rules by support, confidence and lift, and tests sensitivity to the thresholds.

### Part 4: Age group classification
Predicts one of seven age groups from a new user's first ratings. A majority baseline, Decision Tree, Naive Bayes, KNN and Logistic Regression are compared using pipelines fitted on training folds only and stratified 5-fold cross-validation, followed by a final evaluation on held-out test users. Age, gender, occupation, ZIP code and UserID are never predictors. Gender is used only to compare performance between groups.

### Part 5: Audience segments (clustering)
Groups users by rating behaviour and genre shares using K-Means, hierarchical clustering (Ward), DBSCAN and a grid-based method. It checks whether the data has a cluster structure, chooses parameters with the elbow, silhouette and k-distance plots, tests stability with bootstrap resampling, and describes each segment. Its cluster labels are saved for Part 6.

### Part 6: Outlier detection (unusual rating profiles)
Flags unusual users with five methods: IQR fences, Local Outlier Factor, PCA reconstruction error, DBSCAN noise and a One-Class SVM. There are no labels for fake or erroneous accounts, so the notebook compares which users each method flags, checks representative cases, and tests sensitivity and stability. Users flagged by at least three methods go on a review list.

### Part 7: Time series (rating activity)
Analyses weekly rating counts (trend, variation, stationarity) and forecasts them with a naive baseline, a 4-week moving average, simple exponential smoothing, a damped Holt trend and ARIMA. Weeks are split by date (60/20/20). The model is chosen on the validation weeks and evaluated once on the test weeks using RMSE and MAE.

## Main results

### Association mining

| Baskets | Minimum support | Frequent itemsets | Rules at 60% confidence |
|---|---|---|---|
| Movies | 15% | 434 | 323 |
| Genres | 35% | 79 | 539 |

All three algorithms return identical itemsets and support counts. Strong movie rules include *Aliens ⇒ Alien* (lift 2.70) and *GoodFellas ⇒ Pulp Fiction* (lift 2.43). Some high-confidence genre rules have lift below 1 because the consequent is already very common.

### Age group classification (test set)

| Model | Macro-F1 | Balanced accuracy | Accuracy |
|---|---|---|---|
| Majority baseline | 0.074 | 0.143 | 0.347 |
| Decision Tree | 0.190 | 0.189 | 0.264 |
| KNN | 0.204 | 0.201 | 0.309 |
| Naive Bayes | 0.260 | 0.280 | 0.310 |
| **Logistic Regression** (selected) | **0.275** | 0.262 | 0.382 |

Logistic Regression on the first 20 ratings was selected by cross-validated macro-F1. The signal is weak: the model is much better than the baseline but wrong for most users, and finds only 11% of under-18 users. It must not be used for age verification or parental controls.

### Audience segments

| Method | Clusters | Silhouette | Stability |
|---|---|---|---|
| **K-Means** (selected, k = 6) | 6 | 0.138 | bootstrap ARI 0.96 |
| Hierarchical (Ward, cut at 6) | 6 | 0.089 | ARI 0.44 against K-Means |
| DBSCAN | 1 (1.1% noise) | - | 23 of 24 settings give at most 1 cluster |
| Grid-based | 1 (8.5% noise) | - | 20 of 20 settings give at most 1 cluster |

The six K-Means segments are Heavy, broad-taste raters (23%), Recent-drama viewers (20%), Action and sci-fi fans (16%), Classic-film enthusiasts (15%), Critical, variable raters (14%) and Comedy and family viewers (11%). The density-based methods find a single dense group, so the segments are useful groupings rather than clearly separated clusters.

### Outlier detection

| Method | Users flagged | Share |
|---|---|---|
| Statistical (IQR) | 284 | 4.7% |
| Proximity (LOF, top 2%) | 121 | 2.0% |
| Reconstruction (PCA, top 2%) | 121 | 2.0% |
| Clustering (DBSCAN noise) | 68 | 1.1% |
| Classification (One-Class SVM) | 143 | 2.4% |

66 users are flagged by at least three methods and form the review list. Typical cases are users who give almost only 1-star ratings or who rate one niche genre (such as Film-Noir or War) almost exclusively. Without labels, these are users to check, not confirmed problems.

### Rating activity forecasting (test weeks, one week ahead)

| Model | RMSE | MAE | RMSE vs naive |
|---|---|---|---|
| Naive baseline | 261 | 208 | - |
| **4-week moving average** (selected) | 197 | 148 | 24.5% lower |
| Damped Holt trend | 221 | 168 | 15.3% lower |
| Simple exponential smoothing | 222 | 169 | 14.9% lower |
| ARIMA(0,1,1) | 222 | 170 | 14.8% lower |

90.5% of all ratings were made in 2000, after which activity falls to a few hundred ratings a week. The moving average was chosen on the validation weeks and beats the naive baseline on the test weeks, but a typical miss is still about 40% of a week's activity.

## How to run

### Requirements
- Python 3.12 (the version used to produce Parts 3 and 4)
- Git

### 1. Clone and install

```bash
git clone https://github.com/ZainMayoof/Movie-Lense.git
cd Movie-Lense

python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Part 1 expects a Jupyter kernel named "movielens"
python -m ipykernel install --user --name movielens --display-name "MovieLens (.venv)"
```

### 2. Add the data
The dataset is not included because its license does not allow redistribution. Download `ml-1m.zip` from [GroupLens](https://grouplens.org/datasets/movielens/1m/), unzip it, and place the files like this:

```text
data/raw/ml-1m/
├── movies.dat
├── ratings.dat
├── users.dat
└── README
```

### 3. Run the notebooks
Run them in order. Part 2 must run before Parts 3 to 7, and Part 5 must run before Part 6.

Interactively:

```bash
jupyter notebook
```

Or from the command line:

```bash
for nb in 01_EDA 02_Preprocessing 03_Association_Mining 04_Classification \
          05_Clustering 06_Outlier_Detection 07_Time_Series; do
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1500 "notebooks/$nb.ipynb"
done
```

`python run_all.py` runs the same loop.

Parts 3 to 6 take a few minutes each on a recent laptop. Running the notebooks overwrites the saved outputs, figures and tables.

### Reproducibility
Random steps use seed 42 and package versions are pinned in `requirements.txt`. Runtimes differ between machines, and small numerical or image differences can appear across platforms.

## Repository structure

```text
Movie-Lense/
├── notebooks/          one notebook per project part
├── results/
│   ├── figures/        saved plots, grouped by part
│   └── tables/         saved CSV tables, grouped by part
├── report/             project report
├── src/                shared code (placeholder)
├── data/               raw and processed data (not tracked by Git)
├── requirements.txt
└── run_all.py          runs all seven notebooks in order
```

## Ethics and limitations
- The users are active MovieLens members who joined in 2000, mostly male (about 72%) and most often aged 25–34, so results may not apply to other audiences.
- Ratings are voluntary and do not record everything a user watched.
- ZIP codes are removed from the integrated dataset, and results are reported in aggregate.
- Inferring a person's age can be unwanted profiling. Any use should be optional, transparent and correctable by the user.

## Team
- Hana Wahban (F2300076)
- Zain Mayoof (A01095)
- Hamza Alkhaldi (F2300066)
- Marwa Hesham (F2400061)

## Dataset license and citation
MovieLens 1M is provided by GroupLens Research for research use. It may not be redistributed or used commercially without permission, and its use does not imply endorsement by the University of Minnesota or GroupLens. See the `README` shipped with the dataset.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5, 4, Article 19. https://doi.org/10.1145/2827872
