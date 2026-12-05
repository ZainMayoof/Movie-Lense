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
| 5 | `notebooks/05_Clustering.ipynb` | Audience segments | Not yet implemented |
| 6 | `notebooks/06_Outlier_Detection.ipynb` | Unusual rating profiles | Not yet implemented |
| 7 | `notebooks/07_Time_Series.ipynb` | Rating activity over time and forecasting | Not yet implemented |

`run_all.py` and `src/utils.py` are placeholders. Run the notebooks as described below.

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
                    `-- Part 4: Classification ------> results/{figures,tables}/classification/
```

### Part 1: Exploratory data analysis
Checks data quality and describes ratings, genres, users and activity over time, including cosine and Jaccard similarity.

### Part 2: Preprocessing
Joins the three source files, validates keys, investigates outliers, encodes genres, and builds user profiles from full histories and from each user's first 5, 10 and 20 ratings. It creates a stratified 60/20/20 split at user level (seed 42) and exports everything to `data/processed/`.

### Part 3: Association rule mining
Each user is one transaction. Items are movies rated 4 or higher, or genres that make up at least 10% of the user's liked movies. Apriori and FP-Growth (from `mlxtend`) and an ECLAT implementation written in the notebook are run on the same baskets. The notebook compares their itemsets and runtimes, identifies closed and maximal itemsets, evaluates rules by support, confidence and lift, and tests sensitivity to the thresholds.

### Part 4: Age group classification
Predicts one of seven age groups from a new user's first ratings. A majority baseline, Decision Tree, Naive Bayes, KNN and Logistic Regression are compared using pipelines fitted on training folds only and stratified 5-fold cross-validation, followed by a final evaluation on held-out test users. Age, gender, occupation, ZIP code and UserID are never predictors. Gender is used only to compare performance between groups.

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
Run them in order. Part 2 must run before Parts 3 and 4.

Interactively:

```bash
jupyter notebook
```

Or from the command line:

```bash
for nb in 01_EDA 02_Preprocessing 03_Association_Mining 04_Classification; do
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1500 "notebooks/$nb.ipynb"
done
```

Parts 3 and 4 take a few minutes each on a recent laptop. Running the notebooks overwrites the saved outputs, figures and tables.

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
└── run_all.py          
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
