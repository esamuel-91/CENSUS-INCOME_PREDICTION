# Census Income Prediction — Flask App with Docker & CI/CD

An end-to-end machine learning web application that predicts whether a person's annual income exceeds **$50K** from census attributes such as age, education, occupation, and hours worked per week. The project includes a modular training pipeline, a **Flask** prediction app, automated tests run through **Tox**, a **Docker** image, and a **GitHub Actions CI/CD pipeline** that tests the app and publishes the Docker image to DockerHub. Experiments and artifacts are tracked with **MLflow**.

## Problem Statement

Given demographic and employment attributes from census data, predict whether an individual's income is **>50K** or **<=50K** USD per year. This is a binary classification problem on the classic Census Income (Adult) dataset.

## Dataset & Features

The training data (`notebook/data/census_income.csv`) contains census records. The model uses these input features:

| Feature | Type | Description |
|---|---|---|
| `age` | Numerical | Age of the person |
| `workclass` | Categorical | Type of employment (e.g. Private, Self-emp-not-inc) |
| `education` | Categorical | Highest education level achieved |
| `marital-status` | Categorical | Marital status |
| `occupation` | Categorical | Job type (e.g. Prof-specialty, Craft-repair) |
| `relationship` | Categorical | Relationship status |
| `race` | Categorical | Racial background |
| `sex` | Categorical | Gender |
| `capital-gain` | Numerical | Income from investments |
| `capital-loss` | Numerical | Losses from investments |
| `hours-per-week` | Numerical | Hours worked per week |
| `income` | Target | `>50K` or `<=50K` |

Columns `fnlwgt`, `education-num`, and `native-country` are dropped during transformation (sampling weight, redundant with `education`, and high-cardinality respectively).

## ML Pipeline

```
Census CSV ──► Data Ingestion ──► Data Transformation ──► Model Trainer ──► Best Model (model.pkl)
                    │                      │                      │
               dedupe + split        impute / one-hot /      3 classifiers compared
               70:30 train/test      standard scale          by test accuracy
                                                                   │
Flask App ◄── Prediction Pipeline ◄── preprocessor.pkl ◄───────────┘
```

### 1. Data ingestion (`src/components/data_ingestion.py`)
Loads the census dataset, cleans placeholder values in `workclass`, `occupation`, and `income`, removes duplicates, and splits the data into train/test sets (**70:30**, `random_state=42`) saved under `artifacts/`.

### 2. Data transformation (`src/components/data_transformation.py`)
Builds a scikit-learn `ColumnTransformer`:
- **Numerical** → median imputation → `StandardScaler`
- **Categorical** → most-frequent imputation → `OneHotEncoder`
- **Target** (`income`) → `LabelEncoder`

The fitted preprocessor is saved to `artifacts/preprocessor.pkl` so inference uses exactly the same transformation as training.

### 3. Model trainer (`src/components/model_trainer.py`)
Trains and compares three classifiers:

| Model | Configuration |
|---|---|
| Logistic Regression | `C=0.4`, L2 penalty, saga solver, max_iter=200 |
| Decision Tree | Entropy criterion, max depth 20, sqrt max features |
| Random Forest | 200 trees, entropy criterion, max depth 50 |

The best model by **test accuracy** is selected automatically and saved to `artifacts/model.pkl`, with scores and artifacts logged to MLflow.

### 4. Prediction pipeline (`src/pipeline/prediction_pipeline.py`)
Loads the saved preprocessor and model, transforms the user's form input, and returns the prediction, which the Flask app renders as `>50K` or `<=50K`.

## Web Application

| Route | Method | Description |
|---|---|---|
| `/` | GET | Home page |
| `/predict` | GET | Prediction form |
| `/predict` | POST | Runs the prediction pipeline and shows the result |

## Project Structure

```
CENSUS-INCOME_PREDICTION/
├── .github/workflows/
│   └── cicd.yml               # GitHub Actions: Tox tests → Docker build & push
├── artifacts/                 # raw/train/test data, model.pkl, preprocessor.pkl
├── notebook/
│   ├── EDA.ipynb              # Exploratory data analysis
│   ├── model_training.ipynb   # Model experimentation
│   └── data/                  # census_income.csv
├── src/
│   ├── components/            # data_ingestion, data_transformation, model_trainer
│   ├── pipeline/              # training_pipeline, prediction_pipeline
│   ├── exception.py           # Custom exception handling
│   └── utils.py               # Model evaluation & object persistence helpers
├── templates/                 # index.html, form.html, result.html
├── tests/
│   └── test_app.py            # Pytest suite for the web app
├── app.py                     # Flask application
├── Dockerfile                 # Docker image definition
├── tox.ini                    # Tox test environments
├── setup.py                   # Package setup
└── requirements.txt
```

## Testing with Tox

Tests are managed with [Tox](https://tox.wiki/), which creates an isolated environment, installs the test dependencies, and runs the Pytest suite:

```bash
pip install tox
tox
```

The suite (`tests/test_app.py`) covers the home page, the prediction form, a successful end-to-end prediction, and invalid-input handling. The same Tox run is executed in CI on every push and pull request.

## CI/CD Pipeline

GitHub Actions (`.github/workflows/cicd.yml`) runs on every push and pull request to `master`:

1. **Test** — checks out the code, sets up Python 3.11, installs Tox, and runs the full test suite in an isolated Tox environment.
2. **Deploy image** — on pushes to `master` only, after tests pass: builds the Docker image and pushes it to DockerHub as `<username>/census-income-prediction:latest`.

DockerHub credentials are supplied through GitHub Actions secrets (`DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`).

## Getting Started

### Prerequisites

- Python 3.11
- pip (or Docker)

### Run locally

```bash
git clone https://github.com/esamuel-91/CENSUS-INCOME_PREDICTION.git
cd CENSUS-INCOME_PREDICTION
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5001 and use the prediction form.

### Retrain the model

```bash
python src/pipeline/training_pipeline.py
```

### Run with Docker

```bash
docker build -t census-income-prediction .
docker run -p 5000:5000 census-income-prediction
```

Then open http://localhost:5000. The image installs only the runtime dependencies and serves the app with Gunicorn.

## Tech Stack

- **ML:** scikit-learn (Logistic Regression, Decision Tree, Random Forest), Pandas, NumPy
- **Web:** Flask, Jinja2 templates, Gunicorn
- **MLOps / DevOps:** MLflow, Docker, GitHub Actions CI/CD, DockerHub
- **Testing:** Tox, Pytest
- **EDA:** Matplotlib, Seaborn, Jupyter

## Roadmap

- [ ] Hyperparameter tuning and class-imbalance handling (e.g. class weights / SMOTE)
- [ ] Publish final model metrics (accuracy, precision, recall, F1, ROC-AUC)
- [ ] Add a JSON prediction API alongside the web form
- [ ] Deploy the published Docker image to a cloud host

## Author

**Egglisten Samuel** — Machine Learning Engineer / Data Scientist, Delhi NCR, India.

## License

This project is licensed under the [MIT License](LICENSE).
