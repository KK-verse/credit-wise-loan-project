# CreditWise — Loan Approval Prediction

A Streamlit application built around the preprocessing and three classifiers in the existing `loan.ipynb` project. It provides a loan application form, per-model predictions with probability scores, a performance dashboard, and a project/methodology page.

## Important model note

The supplied repository contains `loan.ipynb` and `loan_approval_data.csv`, but no saved model or preprocessing artifacts. The notebook fits estimators in memory and does not serialize them. This app therefore recreates the notebook's fitted models at startup from the supplied CSV and caches them for the running Streamlit process. It uses the same mean/mode imputers, label and one-hot encoders, 80/20 split (`random_state=42`), `StandardScaler`, KNN (`n_neighbors=5`), default Logistic Regression, and default Gaussian Naive Bayes. It does not insert placeholder predictions or scores.

No metrics are hard-coded. On startup the app fits the models from the active CSV and calculates the holdout scores, confusion matrices, ROC curves, and AUC. With the same notebook and dataset contents, the recorded metrics should reproduce. The local app package includes the attached CSV under `data/`. The GitHub branch does not include another copy of that dataset; it falls back to the existing root CSV, which has a different Git blob hash, so deployed scores may differ from the attached notebook's recorded scores.

### Dataset caveats preserved from the notebook

- The attached CSV has 1,000 rows and 50 missing values in each column. No row is completely blank. Among the 950 rows with observed approval labels, 652 are `No` and 298 are `Yes`. The deployed branch currently reads the existing GitHub CSV, whose contents differ from this attached copy.
- The notebook imputes the 50 missing `Loan_Approved` labels with the most frequent value, `No`, before splitting. The displayed evaluation therefore includes 50 labels that were not present in the source data. The dashboard preserves this behavior to match the notebook, and explains the limitation.
- The notebook creates `DTI_Ratio_sq` and `Credit_Score_sq` after assigning the feature matrix used by the training/evaluation cells. Those two columns do not enter the fitted estimators. The app follows the matrix actually passed to those cells so the displayed scores and live inference use matching inputs.
- The probability values are classifier outputs and have not been calibrated.

## Run locally

Use Python 3.10 or newer. From this project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

On macOS/Linux, activate the environment with `source .venv/bin/activate`.

## Add the app to the existing GitHub repository

Keep the original notebook and root-level CSV unchanged. Add `app.py`, `loan_app/`, `requirements.txt`, and `README.md` alongside them. The local output package includes the attached CSV under `data/`; the GitHub branch deployment uses the repository's already-published root CSV because the branch does not contain a second copy.

```bash
git add app.py loan_app requirements.txt README.md
git commit -m "Add CreditWise Streamlit loan approval app"
git push origin main
```

## Deploy on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io/) and connect the GitHub account that can access `KK-verse/credit-wise-loan-project`.
2. Choose **Create app**, select the `credit-wise-loan-project` repository, the branch containing these files, and `app.py` as the main file path.
3. Select Python 3.11 or a supported version compatible with the requirements, then deploy. The app reads the existing root `loan_approval_data.csv` in the GitHub branch.
4. Wait for dependency installation and the first model fit. Later reruns reuse Streamlit's in-process model cache; a fresh process rebuilds the same models from the CSV.
5. To publish later changes, push them to the selected branch; Community Cloud rebuilds the app from that commit.

Streamlit's official guides: [deploy an app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app) · [app dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## Project structure

```text
app.py
requirements.txt
README.md
data/
  loan_approval_data.csv  # attached copy included in the local output package
loan_app/
  __init__.py
  modeling.py
```


