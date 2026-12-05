# CreditWise — Loan Approval Prediction

A Streamlit demo built around the existing loan approval notebook and CSV.

**Live app:** [Open CreditWise](https://credit-wise-loan-project-qt2lj7b5l9p9awlhomhm4n.streamlit.app/)  
**Source branch:** [KK-verse/credit-wise-loan-project · codex/loan-approval-streamlit](https://github.com/KK-verse/credit-wise-loan-project/tree/codex/loan-approval-streamlit)

## What’s in the app

- **Overview:** project summary, dataset counts, and approval-label chart.
- **Loan application:** 18-field form that predicts with KNN, Logistic Regression, or Gaussian Naive Bayes.
- **Model performance:** accuracy, precision, recall, F1, confusion matrices, ROC curves, and AUC.
- **About project:** dataset, EDA, preprocessing, evaluation method, and limitations.

Predicted probabilities are not calibrated. Results are for education and demonstration; they are not bank decisions or credit recommendations.

## Models and holdout results

The notebook uses an 80/20 train/test split with random_state=42. These metrics match its recorded output. The app calculates ROC AUC from the models’ probabilities on the same holdout split.

| Model | Accuracy | Precision | Recall | F1-score | ROC AUC |
|---|---:|---:|---:|---:|---:|
| K-Nearest Neighbors (5 neighbors) | 0.760 | 0.627 | 0.525 | 0.571 | 0.777 |
| Logistic Regression | 0.865 | 0.783 | 0.770 | 0.777 | 0.908 |
| Gaussian Naive Bayes | 0.865 | 0.804 | 0.738 | 0.769 | 0.934 |

Confusion matrices use actual labels as rows and predictions as columns in [No, Yes] order:

| Model | Matrix |
|---|---|
| KNN | [[120, 19], [29, 32]] |
| Logistic Regression | [[126, 13], [14, 47]] |
| Naive Bayes | [[128, 11], [16, 45]] |

## How the app uses the notebook

The notebook did not save estimator or preprocessing artifacts. The app recreates the fitted workflow at startup and caches it for the running process. It keeps the notebook’s mean/mode imputation, label and one-hot encoding, feature order, scaling, split, and classifier settings:

1. Fill numeric values with the mean and categorical values with the most frequent value.
2. Label encode Education_Level; one-hot encode the notebook’s categorical fields.
3. Split 80/20 using random_state=42.
4. Fit StandardScaler on the training split and transform both splits.
5. Fit KNN (n_neighbors=5), default Logistic Regression, and default Gaussian Naive Bayes.

The notebook imputes its 50 missing Loan_Approved labels as No before splitting. The resulting holdout scores therefore include labels that were not observed in the source CSV. The notebook also creates squared DTI and credit-score columns after defining the feature matrix used for training; those columns do not enter the reported models. The app preserves these behaviors for comparison with the notebook.

## Run locally

Use Python 3.10 or newer. From the project directory:

**Windows PowerShell**

~~~powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
~~~

**macOS/Linux**

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
~~~

## Deploy with Streamlit Community Cloud

The app is deployed from the codex/loan-approval-streamlit branch, with app.py as the main file. To create or redeploy it, sign in to [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app**, then select:

- Repository: KK-verse/credit-wise-loan-project
- Branch: codex/loan-approval-streamlit
- Main file path: app.py

The branch uses the repository’s existing root-level loan_approval_data.csv. The standalone output package also includes the attached CSV under data/; the app checks that folder first and falls back to the root CSV.

See Streamlit’s official guides for [deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app) and [dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## Project structure

~~~text
app.py
requirements.txt
README.md
loan_app/
  __init__.py
  modeling.py
loan_approval_data.csv  # existing dataset in the GitHub repository
data/
  loan_approval_data.csv  # attached copy included in the standalone output package
~~~

