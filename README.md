# Mortgage Model Selection Lab

Interactive Streamlit app for choosing between **Logistic Regression**, **Random Forest** and **Gradient Boosting**
for mortgage approval, judged by **expected cost** and not accuracy alone.

Built from Case 3 (cost-benefit analysis of a mortgage classification model). Case logic kept:
70/30 stratified split, standardised inputs, TEST confusion matrices as the cost reference, positive class = approval,
default costs of **$85,000** per false negative and **$255,000** per false positive.

## What you can do
- Choose your device (smartphone or laptop) and get a layout for it.
- Compare Accuracy, Precision, Recall, F1, AUC-ROC, confusion matrices and total cost on the test set.
- See a bootstrap "chance cheapest" so you know whether a ranking is real or noise.
- Change the two costs and the approval threshold (case 0.50, cost-optimal, or custom).
- Tune up to three hyperparameters per model, or press **Find optimal parameters** (5-fold CV on training data only).
- Score one applicant and see the expected cost of approving versus denying.
- Read the data dictionary.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Optional: open `?device=smartphone` or `?device=laptop` to skip the device question.

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository (`app.py`, `core.py`, `loan_ds.csv`, `requirements.txt`, `.streamlit/`).
2. Go to share.streamlit.io, choose **New app**, select the repository and set the main file to `app.py`.
3. Deploy, then share the URL. Open the app once before a talk: free apps sleep after inactivity.

## Notes and limits
- The target is a past approval decision, not observed repayment.
- 506 rows is small; the test set has 152 rows, so costs move a lot with a few errors.
- Gender and marital status are in the data. Some attributes like these cannot be used in real credit decisions.
- Educational use only.
- Dataset adapted from Mazaharul Hasnine Mirza (2023), Loan Data Set, Kaggle.
