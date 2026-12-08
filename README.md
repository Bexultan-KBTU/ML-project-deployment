# Adult Income Classifier

An interactive Streamlit demo for the Week 3 Adult income classifier. Enter one
profile to see the predicted class (`<=50K` or `>50K`), the probability of
`>50K`, the notebook's 0.5 decision threshold, and a local SHAP waterfall
explanation. The explanation is calculated on the selected features actually
passed to XGBoost by the saved pipeline.

The app loads `best_model_week3.joblib` at startup. It does not download the
training data or train a replacement model. Keep the model artifact beside
`app.py`. The input form omits `education` because the notebook's fitted
preprocessor drops it; `education-num` is used.

## Run locally (Windows PowerShell)

Use Python 3.11 and the pinned dependencies, especially scikit-learn 1.9.1,
which matches the model artifact's serialization metadata:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## Publish on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `README.md`, and
   `best_model_week3.joblib` to a GitHub repository. The model artifact must be
   available to the app at the repository root.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with
   GitHub and choose **Create app**.
3. Select the repository and branch, set the main file to `app.py`, and choose
   Python 3.11 in the advanced settings. Deploy the app.
4. Open the generated URL in a private/incognito browser window to confirm the
   app is accessible without an end-user login. Add that URL here when it is
   available:

   **Public app URL:** `[Add the deployed Streamlit URL here]`

The hosted app receives input values on the Streamlit server for inference and
SHAP calculation. The app code does not write those values to files or databases
or forward them to third-party inference APIs.

## Report Section 9 and demo fallback

Section 9 can describe the public interactive app as accepting Adult profile
inputs, displaying the predicted income class and `>50K` probability at a 0.5
threshold, and explaining the same prediction locally with SHAP. Include the
public URL above after deployment; do not claim it is live before then.

If the hosted app is unavailable during the presentation, run the same app
locally with the included artifact. If the local environment is also
unavailable, use the notebook for a live pipeline/SHAP demonstration or show a
recording made from an actual run; do not invent prediction or SHAP results.

## Limitations and privacy

This educational model may use `sex` and `race` and may reproduce biases in the
Adult training data. It must not be used to make important decisions about
people. Locally, inputs are processed on the local machine; on Community Cloud,
they are transmitted to the hosted app for processing. The app does not
intentionally persist them or call external inference services.
