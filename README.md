Machine Learning Final Project


## Streamlit dashboard

The dashboard explains the project in four pages: **Upload & Predict**, **CNN Models**, **MLP Model**, and **Project Overview**.

1. Run `ImagePreprocessing.ipynb` once. It creates `data/project_train.npz` and `data/project_test.npz`.
2. Train and save the three models (weights go to `dashboard/models/`; the committed copies are the ones the app uses, so only re-run this if you retrain):

   ```bash
   python dashboard/train_models.py
   ```

3. Start the app from the repo root:

   ```bash
   pip install -r dashboard/requirements.txt
   streamlit run dashboard/app.py
   ```

The charts and test scores come from the notebook's saved outputs (`dashboard/data/notebook_results.json`), so the dashboard works without the dataset. Only the upload page needs the saved weights.
