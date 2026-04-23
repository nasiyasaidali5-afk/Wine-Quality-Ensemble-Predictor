# Ensemble Learning Techniques Project

## Project Files
- `Ensemble_Learning_Techniques.ipynb`: Notebook with dataset preparation, model training, evaluation, and model serialization.
- `streamlit_app.py`: Streamlit front-end that loads the saved Random Forest model.
- `wine_quality.csv`: Wine dataset used for training and prediction.
- `random_forest_model.joblib`: Saved Random Forest model.
- `scaler_pipeline.joblib`: Saved preprocessing scaler pipeline.
- `Theory_Document.md`: Theory write-up on ensemble learning techniques.
- `Presentation_Outline.md`: Slide outline for the presentation.
- `requirements.txt`: Python dependencies for the project.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit app:
   ```bash
   streamlit run streamlit_app.py
   ```
3. Open the displayed local URL in your browser.

## Notes
- The app uses a trained Random Forest model to predict wine classes from chemical properties.
- Use the notebook to inspect model comparisons, evaluation metrics, and saved model logic.
