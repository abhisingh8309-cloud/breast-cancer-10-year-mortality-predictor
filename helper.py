"""
helper.py
---------
Reusable functions for loading the trained pipeline and running predictions.
Keeping this separate from main.py means you can also import these helpers
from a notebook, a Flask API, or a test script later.
"""
 
import joblib
import pandas as pd
 
DEFAULT_PIPELINE_PATH = "log_reg_pipeline.pkl"
 
 
def load_pipeline(path: str = DEFAULT_PIPELINE_PATH):
    """Load a trained sklearn Pipeline saved with joblib.dump()."""
    return joblib.load(path)
 
 
def get_feature_names(pipeline) -> list:
    """
    Pull the expected input feature names/order off the pipeline.
    Looks at each step first (e.g. the StandardScaler), then the
    pipeline itself, since feature_names_in_ is set on whichever
    step was fit first on a DataFrame.
    """
    for _, step in getattr(pipeline, "steps", []):
        if hasattr(step, "feature_names_in_"):
            return list(step.feature_names_in_)
 
    if hasattr(pipeline, "feature_names_in_"):
        return list(pipeline.feature_names_in_)
 
    return []
 
 
def predict_one(pipeline, feature_names: list, values: dict) -> dict:
    """
    Run a single-row prediction.
 
    values: dict of {feature_name: number} for every feature the model expects.
    Returns: {"prediction": 0 or 1, "probability_died": float or None}
    """
    row = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)
 
    prediction = int(pipeline.predict(row)[0])
 
    probability_died = None
    if hasattr(pipeline, "predict_proba"):
        probability_died = float(pipeline.predict_proba(row)[0][1])
 
    return {"prediction": prediction, "probability_died": probability_died}