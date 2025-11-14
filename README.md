
# Predictive Maintenance Model – RandomForest

This model predicts **Engine Condition** using multiple engine sensor parameters.

## Model Information
- **Best Model:** RandomForest
- **Algorithm:** Tuned RandomForest Classifier
- **Training Method:** GridSearchCV + Cross Validation
- **Task Type:** Classification

## Evaluation Metrics
|                  | Best Params                                 |   Accuracy |   Precision |   Recall |   F1-Score |
|:-----------------|:--------------------------------------------|-----------:|------------:|---------:|-----------:|
| RandomForest     | {'max_depth': None, 'n_estimators': 200}    |   0.802502 |    0.815152 | 0.888137 |   0.850081 |
| GradientBoosting | {'learning_rate': 0.1, 'n_estimators': 150} |   0.676383 |    0.701607 | 0.846865 |   0.767423 |
| AdaBoost         | {'learning_rate': 0.5, 'n_estimators': 50}  |   0.666145 |    0.682343 | 0.880244 |   0.768761 |

## Dataset
Dataset used is hosted in the Hugging Face dataset hub:
- https://huggingface.co/datasets/MohammedSohail/engine_maintenance_data

## How to Use

```python
from huggingface_hub import hf_hub_download
import joblib
import pandas as pd

model_path = hf_hub_download(
    repo_id="MohammedSohail/engine_maintenance_model",
    filename="models/best_model.pkl" # Corrected path to match previous upload
)

model = joblib.load(model_path)

# Example prediction (assuming `new_data` is a pandas DataFrame with features)
# new_data = pd.DataFrame([
#     [750, 3.5, 6.0, 2.5, 80.0, 75.0] # Example sensor values
# ], columns=['Engine rpm', 'Lub oil pressure', 'Fuel pressure', 'Coolant pressure', 'lub oil temp', 'Coolant temp'])
# prediction = model.predict(new_data)
# print(f"Predicted Engine Condition: {prediction[0]} (0=Normal, 1=Faulty)")
```
