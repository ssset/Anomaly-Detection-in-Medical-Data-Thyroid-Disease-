import joblib
import numpy as np
import pandas as pd
from utils.exceptions import MissingPatientFeatures
from utils.utils import feature_engeneering, get_svdd_scores

BINARY_DATA = [
    'on thyroxine', 'query on thyroxine', 'on antithyroid medication', 'sick', 'pregnant', 
    'thyroid surgery', 'I131 treatment', 'query hypothyroid','query hyperthyroid', 'lithium', 
    'goitre', 'tumor', 'hypopituitary', 'psych', 'TSH measured', 'T3 measured', 'TT4 measured', 
    'T4U measured', 'FTI measured'
]


class ThyroidDetector:
    def __init__(self, model_path: str = 'models/thyroid_detector.pkl'):
        self.artifact = joblib.load(model_path)
        self.device = 'cpu'

    def predict_single(self, input_dict: dict) -> dict:
        try:
            df_input = pd.DataFrame([input_dict])

            for col in BINARY_DATA:
                if col not in df_input.columns:
                    df_input[col] = 0

            df_fe = feature_engeneering(
                df=df_input, qt=self.artifact['qt'],
                train_median=self.artifact['med'], train_mad=self.artifact['mad'],
                tsh_quantile=self.artifact['tsh_q'],
                fti_quantile=self.artifact['fti_q'],
                tt4_quantile=self.artifact['tt4_q'],
            )

            df_fe = df_fe[self.artifact['features_order']]
            
            X_scaled = self.artifact['scaler'].transform(df_fe)

            s_svdd = get_svdd_scores(
                model=self.artifact['model_svdd'], c=self.artifact['c_svdd'],
                X=X_scaled, device=self.device
            )[0]
            s_copod = self.artifact['model_copod'].decision_function(X_scaled)[0]

            z_svdd = self.artifact['scaler_svdd'].transform([[s_svdd]])[0, 0]
            z_copod = self.artifact['scaler_copod'].transform([[s_copod]])[0, 0]

            z_scores = {
                'svdd': np.clip(z_svdd, -3, 3),
                'copod':np.clip(z_copod, -3, 3),
            }

            weights = self.artifact['weights']
            sum_w = sum(weights.values())

            final_z_score = sum(z_scores[m] * weights[m] for m in weights) / sum_w
            probability = 1 / (1 + np.exp(-final_z_score))

            return {
                'probability': float(probability),
                'final_z_score': float(final_z_score),
                'z_scores': z_scores
            }
        except KeyError as e:
            raise MissingPatientFeatures(feature=e)