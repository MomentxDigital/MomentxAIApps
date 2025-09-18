from odoo import models, fields, api
import os, joblib

MODEL_DIR = "/var/lib/odoo/ai_models"
MODEL_PATH = os.path.join(MODEL_DIR, "maintenance_model.pkl")

class MaintenanceEquipment(models.Model):
    _name = 'maintenance.equipment'
    _description = 'Maintenance Equipment'

    ai_failure_risk = fields.Selection([
        ("low", "Low Risk"),
        ("medium", "Medium Risk"),
        ("high", "High Risk"),
    ], string="AI Failure Risk", readonly=True)

    air_temperature = fields.Float(string="Air Temperature (K)")
    process_temperature = fields.Float(string="Process Temperature (K)")
    rotational_speed = fields.Float(string="Rotational Speed (rpm)")
    torque = fields.Float(string="Torque (Nm)")
    tool_wear = fields.Float(string="Tool Wear (min)")
    machine_failure = fields.Float(string="Machine Failure")
    machine_type = fields.Char(string="Machine Type")

    def train_ai_model(self):
        import pandas as pd
        from sklearn.preprocessing import LabelEncoder, StandardScaler
        from imblearn.over_sampling import SMOTE
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from xgboost import XGBClassifier
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import SVC
        from sklearn.metrics import f1_score, accuracy_score

        # Model dizini varsa oluştur
        os.makedirs(MODEL_DIR, exist_ok=True)

        # CSV dosyasını oku
        module_path = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(module_path, "../data/ai4i2020.csv")
        df = pd.read_csv(file_path)

        # Feature engineering
        df['Temp Diff'] = df['Process temperature [K]'] - df['Air temperature [K]']
        df.drop(columns=['UDI','Product ID','TWF','HDF','PWF','OSF','RNF'], axis=1, inplace=True, errors='ignore')

        # Encode categorical
        le_type = LabelEncoder()
        df['Type'] = le_type.fit_transform(df['Type'])

        # Features & target
        X = df[['Air temperature [K]', 'Process temperature [K]', 'Type',
                'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]', 'Temp Diff']]
        y = df['Machine failure']
        X.columns = X.columns.astype(str).str.replace(r'[\[\]<>]', '', regex=True)

        # Scale
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # SMOTE ile dengele
        smote = SMOTE(random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_resampled, y_resampled, test_size=0.2, stratify=y_resampled, random_state=42
        )

        # Modeller
        models_dict = {
            "LogisticRegression": LogisticRegression(C=1.0, penalty="l2", solver="liblinear", max_iter=500),
            "RandomForest": RandomForestClassifier(),
            "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
            "KNN": KNeighborsClassifier(),
            "SVC": SVC()
        }

        results = {}
        best_model = None
        best_f1 = 0

        for name, model in models_dict.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            results[name] = {"Accuracy": acc, "F1": f1}
            if f1 > best_f1:
                best_f1 = f1
                best_model = model

        # Kaydet
        joblib.dump((best_model, le_type, scaler), MODEL_PATH)

        return results

    def classify_equipment(self):
        """Buton ile AI risk sınıflandırmasını hesaplar"""
        import os, joblib

        for eq in self:
            if not os.path.exists(MODEL_PATH):
                self.train_ai_model()

            model, le_type, scaler = joblib.load(MODEL_PATH)

            if eq.air_temperature is not None and eq.process_temperature is not None \
               and eq.rotational_speed is not None and eq.torque is not None \
               and eq.tool_wear is not None and eq.machine_type:

                diff_temperature = eq.process_temperature - eq.air_temperature
                X_new = [[
                    eq.air_temperature,
                    eq.process_temperature,
                    le_type.transform([eq.machine_type])[0],
                    eq.rotational_speed,
                    eq.torque,
                    eq.tool_wear,
                    diff_temperature
                ]]

                X_new_scaled = scaler.transform(X_new)
                pred = model.predict(X_new_scaled)[0]

                eq.ai_failure_risk = {0:"low", 1:"medium"}.get(pred, "high")
