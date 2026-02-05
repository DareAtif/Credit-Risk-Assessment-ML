import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import pickle

# load data
data = pd.read_csv("data/loan_data.csv")

X = data.drop("loan_status",axis=1)
y = data["loan_status"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Models

dt = DecisionTreeClassifier()
gb = GradientBoostingClassifier()
xgb = XGBClassifier(use_label_encoder=False,eval_metric='logloss')

models = {
    "Decision Tree": dt,
    "Gradient Boosting": gb,
    "XGBoost": xgb  
}

best_Score = 0
best_model = None


for name, model in models.items():
    model.fit(X_train,y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test,y_pred)
    print(f"{name} Accuracy: {acc}")
    
    if acc > best_Score:
        best_Score = acc
        best_model = model

# Save the best model
pickle.dump(best_model, open("best_model.pkl", "wb"))
print("best model saved as best_model.pkl")