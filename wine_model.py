# train_model.py
import pickle
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train, y_train)

with open("wine_model.pkl", "wb") as f:
    pickle.dump(model, f)
