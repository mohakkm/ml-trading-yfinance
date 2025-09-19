from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

def train_models(X_train, y_train):
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)

    rf.fit(X_train, y_train)
    gb.fit(X_train, y_train)
    return rf, gb

def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    return accuracy_score(y_test, preds), preds
