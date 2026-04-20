import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC


data = np.load(
    'signatures/Signatures_concat.npy',
    allow_pickle=True
)

X = []
y = []

for row in data:

    features = row[:-2]
    classe = row[-2]

    X.append(features)
    y.append(classe)

X = np.array(X).astype(float)
y = np.array(y)

X = np.nan_to_num(
    X,
    nan=0.0,
    posinf=0.0,
    neginf=0.0
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = {
    'RandomForest': RandomForestClassifier(),
    'DecisionTree': DecisionTreeClassifier(),
    'SVM': SVC()
}

best_score = 0
best_model = None
best_name = ''

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    score = accuracy_score(y_test, pred)

    print(name, "Accuracy =", score)

    if score > best_score:
        best_score = score
        best_model = model
        best_name = name

joblib.dump(
    best_model,
    'models/best_model.pkl'
)

print()
print("Meilleur modèle :", best_name)
print("Accuracy :", best_score)
print("Modèle sauvegardé")