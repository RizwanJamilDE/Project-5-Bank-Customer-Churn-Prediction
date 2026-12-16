import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("Churn_Modelling.csv")

# 1. Extra columns hatado
df = df.drop(['RowNumber','CustomerId','Surname'], axis=1)

# 2. Categorical ko Number me badlo
df = pd.get_dummies(df, columns=['Geography','Gender'], drop_first=True)

# 3. X aur y alag karo
X = df.drop('Exited', axis=1)
y = df['Exited']

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Model Train
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Prediction + Accuracy
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# 7. Sab se Important Features konse hain?
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\n--- Top Features ---")
print(importances.head(5))
