import pandas as pd

df = pd.read_csv("Churn_Modelling.csv")
print(df.shape)
print(df.head())

total = len(df)
churned = df['Exited'].sum()
print(f"Total: {total}, Churned: {churned}, Rate: {churned/total*100:.2f}%")

print("\n--- Country wise Churn % ---")
print(df.groupby('Geography')['Exited'].mean() * 100)

print("\n--- Active vs Inactive Churn % ---")
print(df.groupby('IsActiveMember')['Exited'].mean() * 100)


