import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Churn_Modelling.csv")

# Style
sns.set_style("whitegrid")

# 1. Age vs Churn
plt.figure(figsize=(8,4))
sns.histplot(data=df, x='Age', hue='Exited', bins=30)
plt.title('Age vs Churn - Kaunsi Age Zyada Chor Rahi Hai?')
plt.show()

# 2. Balance vs Churn
plt.figure(figsize=(8,4))
sns.boxplot(data=df, x='Exited', y='Balance')
plt.title('Balance vs Churn')
plt.show()

# 3. Products vs Churn
plt.figure(figsize=(8,4))
sns.countplot(data=df, x='NumOfProducts', hue='Exited')
plt.title('Kitne Products Wale Chor Rahe Hain?')
plt.show()

# 4. Credit Score vs Churn
print("--- Age Group wise Churn ---")
df['AgeGroup'] = pd.cut(df['Age'], bins=[0,30,40,50,60,100], labels=['<30','30-40','40-50','50-60','60+'])
print(df.groupby('AgeGroup', observed=True)['Exited'].mean()*100)

print("\n--- Products wise Churn ---")
print(df.groupby('NumOfProducts')['Exited'].mean()*100)

print("\n--- Gender wise Churn ---")
print(df.groupby('Gender')['Exited'].mean()*100)
