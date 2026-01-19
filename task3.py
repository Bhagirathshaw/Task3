import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

sns.set()

iris = load_iris(as_frame=True)
iris_df = iris.frame
print("IRIS DATASET")
print(iris_df.head())

iris_df.drop(columns='target').hist(figsize=(10,8))
plt.suptitle("Iris Numerical Feature Distribution")
plt.show()

sns.countplot(x='target', data=iris_df)
plt.title("Iris Target Distribution")
plt.show()

sns.boxplot(data=iris_df.drop(columns='target'))
plt.title("Iris Outlier Detection")
plt.show()

sns.heatmap(iris_df.corr(), annot=True, cmap='coolwarm')
plt.title("Iris Correlation Heatmap")
plt.show()

netflix_data = {
    "type": ["Movie","TV Show","Movie","Movie","TV Show","Movie","TV Show"],
    "release_year": [2020,2019,2018,2021,2017,2022,2020],
    "duration": [90,2,110,95,3,105,1],
    "genre": ["Drama","Comedy","Action","Drama","Drama","Action","Comedy"]
}

netflix_df = pd.DataFrame(netflix_data)
print("\nNETFLIX DATASET")
print(netflix_df)

sns.countplot(x='type', data=netflix_df)
plt.title("Netflix Content Type Distribution")
plt.show()

sns.countplot(x='genre', data=netflix_df)
plt.title("Netflix Genre Distribution")
plt.show()

sns.boxplot(x='type', y='duration', data=netflix_df)
plt.title("Netflix Duration Outliers")
plt.show()

sns.heatmap(netflix_df.select_dtypes(include='number').corr(), annot=True)
plt.title("Netflix Correlation Heatmap")
plt.show()
