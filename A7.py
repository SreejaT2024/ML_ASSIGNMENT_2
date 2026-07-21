import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

thyroid = pd.read_excel(
    "Lab Session Data (1).xlsx",
    sheet_name="thyroid0387_UCI"
)

thyroid = thyroid.replace("?", np.nan)

binary_columns = [
    "on thyroxine",
    "query on thyroxine",
    "on antithyroid medication",
    "sick",
    "pregnant",
    "thyroid surgery",
    "I131 treatment",
    "query hypothyroid",
    "query hyperthyroid",
    "lithium",
    "goitre",
    "tumor",
    "hypopituitary",
    "psych",
    "TSH measured",
    "T3 measured",
    "TT4 measured",
    "T4U measured",
    "FTI measured",
    "TBG measured"
]

for col in binary_columns:
    thyroid[col] = thyroid[col].map({"t": 1, "f": 0})

binary_data = thyroid[binary_columns].iloc[:20].fillna(0)

def jaccard(v1, v2):

    f11 = np.sum((v1 == 1) & (v2 == 1))
    f10 = np.sum((v1 == 1) & (v2 == 0))
    f01 = np.sum((v1 == 0) & (v2 == 1))

    if (f11 + f10 + f01) == 0:
        return 1

    return f11 / (f11 + f10 + f01)


def smc(v1, v2):

    f11 = np.sum((v1 == 1) & (v2 == 1))
    f00 = np.sum((v1 == 0) & (v2 == 0))
    f10 = np.sum((v1 == 1) & (v2 == 0))
    f01 = np.sum((v1 == 0) & (v2 == 1))

    return (f11 + f00) / (f11 + f00 + f10 + f01)


jc_matrix = np.zeros((20,20))
smc_matrix = np.zeros((20,20))

for i in range(20):

    for j in range(20):

        v1 = binary_data.iloc[i].values
        v2 = binary_data.iloc[j].values

        jc_matrix[i][j] = jaccard(v1, v2)
        smc_matrix[i][j] = smc(v1, v2)

cos_matrix = cosine_similarity(binary_data)

plt.figure(figsize=(8,6))

sns.heatmap(
    jc_matrix,
    annot=True,
    cmap="Blues"
)

plt.title("Jaccard Coefficient Heatmap")

plt.show()

plt.figure(figsize=(8,6))

sns.heatmap(
    smc_matrix,
    annot=True,
    cmap="Greens"
)

plt.title("Simple Matching Coefficient Heatmap")

plt.show()

plt.figure(figsize=(8,6))

sns.heatmap(
    cos_matrix,
    annot=True,
    cmap="Reds"
)

plt.title("Cosine Similarity Heatmap")

plt.show()
