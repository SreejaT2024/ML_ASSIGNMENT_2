import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
thyroid = pd.read_excel(
    "Lab Session Data (1).xlsx",
    sheet_name="thyroid0387_UCI"
)
thyroid.replace("?", np.nan, inplace=True)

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

for column in binary_columns:

    thyroid[column] = thyroid[column].map(
        {"t": 1, "f": 0}
    )

thyroid["sex"] = thyroid["sex"].map(
    {
        "M": 1,
        "F": 0
    }
)
thyroid = pd.get_dummies(
    thyroid,
    columns=["referral source"],
    dtype=int
)

thyroid = pd.get_dummies(
    thyroid,
    columns=["Condition"],
    dtype=int
)

numeric_columns = [
    "age",
    "TSH",
    "T3",
    "TT4",
    "T4U",
    "FTI",
    "TBG"
]

for column in numeric_columns:

    thyroid[column] = pd.to_numeric(
        thyroid[column],
        errors="coerce"
    )
for column in numeric_columns:

    thyroid[column].fillna(
        thyroid[column].mean(),
        inplace=True
    )

thyroid.fillna(0, inplace=True)
thyroid = thyroid.drop(
    columns=["Record ID"]
)
vector1 = thyroid.iloc[0].values.reshape(1, -1)

vector2 = thyroid.iloc[1].values.reshape(1, -1)

cosine = cosine_similarity(
    vector1,
    vector2
)
print("=" * 60)
print("COSINE SIMILARITY")
print("=" * 60)

print("Cosine Similarity =", cosine[0][0])
print("\nObservation:")

if cosine[0][0] > 0.90:

    print("The two observations are highly similar.")

elif cosine[0][0] > 0.70:

    print("The two observations are moderately similar.")

else:

    print("The two observations have low similarity.")

print("\nA6 COMPLETED SUCCESSFULLY")