import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

thyroid = pd.read_excel(
    "Lab Session Data (1).xlsx",
    sheet_name="thyroid0387_UCI"
)

print("=" * 60)
print("DATASET SHAPE")
print("=" * 60)
print(thyroid.shape)

print("\nFirst 5 rows:")
print(thyroid.head())

thyroid = thyroid.replace("?", np.nan)


measurement_columns = [
    "TSH",
    "T3",
    "TT4",
    "T4U",
    "FTI",
    "TBG"
]

for column in measurement_columns:

    thyroid[column] = pd.to_numeric(
        thyroid[column],
        errors="coerce"
    )

print("\n" + "=" * 60)
print("ATTRIBUTE TYPES")
print("=" * 60)

for column in thyroid.columns:

    if column == "Record ID":

        print(column, "--> Identifier")

    elif column in ["age", "TSH", "T3", "TT4",
                    "T4U", "FTI", "TBG"]:

        print(column, "--> Numeric")

    elif column in [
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
    ]:

        print(column, "--> Binary / Nominal")

    else:

        print(column, "--> Categorical / Nominal")


print("\n" + "=" * 60)
print("ENCODING SCHEME")
print("=" * 60)

print("""
Binary t/f attributes:
    Can be encoded as:
    f = 0
    t = 1

Sex:
    Nominal categorical attribute.
    One-Hot Encoding can be used.

Referral Source:
    Nominal categorical attribute.
    One-Hot Encoding can be used.

Condition:
    Nominal categorical attribute.
    One-Hot Encoding can be used if used as an input feature.

There are no clear ordinal categorical attributes,
so Label Encoding based on ordering is not necessary.
""")
numeric_columns = [
    "age",
    "TSH",
    "T3",
    "TT4",
    "T4U",
    "FTI",
    "TBG"
]

print("=" * 60)
print("NUMERIC VARIABLES")
print("=" * 60)

print(numeric_columns)
print("\n" + "=" * 60)
print("RANGE OF NUMERIC VARIABLES")
print("=" * 60)

for column in numeric_columns:

    minimum = thyroid[column].min()

    maximum = thyroid[column].max()

    print(
        column,
        ": Min =", minimum,
        ", Max =", maximum
    )
print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

missing = thyroid.isnull().sum()
print(missing[missing > 0])

print("\n" + "=" * 60)
print("MEAN")
print("=" * 60)

print(
    thyroid[numeric_columns].mean()
)


print("\n" + "=" * 60)
print("VARIANCE")
print("=" * 60)

print(
    thyroid[numeric_columns].var()
)


print("\n" + "=" * 60)
print("STANDARD DEVIATION")
print("=" * 60)

print(
    thyroid[numeric_columns].std()
)
print("\n" + "=" * 60)
print("OUTLIER DETECTION")
print("=" * 60)

for column in numeric_columns:

    data = thyroid[column].dropna()

    Q1 = data.quantile(0.25)

    Q3 = data.quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR

    upper_limit = Q3 + 1.5 * IQR

    outliers = data[
        (data < lower_limit) |
        (data > upper_limit)
    ]

    print(
        column,
        "--> Number of Outliers:",
        len(outliers)
    )

for column in numeric_columns:

    plt.figure(figsize=(6, 4))

    plt.boxplot(
        thyroid[column].dropna()
    )

    plt.title(
        "Boxplot of " + column
    )

    plt.ylabel(column)

    plt.show()
