import pandas as pd

thyroid = pd.read_excel(
    "Lab Session Data (1).xlsx",
    sheet_name="thyroid0387_UCI"
)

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

vector1 = thyroid.loc[0, binary_columns]
vector2 = thyroid.loc[1, binary_columns]


vector1 = vector1.map(
    lambda x: 1 if x == "t" else 0
)

vector2 = vector2.map(
    lambda x: 1 if x == "t" else 0
)

f11 = sum(
    (vector1 == 1) &
    (vector2 == 1)
)

f00 = sum(
    (vector1 == 0) &
    (vector2 == 0)
)

f10 = sum(
    (vector1 == 1) &
    (vector2 == 0)
)

f01 = sum(
    (vector1 == 0) &
    (vector2 == 1)
)

jaccard = f11 / (f01 + f10 + f11)

smc = (
    (f11 + f00) /
    (f00 + f01 + f10 + f11)
)

print("=" * 60)
print("FIRST TWO BINARY OBSERVATION VECTORS")
print("=" * 60)

print("\nVector 1:")
print(vector1.values)

print("\nVector 2:")
print(vector2.values)


print("\n" + "=" * 60)
print("MATCHING COUNTS")
print("=" * 60)

print("f11 =", f11)
print("f00 =", f00)
print("f10 =", f10)
print("f01 =", f01)


print("\n" + "=" * 60)
print("SIMILARITY RESULTS")
print("=" * 60)

print("Jaccard Coefficient =", jaccard)

print("Simple Matching Coefficient =", smc)

print("\n" + "=" * 60)
print("OBSERVATION")
print("=" * 60)

if smc > jaccard:

    print(
        "SMC is higher because it considers both "
        "1-1 matches and 0-0 matches."
    )

elif jaccard > smc:

    print(
        "Jaccard Coefficient is higher than SMC."
    )

else:

    print(
        "Jaccard Coefficient and SMC are equal."
    )

print(
    "\nJaccard is useful when positive matches (1-1) "
    "are more important and common zeros should be ignored."
)

print(
    "SMC is useful when both presence (1-1) and "
    "absence (0-0) are equally important."
)
