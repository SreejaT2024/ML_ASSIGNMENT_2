import pandas as pd
import numpy as np

purchase = pd.read_excel("Lab Session Data (1).xlsx",
                         sheet_name="Purchase data")

X = purchase[['Candies (#)',
              'Mangoes (Kg)',
              'Milk Packets (#)']].values

y = purchase['Payment (Rs)'].values
rank = np.linalg.matrix_rank(X)

print(rank)

cost = np.linalg.pinv(X) @ y

print(cost)