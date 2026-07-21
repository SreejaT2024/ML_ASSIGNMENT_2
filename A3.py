import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

stock = pd.read_excel(
    "Lab Session Data (1).xlsx",
    sheet_name="IRCTC Stock Price"
)

stock.columns = stock.columns.str.strip()  
print(stock.head())
print(stock.columns.tolist())

if "Price" not in stock.columns:
    raise KeyError(f"'Price' column not found. Available columns: {stock.columns.tolist()}")

price = stock["Price"].dropna()          
price_list = price.to_list()             

mean_price = np.mean(price)
variance_price = np.var(price)
print("Mean Price:", mean_price)
print("Variance:", variance_price)

def my_mean(arr):
    total = 0.0
    for value in arr:
        total += value
    return total / len(arr)

def my_variance(arr):
    mean = my_mean(arr)
    total = 0.0
    for value in arr:
        total += (value - mean) ** 2
    return total / len(arr)

print("Custom Mean:", my_mean(price_list))
print("Custom Variance:", my_variance(price_list))

numpy_times = []
for _ in range(10):
    start = time.perf_counter()
    np.mean(price)
    numpy_times.append(time.perf_counter() - start)

custom_times = []
for _ in range(10):
    start = time.perf_counter()
    my_mean(price_list)
    custom_times.append(time.perf_counter() - start)

avg_numpy = sum(numpy_times) / 10
avg_custom = sum(custom_times) / 10

print("Average NumPy Mean Time:", avg_numpy)
print("Average Custom Mean Time:", avg_custom)
print(f"NumPy is ~{avg_custom / avg_numpy:.1f}x faster than the custom loop")

plt.figure(figsize=(10, 4))
plt.plot(price.values)
plt.title("IRCTC Stock Price")
plt.xlabel("Row index")
plt.ylabel("Price")
plt.tight_layout()
plt.show()

wednesday_data = stock[stock["Day"] == "Wed"]

wednesday_mean = np.mean(wednesday_data["Price"])

print("\nAverage Price on Wednesdays:", wednesday_mean)

print("Overall Mean Price:", mean_price)

if wednesday_mean > mean_price:
    print("Observation: Wednesday average price is higher than the overall average.")
else:
    print("Observation: Wednesday average price is lower than the overall average.")

april_data = stock[stock["Month"] == "Apr"]

april_mean = np.mean(april_data["Price"])

print("\nAverage Price in April:", april_mean)

print("Overall Mean Price:", mean_price)

if april_mean > mean_price:
    print("Observation: April average price is higher than the overall average.")
else:
    print("Observation: April average price is lower than the overall average.")


loss_days = stock[stock["Chg%"] < 0]

prob_loss = len(loss_days) / len(stock)

print("\nProbability of Loss:", prob_loss)

profit_wednesday = wednesday_data[wednesday_data["Chg%"] > 0]

prob_profit_wed = len(profit_wednesday) / len(wednesday_data)

print("Probability of Profit on Wednesday:", prob_profit_wed)

conditional_probability = len(profit_wednesday) / len(wednesday_data)

print("Conditional Probability P(Profit | Wednesday):",
      conditional_probability)


plt.figure(figsize=(8,5))

plt.scatter(stock["Day"],
            stock["Chg%"])

plt.title("Change % vs Day of Week")

plt.xlabel("Day")

plt.ylabel("Change %")

plt.grid(True)

plt.show()