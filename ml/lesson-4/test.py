import pandas as pd

from solution import run_gradient_descent_experiments


samples = pd.DataFrame([[1, 2], [3, 4], [5, 6]])
targets = pd.DataFrame([1, 2, 3])

threshold_list = [1e-2, 1e-3, 1e-4, 1e-5]
lr_list = [1e-2, 1e-3, 1e-4, 1e-5]

results = run_gradient_descent_experiments(samples, targets, threshold_list, lr_list)
# plot_learning_curves(results)

# Выведем первый результат из группы экспериментов
threshold, lr_dict = next(iter(results.items()))
lr, data = next(iter(lr_dict.items()))

print(f"Threshold: {threshold:.3e}, Learning rate: {lr:.3e}")
print("Losses (обрезано):", {k: round(v, 3) for k, v in data["losses"].items()})
print(f"Final MSE: {data['final_loss']:.3f}")

# Output:
# Threshold: 1.e-2, Learning rate: 1e-2
# Losses (обрезано): {0: 42.0, 1: 6.049, 2: 0.899, 3: 0.161, 4: 0.055, 5: 0.039, 6: 0.037}
# Final MSE: 0.037
