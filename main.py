import numpy as np
from utils import load_train_val, add_bias, polynomial_expansion_2nd
from model import normal_equation, predict, calculate_accuracy
from visualization import plot_lambda_accuracy, visualize_weight

# ===================== 1. 加载数据 =====================
X_train, X_val, y_train, y_val = load_train_val()

# 1次项特征
X1_train = add_bias(X_train)
X1_val = add_bias(X_val)

# 2次项特征
X2_train = polynomial_expansion_2nd(X1_train)
X2_val = polynomial_expansion_2nd(X1_val)

# ===================== 2. 基准测试 =====================
print("\n===== 基准测试（λ=1e-6）====")
w1 = normal_equation(X1_train, y_train, 1e-6)
w2 = normal_equation(X2_train, y_train, 1e-6)

print(f"1次项 训练准确率: {calculate_accuracy(predict(w1,X1_train), y_train):.4f}")
print(f"1次项 验证准确率: {calculate_accuracy(predict(w1,X1_val), y_val):.4f}")
print(f"2次项 训练准确率: {calculate_accuracy(predict(w2,X2_train), y_train):.4f}")
print(f"2次项 验证准确率: {calculate_accuracy(predict(w2,X2_val), y_val):.4f}")

# ===================== 3. λ 扫描 =====================
lams = [1e-6, 0.001, 0.1, 1, 10, 100, 1000]
acc1_train, acc1_val = [], []
acc2_train, acc2_val = [], []

for lam in lams:
    w1 = normal_equation(X1_train, y_train, lam)
    w2 = normal_equation(X2_train, y_train, lam)
    acc1_train.append(calculate_accuracy(predict(w1,X1_train), y_train))
    acc1_val.append(calculate_accuracy(predict(w1,X1_val), y_val))
    acc2_train.append(calculate_accuracy(predict(w2,X2_train), y_train))
    acc2_val.append(calculate_accuracy(predict(w2,X2_val), y_val))

plot_lambda_accuracy(lams, acc1_train, acc1_val, acc2_train, acc2_val)

# ===================== 4. 最优 λ =====================
best1 = lams[np.argmax(acc1_val)]
best2 = lams[np.argmax(acc2_val)]
print(f"\n1次项最优λ: {best1}")
print(f"2次项最优λ: {best2}")

# ===================== 5. 生成 2 张权重对比图（必出！） =====================
w1_best = normal_equation(X1_train, y_train, best1)
w2_best = normal_equation(X2_train, y_train, best2)

# 第一张：1次项权重图
visualize_weight(w1_best, f"1次项权重分布 λ={best1}", "weight_1st.png")

# 第二张：2次项权重图
visualize_weight(w2_best, f"2次项权重分布 λ={best2}", "weight_2nd.png")

print("\n✅ 实验全部完成！已生成：")
print("1. lambda_accuracy_curve.png")
print("2. weight_1st.png")
print("3. weight_2nd.png")