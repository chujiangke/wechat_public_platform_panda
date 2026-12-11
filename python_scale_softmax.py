import numpy as np
import matplotlib.pyplot as plt

# 定义 softmax 函数
def softmax(x):
    e_x = np.exp(x - np.max(x))  # 数值稳定
    return e_x / e_x.sum()

# 向量1：未缩放（在末尾加入一个极大值 100）
x1 = np.arange(-10, 10, dtype=float)
x1 = np.append(x1, 100)

# 计算 softmax
y1 = softmax(x1)

# 向量2：先缩放（除以 100）后再计算 softmax
x2 = np.arange(-10, 10, dtype=float)
x2 = np.append(x2, 100)
x2 = x2 / 100

# 计算 softmax
y2 = softmax(x2)

# 绘图
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(x1)+1), y1, marker='o', color='blue', label='Original')
plt.plot(range(1, len(x2)+1), y2, marker='o', color='red', label='Scaled')

plt.xlabel("Index")
plt.ylabel("Softmax Value")
plt.title("Softmax Values of Two Vectors")
plt.grid(True)
plt.legend()
plt.show()