import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# 1. Lấy dữ liệu từ tienxuli
X_train = pd.read_csv('X_train_ready.csv')
X_test = pd.read_csv('X_test_ready.csv')
y_train = pd.read_csv('y_train_ready.csv').values.ravel()
y_test = pd.read_csv('y_test_ready.csv').values.ravel()

# 2. Định nghĩa 2 mô hình cần so sánh
# Logistic Regression thường cần max_iter lớn để hội tụ tốt
models = {
    "KNN": KNeighborsClassifier(n_neighbors=11, weights='distance', p=1),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
}

# 3. Huấn luyện và lấy kết quả
names = []
accuracies = []

print(f"{'Thuật toán':<25} | {'Accuracy':<15}")
print("-" * 45)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100
    
    names.append(name)
    accuracies.append(acc)
    print(f"{name:<25} | {acc:>10.2f}%")

# 4. Vẽ biểu đồ cột so sánh
plt.figure(figsize=(8, 6))
colors = ['#3498db', '#95a5a6'] # Xanh cho KNN, Xám cho Logistic
bars = plt.bar(names, accuracies, color=colors, width=0.6)

# Ghi số % lên đầu cột
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 1,
             f'{height:.2f}%', ha='center', va='bottom', fontweight='bold')

plt.title('SO SÁNH KNN VS LOGISTIC REGRESSION', fontsize=12, fontweight='bold')
plt.ylabel('Độ chính xác (%)')
plt.ylim(0, 100)
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()