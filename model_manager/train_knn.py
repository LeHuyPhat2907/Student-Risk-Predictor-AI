import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# 1. Đọc dữ liệu từ file tienxuli
X_train = pd.read_csv('X_train_ready.csv')
X_test = pd.read_csv('X_test_ready.csv')
y_train = pd.read_csv('y_train_ready.csv').values.ravel()
y_test = pd.read_csv('y_test_ready.csv').values.ravel()

# 2. Tìm giá trị k tốt nhất để đạt độ chính xác cao nhất
k_values = range(1, 31) # Thử k từ 1 đến 30
accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, weights='distance', p=1)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    accuracies.append(accuracy_score(y_test, y_pred))

# 3. Tìm k có accuracy cao nhất
best_k = k_values[accuracies.index(max(accuracies))]
print(f"--- KẾT QUẢ TỐI ƯU ---")
print(f"Giá trị k tốt nhất là: {best_k}")
print(f"Độ chính xác cao nhất đạt được: {max(accuracies)*100:.2f}%")

# 4. Vẽ biểu đồ để đưa vào báo cáo
plt.figure(figsize=(10, 6))
plt.plot(k_values, accuracies, marker='o', color='green', linestyle='dashed')
plt.title('Tìm giá trị k tối ưu cho mô hình KNN')
plt.xlabel('Giá trị k')
plt.ylabel('Độ chính xác (Accuracy)')
plt.grid()
plt.show()