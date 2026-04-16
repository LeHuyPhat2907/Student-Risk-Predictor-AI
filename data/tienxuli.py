import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# =============================================================================
# BƯỚC 1: THU THẬP DỮ LIỆU
# =============================================================================
file_path = 'Student_performance_data.csv'

try:
    df = pd.read_csv(file_path)
    print(f"--- 1. Tải dữ liệu thành công! ---")
except FileNotFoundError:
    print(f"--- LỖI: Không tìm thấy file '{file_path}'! ---")
    exit()

# =============================================================================
# BƯỚC 2: TIỀN XỬ LÝ & LÀM SẠCH
# =============================================================================
df = df.dropna()
df['GradeClass'] = df['GradeClass'].astype(int)

# Lọc 4 đặc trưng "Vàng" để tối ưu Accuracy
important_features = ['GPA', 'Absences', 'StudyTimeWeekly', 'ParentalSupport']
X = df[important_features]
y = df['GradeClass']

print(f"--- 2. Đã lọc xong {len(important_features)} đặc trưng tối ưu. ---")

# =============================================================================
# BƯỚC 3: CHIA TẬP DỮ LIỆU (80/20)
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =============================================================================
# BƯỚC 4: CHUẨN HÓA DỮ LIỆU (MIN-MAX SCALING)
# =============================================================================
scaler = MinMaxScaler()

# Học thông số từ tập Train và biến đổi
X_train_scaled = scaler.fit_transform(X_train)
# Biến đổi tập Test dựa trên thông số của Train
X_test_scaled = scaler.transform(X_test)

# Chuyển về DataFrame để chuẩn bị xuất file
X_train_final = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_final = pd.DataFrame(X_test_scaled, columns=X.columns)

print("--- 4. Chuẩn hóa dữ liệu hoàn tất! ---")

# =============================================================================
# BƯỚC 5: XUẤT file
# =============================================================================
X_train_final.to_csv('X_train_ready.csv', index=False)
X_test_final.to_csv('X_test_ready.csv', index=False)
y_train.to_csv('y_train_ready.csv', index=False)
y_test.to_csv('y_test_ready.csv', index=False)

print("\n--- LƯU 4 FILE ĐÃ ĐƯỢC LÀM SẠCH ---")
print("1. X_train_ready.csv")
print("2. X_test_ready.csv")
print("3. y_train_ready.csv")
print("4. y_test_ready.csv")

# Xem thử kết quả 5 dòng đầu
print("\nVí dụ dữ liệu sau chuẩn hóa (5 dòng đầu tập Train):")
print(X_train_final.head())