import pandas as pd

# load
df = pd.read_csv("Student_performance_data.csv")

# clean tên cột
df.columns = df.columns.str.strip()

print("Cột hiện tại:", df.columns)

# kiểm tra cột
required_cols = ['GPA', 'Absences', 'StudyTimeWeekly', 'ParentalSupport', 'GradeClass']

for col in required_cols:
    if col not in df.columns:
        print(f"❌ Thiếu cột: {col}")
        exit()

# clean dữ liệu
df = df.dropna()
df['GradeClass'] = df['GradeClass'].astype(int)

# ================= FEATURE ENGINEERING =================
df['StudyEffect'] = df['StudyTimeWeekly'].apply(
    lambda x: 2 if x < 5 else (10 if x <= 15 else 6)
)

df['AbsenceRate'] = df['Absences'] / 30

# ================= SELECT =================
features = ['GPA', 'Absences', 'StudyEffect', 'ParentalSupport', 'AbsenceRate']

X = df[features]
y = df['GradeClass']

# save
X.to_csv("X.csv", index=False)
y.to_csv("y.csv", index=False)

print("✔ DONE tạo X.csv và y.csv")