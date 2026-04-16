import tkinter as tk
import joblib
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tkinter import messagebox

import os

# Lấy đường dẫn của thư mục chứa file app.py hiện tại
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, "model.pkl")
scaler_path = os.path.join(current_dir, "scaler.pkl")



# ================= LOAD MODELS =================
try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
except Exception as e:
    print(f"Lỗi load model: {e}")

# ================= COLORS & STYLE =================
BG = "#0b0d12"
CARD = "#151923"
ACCENT = "#4f8ef7"
TEXT = "#eef0f6"
MUTED = "#8b93a7"
GREEN = "#22c97a"
RED = "#f05c5c"
YELLOW = "#f0b429"

root = tk.Tk()
root.title("AI Student Predictor - Phat's Project")
root.geometry("950x650")
root.configure(bg=BG)

# ================= LOGIC DỰ ĐOÁN (ĐÃ GỘP) =================
def predict():
    try:
        # 1. Lấy dữ liệu từ giao diện (4 ô nhập)
        gpa = float(e_gpa.get())
        absences = float(e_abs.get())
        study = float(e_study.get())
        parent = float(e_parent.get())

        # 2. TÍNH TOÁN CÁC CỘT CÒN THIẾU (Feature Engineering)
        # Tính tỷ lệ nghỉ học (AbsenceRate)
        abs_rate = absences / 30
        
        # Tính hiệu quả học tập (StudyEffect) theo logic preprocess.py
        if study < 5:
            study_effect = 2
        elif study <= 15:
            study_effect = 10
        else:
            study_effect = 6

        # 3. TẠO DATAFRAME ĐÚNG 5 CỘT NHƯ MODEL YÊU CẦU
        # Thứ tự: GPA, Absences, StudyEffect, ParentalSupport, AbsenceRate
        input_data = pd.DataFrame([[gpa, absences, study_effect, parent, abs_rate]], 
                                 columns=['GPA', 'Absences', 'StudyEffect', 'ParentalSupport', 'AbsenceRate'])

        # 4. CHUẨN HÓA VÀ DỰ ĐOÁN
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]

        # 5. HIỂN THỊ KẾT QUẢ
        grades = {0: "A (Xuất sắc)", 1: "B (Giỏi)", 2: "C (Khá)", 3: "D (Trung bình)", 4: "F (Yếu)"}
        res_text = grades.get(prediction, "N/A")
        
        color = GREEN if prediction <= 1 else (YELLOW if prediction <= 2 else RED)
        result_lbl.config(text=f"KẾT QUẢ: {res_text}", fg=color)

        # 6. PHÂN TÍCH VÀ LỜI KHUYÊN
        analysis = ""
        improve = ""
        
        if absences > 10:
            analysis += "⚠ Nghỉ học quá nhiều\n"
            improve += "➡ Cần đi học đều hơn\n"
        if gpa < 2.0:
            analysis += "📉 Điểm số đang thấp\n"
            improve += "➡ Cần tập trung ôn tập\n"
        if study < 10:
            improve += "➡ Tăng thời gian tự học > 10h/tuần\n"

        analysis_lbl.config(text=analysis)
        improve_lbl.config(text="💡 Cải thiện:\n" + improve)

        # Vẽ lại biểu đồ
        draw_chart(gpa, absences, study, parent)

    except ValueError:
        messagebox.showerror("Lỗi nhập liệu", "Vui lòng nhập số hợp lệ vào các ô!")
    except Exception as e:
        messagebox.showerror("Lỗi hệ thống", f"Đã xảy ra lỗi: {e}")

# ================= GIAO DIỆN (UI) =================
main = tk.Frame(root, bg=BG)
main.pack(fill="both", expand=True, padx=20, pady=20)

# Cấu hình grid
main.columnconfigure(0, weight=1)
main.columnconfigure(1, weight=2)

# --- CỘT TRÁI (NHẬP LIỆU) ---
left = tk.Frame(main, bg=CARD, padx=20, pady=20)
left.grid(row=0, column=0, sticky="nsew", padx=10)

tk.Label(left, text="NHẬP THÔNG TIN", fg=ACCENT, bg=CARD, font=("Arial", 14, "bold")).pack(pady=10)

def create_input(label_text):
    tk.Label(left, text=label_text, fg=MUTED, bg=CARD).pack(anchor="w")
    e = tk.Entry(left, bg="#1c222d", fg=TEXT, insertbackground=TEXT, borderwidth=0)
    e.pack(fill="x", pady=5, ipady=5)
    return e

e_gpa = create_input("Điểm trung bình (GPA):")
e_abs = create_input("Số buổi nghỉ (Absences):")
e_study = create_input("Giờ học/tuần (Study Hours):")
e_parent = create_input("Hỗ trợ phụ huynh (1-4):")

tk.Button(left, text="DỰ ĐOÁN NGAY", bg=ACCENT, fg=TEXT, font=("Arial", 10, "bold"), 
          command=predict, borderwidth=0, cursor="hand2").pack(fill="x", pady=20, ipady=8)

# --- CỘT PHẢI (KẾT QUẢ & BIỂU ĐỒ) ---
right_container = tk.Frame(main, bg=BG)
right_container.grid(row=0, column=1, sticky="nsew")

# Khu vực kết quả
res_frame = tk.Frame(right_container, bg=CARD, padx=15, pady=15)
res_frame.pack(fill="x", padx=10, pady=10) # Chỗ này nếu lỗi thì đổi mb thành pady

result_lbl = tk.Label(res_frame, text="CHỜ DỰ ĐOÁN...", fg=MUTED, bg=CARD, font=("Arial", 16, "bold"))
result_lbl.pack()

info_frame = tk.Frame(right_container, bg=BG)
info_frame.pack(fill="x", padx=10)

analysis_lbl = tk.Label(info_frame, text="", fg=RED, bg=BG, font=("Arial", 10), justify="left")
analysis_lbl.pack(side="left", padx=5)

improve_lbl = tk.Label(info_frame, text="", fg=GREEN, bg=BG, font=("Arial", 10), justify="left")
improve_lbl.pack(side="left", padx=20)

# Khu vực biểu đồ
chart_frame = tk.Frame(right_container, bg=CARD)
chart_frame.pack(fill="both", expand=True, padx=10, pady=10)

def draw_chart(gpa, absences, study, parent):
    for w in chart_frame.winfo_children():
        w.destroy()
    
    fig, ax = plt.subplots(figsize=(5, 3), facecolor=CARD)
    ax.set_facecolor(CARD)
    
    labels = ["GPA", "Abs", "Study", "Parent"]
    values = [gpa, absences, study, parent]
    
    bars = ax.bar(labels, values, color=ACCENT)
    ax.tick_params(axis='x', colors=TEXT)
    ax.tick_params(axis='y', colors=TEXT)
    
    for spine in ax.spines.values():
        spine.set_visible(False)

    canvas = FigureCanvasTkAgg(fig, master=chart_frame)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)

root.mainloop()