import pandas as pd
import re

# ==== 1. Đọc dữ liệu gốc ====
# Đổi "heart.csv" thành tên file của bạn, ví dụ: "stock_raw.csv"
df = pd.read_csv("FPT_merged_data.csv")

# ==== 2. Làm sạch dữ liệu text và chuyển sang dạng số ====
def clean_numeric(x):
    if pd.isna(x): 
        return None
    # Xóa dấu phẩy, %, ngoặc, ký tự chữ, khoảng trắng
    x = re.sub(r"[,%()]", "", str(x))
    x = re.sub(r"[^\d.\-]", "", x)
    try:
        return float(x)
    except:
        return None

# Các cột cần làm sạch (toàn bộ số liệu)
cols_to_clean = [
    'open', 'high', 'low', 'close', 'volume', 'value_match',
    '1. Doanh thu bán hàng và cung cấp dịch vụ',
    '2. Các khoản giảm trừ doanh thu',
    '3. Doanh thu thuần về bán hàng và cung cấp dịch vụ',
    '4. Giá vốn hàng bán',
    '5. Lợi nhuận gộp về bán hàng và cung cấp dịch vụ',
    '6.Doanh thu hoạt động tài chính',
    '7. Chi phí tài chính',
    '8. Phần lãi/lỗ trong công ty liên doanh, liên kết',
    '9. Chi phí bán hàng',
    '10. Chi phí quản lý doanh nghiệp',
    '11. Lợi nhuận thuần từ hoạt động kinh doanh',
    '12. Thu nhập khác',
    '13. Chi phí khác',
    '14. Lợi nhuận khác',
    '15. Tổng lợi nhuận kế toán trước thuế',
    '16. Chi phí thuế TNDN hiện hành',
    '17. Chi phí thuế TNDN hoãn lại',
    '18. Lợi nhuận sau thuế thu nhập doanh nghiệp',
    '19. Lãi cơ bản trên cổ phiếu (*)',
    'Lợi ích của cổ đông thiểu số',
    'Lợi nhuận sau thuế của cổ đông của Công ty mẹ',
    'Chi phí lãi vay'
]

# Chỉ giữ lại các cột thực sự tồn tại trong file
cols_to_clean = [c for c in cols_to_clean if c in df.columns]

for c in cols_to_clean:
    df[c] = df[c].apply(clean_numeric)

# ==== 3. Giữ lại các cột cần thiết ====
keep_cols = ['date', 'open', 'high', 'low', 'close', 'volume', 'value_match'] + cols_to_clean
keep_cols = [c for c in keep_cols if c in df.columns]
df = df[keep_cols]

# Chuyển 'date' về dạng thời gian
df['date'] = pd.to_datetime(df['date'], errors='coerce')

# Loại bỏ dòng lỗi hoặc thiếu dữ liệu
df = df.dropna(subset=['date', 'close']).reset_index(drop=True)

# ==== 4. Lưu ra file CSV sạch ====
df.to_csv("clean_stock.csv", index=False, encoding='utf-8-sig')

print("✅ Đã làm sạch và lưu dữ liệu thành công -> clean_stock.csv")
print("Số cột giữ lại:", len(df.columns))
print("Tên cột:", df.columns.tolist())
