# ==========================================
# 🧩 1. IMPORT THƯ VIỆN
# ==========================================
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# ==========================================
# 🧩 2. ĐỌC & TIỀN XỬ LÝ DỮ LIỆU
# ==========================================
df = pd.read_csv("clean_stock.csv")  # thay bằng đường dẫn file bạn

# Xóa cột trùng
df = df.loc[:,~df.columns.duplicated()]

# Giữ các cột quan trọng
keep_cols = [
    'date','open','high','low','close','volume','value_match',
    '3. Doanh thu thuần về bán hàng và cung cấp dịch vụ',
    '5. Lợi nhuận gộp về bán hàng và cung cấp dịch vụ',
    '11. Lợi nhuận thuần từ hoạt động kinh doanh',
    '15. Tổng lợi nhuận kế toán trước thuế',
    '18. Lợi nhuận sau thuế thu nhập doanh nghiệp',
    '19. Lãi cơ bản trên cổ phiếu (*)'
]
df = df[keep_cols].copy()

# Chuyển kiểu dữ liệu
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')
df = df.fillna(method='ffill').fillna(0)

# ==========================================
# 🧩 3. TÍNH CÁC CHỈ BÁO KỸ THUẬT
# ==========================================
def calc_RSI(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calc_MACD(series, short=12, long=26, signal=9):
    ema_short = series.ewm(span=short, adjust=False).mean()
    ema_long = series.ewm(span=long, adjust=False).mean()
    macd = ema_short - ema_long
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return macd - signal_line

def calc_Bollinger(series, window=20):
    ma = series.rolling(window).mean()
    std = series.rolling(window).std()
    upper = ma + 2*std
    lower = ma - 2*std
    return ma, upper, lower

df['MA5'] = df['close'].rolling(window=5).mean()
df['MA10'] = df['close'].rolling(window=10).mean()
df['RSI'] = calc_RSI(df['close'])
df['MACD'] = calc_MACD(df['close'])
_, df['BB_upper'], df['BB_lower'] = calc_Bollinger(df['close'])
df = df.fillna(method='bfill')

# ==========================================
# 🧩 4. TẠO NHÃN DỰ ĐOÁN SAU 3 NGÀY
# ==========================================
df['Target_Close'] = df['close'].shift(-3)
df = df.dropna()

# Lưu lại processed
df.to_csv("processed_stock.csv", index=False)
print("✅ Processed data saved to processed_stock.csv")

# ==========================================
# 🧩 5. TẠO DỮ LIỆU TRAIN/TEST
# ==========================================
feature_cols = [c for c in df.columns if c not in ['date','Target_Close']]
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df[feature_cols])

target = df['Target_Close'].values.reshape(-1,1)
target_scaler = MinMaxScaler()
target_scaled = target_scaler.fit_transform(target)

def create_sequences(X, y, lookback=30):
    Xs, ys = [], []
    for i in range(len(X)-lookback):
        Xs.append(X[i:i+lookback])
        ys.append(y[i+lookback])
    return np.array(Xs), np.array(ys)

lookback = 30
X, y = create_sequences(scaled, target_scaled, lookback)

split = int(len(X)*0.7)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# ==========================================
# 🧩 6. ĐỊNH NGHĨA MÔ HÌNH GRU + LSTM
# ==========================================
class HybridGRULSTM(nn.Module):
    def __init__(self, n_features, hidden_size=64, num_layers=2):
        super(HybridGRULSTM, self).__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.gru = nn.GRU(n_features, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size*2, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        gru_out, _ = self.gru(x)
        combined = torch.cat((lstm_out[:, -1, :], gru_out[:, -1, :]), dim=1)
        out = self.fc(combined)
        return out

model = HybridGRULSTM(n_features=X_train.shape[2])
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ==========================================
# 🧩 7. HUẤN LUYỆN MÔ HÌNH
# ==========================================
epochs = 50
train_losses = []

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    output = model(X_train)
    loss = criterion(output, y_train)
    loss.backward()
    optimizer.step()
    train_losses.append(loss.item())

    if (epoch+1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {loss.item():.6f}")

# ==========================================
# 🧩 8. ĐÁNH GIÁ MÔ HÌNH
# ==========================================
model.eval()
with torch.no_grad():
    pred = model(X_test)

pred = target_scaler.inverse_transform(pred.numpy())
y_true = target_scaler.inverse_transform(y_test.numpy())

rmse = np.sqrt(mean_squared_error(y_true, pred))
mae = mean_absolute_error(y_true, pred)
print(f"\n📊 RMSE: {rmse:.4f}")
print(f"📊 MAE: {mae:.4f}\n")

# ==========================================
# 🧩 9. VẼ BIỂU ĐỒ
# ==========================================
plt.figure(figsize=(12,6))
plt.plot(y_true, label="Giá thực tế")
plt.plot(pred, label="Dự đoán (GRU+LSTM)", linestyle='--')
plt.title("Dự đoán giá cổ phiếu sau 3 ngày")
plt.xlabel("Thời gian (test set)")
plt.ylabel("Giá Close (VNĐ)")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8,4))
plt.plot(train_losses, label="Train Loss")
plt.title("Biểu đồ Loss theo Epochs")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.show()

# ==========================================
# 🧩 10. IN RA 5 GIÁ DỰ ĐOÁN GẦN NHẤT
# ==========================================
print("🔮 Dự đoán giá cổ phiếu sau 3 ngày:")

# Lấy phần test tương ứng với dữ liệu thật và dự đoán
test_dates = df['date'].iloc[split + lookback:].reset_index(drop=True)
y_true_series = y_true[-len(test_dates):]
pred_series = pred[-len(test_dates):]

# In 5 kết quả gần nhất
for i in range(-5, 0):
    current_date = test_dates.iloc[i - 3] if i - 3 >= 0 else test_dates.iloc[0]
    future_date = test_dates.iloc[i] if i < len(test_dates) else test_dates.iloc[-1]
    print(f"Giá hiện tại ngày {current_date.date()} = {y_true_series[i-3][0]:.2f} "
          f"→ Dự đoán 3 ngày sau ({future_date.date()}) = {pred_series[i][0]:.2f}")
