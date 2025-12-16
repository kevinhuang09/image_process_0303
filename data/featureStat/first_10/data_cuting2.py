import pandas as pd
from sklearn.model_selection import train_test_split

filename = "data112"

# 讀取 CSV
file_path = '113_1.csv'
df = pd.read_csv(file_path)

print(df.head())

# test_size 可自行調整，例如 0.2 = 20% 當作測試集
test_ratio = 0.2

# 使用 stratify 依照 v34 比例切資料
train, test = train_test_split(
    df,
    test_size=test_ratio,
    stratify=df['v34'],  # 依 v34 的比例分層
    random_state=786
)

# 儲存
train.to_csv(f'{filename}_train.csv', index=False)
test.to_csv(f'{filename}_test.csv', index=False)

print("✅ 已依照原始比例成功切成 train / test")
print("比例檢查：")
print("train:", train['v34'].value_counts(normalize=True))
print("test :", test['v34'].value_counts(normalize=True))
print("all  :", df['v34'].value_counts(normalize=True))
