import numpy as np
import pandas as pd

def build_dataset():
    src_df = pd.read_csv("data.csv")
    src_df = src_df.dropna().reset_index(drop=True)
    
    # Ограничиваем объем для плавности GUI
    if len(src_df) > 20000:
        src_df = src_df.sample(20000, random_state=25).reset_index(drop=True)

    gen = np.random.default_rng(25)

    # Добавляем 4 обязательных признака
    # 1. Дата
    src_df["op_date"] = pd.to_datetime('2024-01-01') + pd.to_timedelta(src_df['ts'] % 1000000, unit='s')
    # 2. Смена
    h = src_df["op_date"].dt.hour
    shifts = pd.Series("Ночь", index=src_df.index)
    shifts[(h >= 6) & (h < 14)] = "Утро"
    shifts[(h >= 14) & (h < 22)] = "День"
    src_df["work_shift"] = shifts
    # 3. Филиал (Регион)
    src_df["branch"] = gen.choice(["Запад", "Восток", "Север", "Юг", "Центр"], size=len(src_df))
    # 4. Категория груза
    src_df["cargo_cat"] = gen.choice(["ТНП", "Опасный", "Хрупкий", "Скоропорт"], size=len(src_df))

    src_df.sort_values("op_date").to_csv("dashboard_data_v25.csv", index=False)
    print("Файл dashboard_data_v25.csv готов.")

if __name__ == "__main__":
    build_dataset()