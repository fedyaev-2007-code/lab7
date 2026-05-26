import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# --- Глобальные переменные ---
base_source = None      # Исходные данные
filtered_set = None     # Данные после препроцессинга
main_graph = plt.Figure(figsize=(9, 5.5), dpi=100)
main_canvas = None
active_mode = "line"    # Текущий график

# Переменные для интерфейса
val_branch = None
val_shift = None
val_stat = None
val_smooth = None
val_step = None

def data_refining():
    # Этап 2: Предобработка и Feature Engineering
    global base_source
    ds = base_source.copy()
    
    # 1. Фильтрация по условию (Вариант 25: err_r < 0.1)
    ds = ds.query("err_r < 0.1").copy()
    
    # 2. Безопасный расчет признака (orders / cap_pct)
    ds['efficiency'] = ds['orders'] / (ds['cap_pct'] + 1e-5)
    
    # 3. IQR очистка proc_t по филиалам
    def group_limiter(g):
        low, high = g['proc_t'].quantile([0.25, 0.75])
        gap = high - low
        return g['proc_t'].clip(low - 1.5*gap, high + 1.5*gap)

    ds['proc_t'] = ds.groupby("branch", group_keys=False).apply(group_limiter)
    
    # 4. Оптимизация категорий
    for c in ("branch", "cargo_cat", "work_shift"):
        ds[c] = ds[c].astype("category")
    
    return ds

def get_filtered_data(df):
    # Динамическая селекция данных (df.query)
    b, s = val_branch.get(), val_shift.get()
    q = []
    if b != "Все": q.append(f"branch == '{b}'")
    if s != "Все": q.append(f"work_shift == '{s}'")
    return df.query(" and ".join(q)) if q else df

# --- Блок рендеринга графиков (Seaborn) ---

def draw_line():
    # Линейный график: resample (агрегация по времени) + rolling (сглаживание)
    main_graph.clear()
    subset = get_filtered_data(filtered_set)
    if subset.empty: return

    # Агрегация по времени (resample) и выбор функции (agg)
    ts = subset.set_index("op_date")["orders"].resample(val_step.get()).agg(val_stat.get()).dropna()
    
    # Сглаживание (rolling)
    if val_smooth.get():
        ts = ts.rolling(window=3, min_periods=1).mean()
        
    ax = main_graph.add_subplot(111)
    sns.lineplot(x=ts.index, y=ts.values, ax=ax, color='#1E8449', marker='s')
    ax.set_title(f"Тренд заказов (Агрегация: {val_stat.get()})")
    finalize_plot()

def draw_bar():
    # Столбчатый график: использование pivot_table и melt
    main_graph.clear()
    subset = get_filtered_data(filtered_set)
    if subset.empty: return

    # Трансформация через pivot_table
    piv = subset.pivot_table(index="branch", columns="work_shift", values="proc_t", 
                             aggfunc=val_stat.get(), observed=True)
    # Преобразование через melt
    flat = piv.reset_index().melt(id_vars="branch")
    
    ax = main_graph.add_subplot(111)
    sns.barplot(data=flat, x="branch", y="value", hue="work_shift", ax=ax, palette="muted")
    ax.set_ylabel("Время обработки")
    finalize_plot()

def draw_dist():
    # Гистограмма распределения: использование биннинга pd.cut
    main_graph.clear()
    subset = get_filtered_data(filtered_set)
    if subset.empty: return
    
    # Биннинг (pd.cut)
    subset["load_level"] = pd.cut(subset["cap_pct"], bins=3, labels=["Низкая", "Средняя", "Пиковая"])
    
    ax = main_graph.add_subplot(111)
    sns.countplot(data=subset, x="load_level", hue="cargo_cat", ax=ax, palette="Set2")
    finalize_plot()

def draw_heat():
    # Тепловая карта заказов: использование pivot_table
    main_graph.clear()
    subset = get_filtered_data(filtered_set)
    if subset.empty: return
    
    matrix = subset.pivot_table(index="cargo_cat", columns="branch", values="orders", 
                                aggfunc="sum", observed=True)
    
    ax = main_graph.add_subplot(111)
    sns.heatmap(matrix, annot=True, fmt=".0f", cmap="YlOrBr", ax=ax)
    ax.set_title("Карта интенсивности заказов")
    finalize_plot()

def finalize_plot():
    main_graph.tight_layout()
    main_canvas.draw_idle()

# --- Логика управления ---

def set_view(name):
    global active_mode
    active_mode = name
    refresh()

def refresh(*args):
    renderers = {"line": draw_line, "bar": draw_bar, "dist": draw_dist, "heat": draw_heat}
    renderers[active_mode]()

def export_img():
    path = filedialog.asksaveasfilename(defaultextension=".png", 
                                         filetypes=[("PNG Image", "*.png"), ("PDF", "*.pdf")])
    if path:
        main_graph.savefig(path, dpi=300)
        messagebox.showinfo("Система", f"График сохранен в {path}")

# --- Инициализация интерфейса ---

def start_dashboard():
    global base_source, filtered_set, main_canvas, val_branch, val_shift, val_stat, val_smooth, val_step
    
    base_source = pd.read_csv("dashboard_data_v25.csv", parse_dates=["op_date"])
    
    win = tk.Tk()
    win.title("Logistics Dashboard v25")
    win.geometry("1150x800")
    win.configure(bg="#f8f9fa")

    # Переменные Tkinter
    val_branch = tk.StringVar(value="Все")
    val_shift = tk.StringVar(value="Все")
    val_stat = tk.StringVar(value="mean")
    val_step = tk.StringVar(value="D")
    val_smooth = tk.BooleanVar(value=False)

    # Верхний тулбар
    toolbar_frame = tk.Frame(win, bg="#343a40", pady=10)
    toolbar_frame.pack(fill=tk.X)
    
    ttk.Label(toolbar_frame, text="Филиал:", foreground="white", background="#343a40").pack(side=tk.LEFT, padx=5)
    branch_box = ttk.Combobox(toolbar_frame, textvariable=val_branch, state="readonly", width=12,
                               values=["Все"] + sorted(base_source["branch"].unique().tolist()))
    branch_box.pack(side=tk.LEFT, padx=5)
    branch_box.bind("<<ComboboxSelected>>", refresh)

    # Радио-переключатели агрегации
    for label, mode in [("Среднее", "mean"), ("Сумма", "sum")]:
        tk.Radiobutton(toolbar_frame, text=label, variable=val_stat, value=mode, 
                       command=refresh, bg="#343a40", fg="white", selectcolor="#212529").pack(side=tk.LEFT, padx=5)

    tk.Checkbutton(toolbar_frame, text="Smooth", variable=val_smooth, 
                   command=refresh, bg="#343a40", fg="white", selectcolor="#212529").pack(side=tk.LEFT, padx=10)

    # Область рисования
    canvas_frame = tk.Frame(win, bg="white", bd=1, relief=tk.SOLID)
    canvas_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    main_canvas = FigureCanvasTkAgg(main_graph, master=canvas_frame)
    main_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    nav = NavigationToolbar2Tk(main_canvas, canvas_frame)
    nav.update()

    # Нижний блок кнопок
    bottom_panel = tk.Frame(win, pady=10)
    bottom_panel.pack(fill=tk.X)
    
    btn_list = [("Тренд", "line"), ("Регионы", "bar"), ("Загрузка", "dist"), ("Матрица", "heat")]
    for t, m in btn_list:
        tk.Button(bottom_panel, text=t, command=lambda v=m: set_view(v), width=15).pack(side=tk.LEFT, padx=10)

    tk.Button(bottom_panel, text="💾 Сохранить", command=export_img, bg="#28a745", fg="white").pack(side=tk.RIGHT, padx=20)

    filtered_set = data_refining()
    draw_line()
    win.mainloop()

if __name__ == "__main__":
    start_dashboard()