import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import logging
import database
from data_generator import simulate_conveyor_data
from ml_engine import MLEngine
from config import COLORS, CLASS_MAP
import os


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("АСУ ТП: Распознавание сортов руды (Индустрия 4.0)")
        self.geometry("1600x950")

        self.is_running = False
        self.engine = MLEngine()
        self.stream = simulate_conveyor_data(duration_hours=2).iterrows()
        self.plot_x, self.plot_fe_raw, self.plot_fe_smooth = [], [], []

        self.backup_timer = 1800000  # 30 минут

        self.setup_ui()
        self.after(self.backup_timer, self.auto_backup)
        logging.info("Приложение АРМ запущено.")

    def auto_backup(self):
        database.backup_database()
        self.after(self.backup_timer, self.auto_backup)

    def setup_ui(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_monitor = tk.Frame(self.notebook, bg="#1e272e")
        self.tab_db = tk.Frame(self.notebook, bg="#2c3e50")
        self.tab_analytics = tk.Frame(self.notebook, bg="#2c3e50")

        self.notebook.add(self.tab_monitor, text="🖥 Мониторинг (Real-Time)")
        self.notebook.add(self.tab_db, text="🗄 БД и Коррекция")
        self.notebook.add(self.tab_analytics, text="📈 Отчеты и Системный лог")

        self.tab_model_params = tk.Frame(self.notebook, bg="#2c3e50")
        self.notebook.add(self.tab_model_params, text="⚙️ Окно и Признаки")

        self.build_monitor_tab()
        self.build_db_tab()
        self.build_analytics_tab()
        self.build_model_params_tab()

    def build_monitor_tab(self):
        left_panel = tk.Frame(self.tab_monitor, bg="#2c3e50", width=300)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        tk.Label(left_panel, text="УПРАВЛЕНИЕ", font=("Arial", 16, "bold"), bg="#2c3e50", fg="white").pack(pady=10)
        self.btn_start = tk.Button(left_panel, text="▶ ПУСК", bg="#2ecc71", fg="white", font=("Arial", 12, "bold"),
                                   command=self.start)
        self.btn_start.pack(fill=tk.X, padx=20, pady=5)
        self.btn_stop = tk.Button(left_panel, text="■ СТОП", bg="#e74c3c", fg="white", font=("Arial", 12, "bold"),
                                  command=self.stop, state=tk.DISABLED)
        self.btn_stop.pack(fill=tk.X, padx=20, pady=5)

        tk.Label(left_panel, text="Искусственный шум (%)", bg="#2c3e50", fg="white").pack(pady=(20, 0))
        self.noise_slider = tk.Scale(left_panel, from_=0, to=40, orient=tk.HORIZONTAL, bg="#2c3e50", fg="white",
                                     highlightthickness=0, command=self.log_noise)
        self.noise_slider.pack(fill=tk.X, padx=20)

        tk.Label(left_panel, text="Задержка цикла (мс)", bg="#2c3e50", fg="white").pack(pady=(10, 0))
        self.speed_slider = tk.Scale(left_panel, from_=100, to=2000, resolution=100, orient=tk.HORIZONTAL, bg="#2c3e50",
                                     fg="white", highlightthickness=0)
        self.speed_slider.set(800)
        self.speed_slider.pack(fill=tk.X, padx=20)

        right_panel = tk.Frame(self.tab_monitor, bg="#1e272e")
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, pady=10, padx=10)

        dash_frame = tk.Frame(right_panel, bg="#1e272e")
        dash_frame.pack(fill=tk.X)

        self.lbl_time = tk.Label(dash_frame, text="00:00:00", font=("Consolas", 20), bg="#1e272e", fg="#bdc3c7")
        self.lbl_time.pack(side=tk.LEFT, padx=10)

        self.lbl_status = tk.Label(dash_frame, text="ОСТАНОВЛЕН", font=("Arial", 20, "bold"), bg="#1e272e",
                                   fg="#e74c3c")
        self.lbl_status.pack(side=tk.LEFT, padx=20)

        self.lbl_moisture = tk.Label(dash_frame, text="Влага: --%", font=("Arial", 14), bg="#1e272e", fg="#3498db")
        self.lbl_moisture.pack(side=tk.RIGHT, padx=10)

        self.lbl_load = tk.Label(dash_frame, text="Нагрузка: -- т/ч", font=("Arial", 14), bg="#1e272e", fg="#e67e22")
        self.lbl_load.pack(side=tk.RIGHT, padx=10)

        ml_frame = tk.Frame(right_panel, bg="#1e272e")
        ml_frame.pack(fill=tk.X, pady=5)

        self.lbl_conf = tk.Label(ml_frame, text="Уверенность ML: --%", font=("Arial", 12), bg="#1e272e", fg="#9b59b6")
        self.lbl_conf.pack(side=tk.LEFT, padx=10)

        self.lbl_acc = tk.Label(ml_frame, text="Точность (100 шагов): --%", font=("Arial", 12), bg="#1e272e",
                                fg="#1abc9c")
        self.lbl_acc.pack(side=tk.LEFT, padx=20)

        self.cv_canvas = tk.Canvas(right_panel, height=30, bg="#34495e", highlightthickness=0)
        self.cv_canvas.pack(fill=tk.X, pady=5)
        self.cv_blocks = []

        plot_frame = tk.Frame(right_panel, bg="#2f3640")
        plot_frame.pack(fill=tk.X, pady=10)
        self.fig, self.ax = plt.subplots(figsize=(10, 3.2), dpi=100)
        self.fig.patch.set_facecolor('#2f3640')
        self.ax.set_facecolor('#2f3640')
        self.ax.tick_params(colors='white')
        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas_plot.get_tk_widget().pack(fill=tk.X)

        toolbar = NavigationToolbar2Tk(self.canvas_plot, plot_frame)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)

        cols = ('Time', 'Fe Raw', 'Fe Smooth', 'Moist', 'Load', 'ML Predict', 'Conf %', 'Action')
        self.tv_monitor = ttk.Treeview(right_panel, columns=cols, show='headings', height=8)
        for col in cols:
            self.tv_monitor.heading(col, text=col)
            self.tv_monitor.column(col, anchor=tk.CENTER, width=80)
        self.tv_monitor.column('Action', width=150)
        self.tv_monitor.pack(fill=tk.BOTH, expand=True, pady=5)

    def log_noise(self, val):
        if self.is_running:
            logging.info(f"Оператор изменил искусственный шум на {val}%")

    # =========================================================================
    # ВКЛАДКА 2: БД И РУЧНАЯ КОРРЕКЦИЯ
    # =========================================================================
    def build_db_tab(self):
        top_frame = tk.Frame(self.tab_db, bg="#2c3e50")
        top_frame.pack(fill=tk.X, pady=10, padx=20)

        tk.Button(top_frame, text="🔄 ОБНОВИТЬ", bg="#f39c12", command=self.refresh_db).pack(side=tk.LEFT, padx=10)

        corr_frame = tk.LabelFrame(top_frame, text="Ручная коррекция модели (Выбери строку)", bg="#2c3e50", fg="white")
        corr_frame.pack(side=tk.RIGHT, padx=20)
        tk.Label(corr_frame, text="Истинный класс:", bg="#2c3e50", fg="white").pack(side=tk.LEFT, padx=5)
        self.cb_class = ttk.Combobox(corr_frame, values=list(CLASS_MAP.values()), state="readonly")
        self.cb_class.pack(side=tk.LEFT, padx=5)
        tk.Button(corr_frame, text="💾 Сохранить", bg="#27ae60", fg="white", command=self.save_correction).pack(
            side=tk.LEFT, padx=5)

        cols = ('ID', 'Time', 'Fe Raw', 'Fe Smooth', 'Pred Class', 'Conf %', 'Actual Class (Manual)')
        self.tv_db = ttk.Treeview(self.tab_db, columns=cols, show='headings', selectmode="browse")
        for col in cols: self.tv_db.heading(col, text=col); self.tv_db.column(col, anchor=tk.CENTER)
        self.tv_db.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

    def refresh_db(self):
        for row in self.tv_db.get_children(): self.tv_db.delete(row)
        df = database.get_recent_logs(200)
        for _, row in df.iterrows():
            act = row['actual_class'] if row['actual_class'] else ""
            self.tv_db.insert('', tk.END, values=(
            row['id'], row['timestamp'], f"{row['fe_raw']:.1f}", f"{row['fe_smooth']:.1f}", row['predicted_class'],
            f"{row['confidence']:.1f}", act))

    def save_correction(self):
        selected = self.tv_db.selection()
        if not selected: return
        item_id = self.tv_db.item(selected[0])['values'][0]
        new_class = self.cb_class.get()
        if not new_class: return
        database.update_actual_class(item_id, new_class)
        messagebox.showinfo("Успех", "Данные сохранены для переобучения!")
        self.refresh_db()

    # =========================================================================
    # ВКЛАДКА 3: ЭКСПОРТ И ЖУРНАЛ СОБЫТИЙ (СИСТЕМНЫЙ ЛОГ)
    # =========================================================================
    def build_analytics_tab(self):
        # БЛОК 1: Выбор периода и Экспорт
        export_frame = tk.LabelFrame(self.tab_analytics, text="Генерация отчетов за период", bg="#2c3e50", fg="white",
                                     font=("Arial", 12))
        export_frame.pack(fill=tk.X, padx=20, pady=10)

        tk.Label(export_frame, text="От (ГГГГ-ММ-ДД ЧЧ:ММ):", bg="#2c3e50", fg="white").grid(row=0, column=0, padx=10,
                                                                                             pady=10)
        self.ent_start = tk.Entry(export_frame, width=20, font=("Arial", 12))
        self.ent_start.insert(0, "2025-05-20 00:00:00")
        self.ent_start.grid(row=0, column=1)

        tk.Label(export_frame, text="До (ГГГГ-ММ-ДД ЧЧ:ММ):", bg="#2c3e50", fg="white").grid(row=0, column=2, padx=10)
        self.ent_end = tk.Entry(export_frame, width=20, font=("Arial", 12))
        self.ent_end.insert(0, "2025-05-21 23:59:59")
        self.ent_end.grid(row=0, column=3)

        tk.Button(export_frame, text="📊 В EXCEL", bg="#27ae60", fg="white", font=("Arial", 12, "bold"),
                  command=self.export_excel).grid(row=0, column=4, padx=15)
        tk.Button(export_frame, text="📑 В PDF (с графиком)", bg="#c0392b", fg="white", font=("Arial", 12, "bold"),
                  command=self.export_pdf).grid(row=0, column=5, padx=10)

        # Кнопка переобучения
        tk.Button(self.tab_analytics, text="🤖 ЗАПУСТИТЬ ПЕРЕОБУЧЕНИЕ ML НА НОВЫХ ДАННЫХ", bg="#8e44ad", fg="white",
                  font=("Arial", 14, "bold"), command=self.trigger_retrain).pack(pady=15)

        # БЛОК 2: Журнал системных событий
        log_frame = tk.LabelFrame(self.tab_analytics, text="Журнал системных событий (system_events.log)", bg="#2c3e50",
                                  fg="white", font=("Arial", 12))
        log_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        btn_refresh_log = tk.Button(log_frame, text="🔄 Обновить журнал", bg="#f39c12", command=self.refresh_sys_logs)
        btn_refresh_log.pack(anchor=tk.NE, padx=10, pady=5)

        self.txt_logs = tk.Text(log_frame, bg="#1e272e", fg="#2ecc71", font=("Consolas", 11), state=tk.NORMAL)
        self.txt_logs.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.refresh_sys_logs()

    def refresh_sys_logs(self):
        self.txt_logs.delete(1.0, tk.END)
        try:
            if os.path.exists('system_events.log'):
                with open('system_events.log', 'r', encoding='utf-8', errors='replace') as f:
                    lines = f.readlines()
                    # Переворачиваем список, чтобы новые записи были сверху
                    for line in reversed(lines[-50:]):
                        self.txt_logs.insert(tk.END, line)
            else:
                self.txt_logs.insert(tk.END, "Файл логов пока не создан. Запустите конвейер.")
        except Exception as e:
            self.txt_logs.insert(tk.END, f"Критическая ошибка чтения: {e}")

    def trigger_retrain(self):
        success, msg = self.engine.attempt_retrain()
        if success:
            messagebox.showinfo("ML Engine", msg)
        else:
            messagebox.showwarning("ML Engine", msg)

    def export_excel(self):
        start, end = self.ent_start.get(), self.ent_end.get()
        filepath = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel files", "*.xlsx")],
                                                initialfile="Shift_Report.xlsx")
        if not filepath: return
        try:
            conn = database.get_db_connection()
            query = f"SELECT * FROM system_logs WHERE timestamp >= '{start}' AND timestamp <= '{end}'"
            df = pd.read_sql(query, conn)
            conn.close()

            if df.empty:
                messagebox.showwarning("Пусто", "За выбранный период нет данных в БД.")
                return

            df.to_excel(filepath, index=False)
            logging.info(f"Оператор выгрузил отчет Excel за период {start} - {end}")
            self.refresh_sys_logs()
            messagebox.showinfo("Успех", f"Выгружено строк: {len(df)}")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def build_model_params_tab(self):
        # Разделяем вкладку на левую (текст) и правую (график) части
        self.tab_model_params.columnconfigure(1, weight=1)

        # ЛЕВАЯ ЧАСТЬ: Текст
        left_frame = tk.Frame(self.tab_model_params, bg="#2c3e50")
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=20, pady=20)

        frame_text = tk.LabelFrame(left_frame, text="Состав текущего окна", bg="#2c3e50", fg="white",
                                   font=("Arial", 12))
        frame_text.pack(fill=tk.BOTH, expand=True)

        self.lbl_window_info = tk.Label(frame_text, text="Ожидание данных...", font=("Consolas", 11),
                                        bg="#1e272e", fg="#2ecc71", justify=tk.LEFT, padx=15, pady=15)
        self.lbl_window_info.pack(fill=tk.BOTH, expand=True)

        # ПРАВАЯ ЧАСТЬ: График признаков (Fe vs SiO2)
        right_frame = tk.Frame(self.tab_model_params, bg="#2c3e50")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=20, pady=20)

        self.fig_feat, self.ax_feat = plt.subplots(figsize=(6, 5), dpi=100)
        self.fig_feat.patch.set_facecolor('#2c3e50')
        self.ax_feat.set_facecolor('#34495e')

        self.canvas_feat = FigureCanvasTkAgg(self.fig_feat, master=right_frame)
        self.canvas_feat.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def export_pdf(self):
        start, end = self.ent_start.get(), self.ent_end.get()
        filepath = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("PDF files", "*.pdf")],
                                                initialfile="Engineer_Report.pdf")
        if not filepath: return
        try:
            # Получаем данные за период для отрисовки графика в PDF
            conn = database.get_db_connection()
            query = f"SELECT timestamp, fe_raw, fe_smooth FROM system_logs WHERE timestamp >= '{start}' AND timestamp <= '{end}'"
            df = pd.read_sql(query, conn)
            conn.close()

            if df.empty:
                messagebox.showwarning("Пусто", "За выбранный период нет данных в БД.")
                return

            with PdfPages(filepath) as pdf:
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.plot(pd.to_datetime(df['timestamp']), df['fe_raw'], color='gray', alpha=0.5, linestyle='--',
                        label='Сырой сигнал Fe')
                ax.plot(pd.to_datetime(df['timestamp']), df['fe_smooth'], color='red', lw=2, label='Сглаженное Fe')
                ax.set_title(f"Отчет качества руды: {start} - {end}")
                ax.legend()
                plt.xticks(rotation=45)
                plt.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

            logging.info(f"Оператор выгрузил отчет PDF за период {start} - {end}")
            self.refresh_sys_logs()
            messagebox.showinfo("Успех", "PDF отчет с графиком сохранен!")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    # =========================================================================
    # ГЛАВНЫЙ ЦИКЛ
    # =========================================================================
    def start(self):
        self.is_running = True
        logging.info("Оператор ЗАПУСТИЛ конвейер.")
        self.refresh_sys_logs()
        self.btn_start.config(state=tk.DISABLED);
        self.btn_stop.config(state=tk.NORMAL)
        self.update_loop()

    def stop(self):
        self.is_running = False
        logging.info("Оператор ОСТАНОВИЛ конвейер.")
        self.refresh_sys_logs()
        self.btn_start.config(state=tk.NORMAL);
        self.btn_stop.config(state=tk.DISABLED)

    def update_loop(self):
        if not self.is_running: return
        try:
            idx, row = next(self.stream)
            current_time = row['Timestamp'].strftime('%H:%M:%S')

            noise_val = self.noise_slider.get()
            raw_fe = row['Fe_Sensor'] + np.random.normal(0, noise_val / 2)
            raw_sio2 = row['SiO2_Sensor'] + np.random.normal(0, noise_val / 2)
            raw_al2o3, moist, load = row['Al2O3_Sensor'], row['Moisture'], row['Belt_Load']

            res = self.engine.process_data(raw_fe, raw_sio2, raw_al2o3, moist, load, row['Target_Class'])

            # ОБНОВЛЕНИЕ ЧАСОВ (Теперь self.lbl_time точно существует)
            self.lbl_time.config(text=current_time)

            if res['status'] != 'БУФЕРИЗАЦИЯ...':
                action = "ОСТАНОВКА" if res['is_anomaly'] else "Увеличить воду" if res['pred_idx'] == 0 else "Штатный режим" if res['pred_idx'] == 1 else "Снизить подачу"

                # ОБНОВЛЕНИЕ ИНДИКАТОРОВ
                self.lbl_moisture.config(text=f"Влага: {moist:.1f}%")
                self.lbl_load.config(text=f"Нагрузка: {load:.0f} т/ч")

                if res['is_anomaly']:
                    self.lbl_status.config(text="АНОМАЛИЯ ДАТЧИКА", fg="#e74c3c")
                    self.lbl_conf.config(text="Уверенность: 0%")
                    self.draw_conveyor("#95a5a6")
                else:
                    self.lbl_status.config(text=f"СОРТ: {res['pred_class']}", fg=COLORS[res['pred_idx']])
                    self.lbl_conf.config(text=f"Уверенность ML: {res['confidence']:.1f}%")
                    self.lbl_acc.config(text=f"Точность (100): {res['accuracy']:.1f}%")
                    self.draw_conveyor(COLORS[res['pred_idx']])

                # ТЕХНИЧЕСКАЯ ИНФО (4-я вкладка)
                window_text = (
                    f"ДАННЫЕ В ОКНЕ (Fe Raw):\n{[round(x, 1) for x in self.engine.buffer_fe]}\n\n"
                    f"РЕЗУЛЬТАТ ФИЛЬТРАЦИИ:\n"
                    f"Среднее Fe: {res['fe_smooth']:.2f}% | Среднее SiO2: {res['sio2_smooth']:.2f}%\n"
                    f"Силикатный модуль (Ratio): {(res['sio2_smooth'] / (res['fe_smooth'] + 0.001)):.2f}"
                )
                self.lbl_window_info.config(text=window_text)

                # ЗАПИСЬ В БД И ТАБЛИЦУ
                database.insert_log(row['Timestamp'].strftime('%Y-%m-%d %H:%M:%S'),
                                    res['fe_raw'], res['fe_smooth'], res['sio2_smooth'],
                                    res['pred_class'], res['confidence'], res['is_anomaly'], res['accuracy'])

                self.tv_monitor.insert('', 0, values=(current_time, f"{res['fe_raw']:.1f}", f"{res['fe_smooth']:.1f}",
                                                      f"{moist:.1f}", f"{load:.0f}", res['pred_class'],
                                                      f"{res['confidence']:.1f}%", action))
                if len(self.tv_monitor.get_children()) > 15:
                    self.tv_monitor.delete(self.tv_monitor.get_children()[-1])

                # ГРАФИК
                self.plot_x.append(current_time)
                self.plot_fe_raw.append(res['fe_raw'])
                self.plot_fe_smooth.append(res['fe_smooth'])

                if len(self.plot_x) > 60:
                    self.plot_x.pop(0); self.plot_fe_raw.pop(0); self.plot_fe_smooth.pop(0)

                self.ax.clear()
                self.ax.plot(self.plot_x, self.plot_fe_raw, color='gray', ls='--', alpha=0.5, label='Сырой сигнал')
                self.ax.plot(self.plot_x, self.plot_fe_smooth, color='#e74c3c', lw=2, label='ML Фильтр')
                self.ax.set_ylim(5, 85)
                self.ax.set_xticks(self.plot_x[::12])
                self.ax.legend(loc='upper left', fontsize=8)
                self.canvas_plot.draw()

                # --- ОБНОВЛЕНИЕ ГРАФИКА ПРИЗНАКОВ (Fe vs SiO2) ---
                self.ax_feat.clear()
                self.ax_feat.set_title("Карта химического состава (Текущее состояние)", color='white', fontsize=10)

                # Рисуем фоновые зоны (условные границы классов)
                self.ax_feat.axvspan(15, 28, color='#e74c3c', alpha=0.1, label='Зона: Бедная')
                self.ax_feat.axvspan(28, 36, color='#f1c40f', alpha=0.1, label='Зона: Рядовая')
                self.ax_feat.axvspan(36, 65, color='#2ecc71', alpha=0.1, label='Зона: Богатая')

                # Рисуем текущую точку (где мы сейчас)
                curr_fe = res['fe_smooth']
                curr_si = res['sio2_smooth']
                self.ax_feat.scatter(curr_fe, curr_si, color='white', s=150, edgecolors='black', zorder=5)
                self.ax_feat.annotate(f"ТЕКУЩАЯ РУДА\nFe:{curr_fe:.1f}%", (curr_fe, curr_si),
                                      textcoords="offset points", xytext=(0, 10), ha='center', color='white',
                                      fontsize=9)

                self.ax_feat.set_xlabel("Содержание Железа (Fe, %)", color='white')
                self.ax_feat.set_ylabel("Содержание Кремния (SiO2, %)", color='white')
                self.ax_feat.set_xlim(15, 60)
                self.ax_feat.set_ylim(5, 70)
                self.ax_feat.grid(True, alpha=0.2)
                self.ax_feat.tick_params(colors='white')
                self.canvas_feat.draw()

            self.after(self.speed_slider.get(), self.update_loop)

        except StopIteration:
            self.stop()

    def draw_conveyor(self, color):
        if not hasattr(self, 'cv_canvas') or not self.cv_canvas.winfo_exists(): return
        c_width = self.cv_canvas.winfo_width()
        if c_width <= 1: c_width = 1000  # Заплатка для первого кадра

        block_w = 15
        for block in self.cv_blocks:
            self.cv_canvas.move(block, block_w, 0)

        new_block = self.cv_canvas.create_rectangle(0, 0, block_w, 30, fill=color, outline="black")
        self.cv_blocks.insert(0, new_block)

        if len(self.cv_blocks) * block_w > c_width:
            self.cv_canvas.delete(self.cv_blocks.pop())