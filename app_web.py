import dash
from dash import dcc, html, dash_table, Input, Output, State, ctx
import dash_bootstrap_components as dbc
import plotly.graph_objs as go
import pandas as pd
import numpy as np
import datetime
import logging

import database
from data_generator import simulate_conveyor_data
from ml_engine import MLEngine
from config import COLORS, CLASS_MAP

engine = MLEngine()
stream = simulate_conveyor_data(duration_hours=5).iterrows()
plot_x, plot_fe_raw, plot_fe_smooth = [], [], []

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY], suppress_callback_exceptions=True)
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            .form-control, .input-group-text, .dash-input {
                background-color: #2c3e50 !important;
                color: white !important;
                border: 1px solid #4a5d70 !important;
            }
            .rc-slider-tooltip-inner {
                background-color: #34495e !important;
                color: white !important;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>{%config%}{%scripts%}{%renderer%}</footer>
    </body>
</html>
'''
app.title = "АСУ ТП: Умный Конвейер"

app.layout = dbc.Container([
    dcc.Interval(id='interval-update', interval=1000, n_intervals=0, disabled=True),

    html.H2("Информационная система распознавания руды", className="text-center my-3 text-light"),

    dbc.Tabs([
        dbc.Tab(label="🖥 Мониторинг (Real-Time)", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("УПРАВЛЕНИЕ"),
                        dbc.CardBody([
                            dbc.Button("▶ ПУСК", id="btn-start", color="success", className="w-100 mb-2"),
                            dbc.Button("■ СТОП", id="btn-stop", color="danger", className="w-100 mb-4"),

                            html.Div([
                                html.Label("Искусственный шум: ", style={'color': 'white'}),
                                html.Span(id="noise-val-display", className="h5 text-warning fw-bold")
                            ]),
                            dcc.Slider(0, 40, 1, value=0, id='slider-noise',
                                       marks={i: {'label': str(i), 'style': {'color': 'white'}} for i in range(0, 41, 10)}),

                            html.Div([
                                html.Label("Задержка цикла: ", style={'color': 'white'}),
                                html.Span(id="speed-val-display", className="h5 text-warning fw-bold")
                            ], className="mt-4"),
                            dcc.Slider(100, 2000, 100, value=1000, id='slider-speed',
                                       marks={
                                           100: {'label': 'Быстро', 'style': {'color': 'white'}},
                                           1000: {'label': '1с', 'style': {'color': 'white'}},
                                           2000: {'label': 'Медл.', 'style': {'color': 'white'}}
                                       }),
                        ])
                    ])
                ], width=3),

                dbc.Col([
                    dbc.Row([
                        dbc.Col(html.Div(id="kpi-status", children="ОСТАНОВЛЕН",
                                         className="h3 text-center p-3 bg-secondary rounded text-white")),
                        dbc.Col(html.Div(id="kpi-conf", children="Уверенность: --%",
                                         className="h3 text-center p-3 bg-info rounded text-white")),
                        dbc.Col(html.Div(id="kpi-moist", children="Влага: --%",
                                         className="h4 text-center p-3 bg-dark rounded text-white")),
                        dbc.Col(html.Div(id="kpi-load", children="Нагрузка: -- т/ч",
                                         className="h4 text-center p-3 bg-dark rounded text-white")),
                    ]),
                    html.Div(id="conveyor-visual", className="d-flex my-2",
                             style={"height": "30px", "overflow": "hidden", "backgroundColor": "#34495e"}),
                    dcc.Graph(id="main-graph", style={"height": "350px"}),
                    dash_table.DataTable(
                        id='main-table',
                        columns=[
                            {"name": "Время", "id": "time"}, {"name": "Fe (Сырое)", "id": "fe_raw"},
                            {"name": "Fe (Сглаж)", "id": "fe_smooth"}, {"name": "Сорт", "id": "pred"},
                            {"name": "Уверенность", "id": "conf"}, {"name": "Рекомендация", "id": "action"}
                        ],
                        data=[], page_size=5, style_table={'overflowX': 'auto'},
                        style_header={'backgroundColor': '#2c3e50', 'color': 'white'},
                        style_cell={'backgroundColor': '#34495e', 'color': 'white', 'textAlign': 'center'}
                    )
                ], width=9)
            ])
        ]),

        dbc.Tab(label="⚙️ Окно и Признаки", children=[
            dbc.Row(className="mt-3", children=[
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Буфер скользящего окна"),
                        dbc.CardBody([
                            html.Pre(id="window-text", style={"color": "#2ecc71", "fontSize": "16px"})
                        ])
                    ])
                ], width=4),
                dbc.Col([
                    dcc.Graph(id="feature-graph", style={"height": "500px"})
                ], width=8)
            ])
        ]),

        dbc.Tab(label="🗄 БД и Коррекция", children=[
            dbc.Row([
                dbc.Col([
                    html.H4("История распознавания и Ручная коррекция (Human-in-the-loop)",
                            className="mt-3 text-light"),
                    html.P("Укажите правильный сорт руды в колонке 'ИСТИННЫЙ СОРТ' и нажмите Сохранить.",
                           className="text-light"),
                    dbc.Button("🔄 ОБНОВИТЬ ТАБЛИЦУ БД", id="btn-refresh-db", color="info", className="mb-3 me-3"),
                    dbc.Button("💾 СОХРАНИТЬ ИСПРАВЛЕНИЯ", id="btn-save-db", color="warning", className="mb-3"),
                    html.Div(id="db-msg", className="text-success fw-bold mb-2"),
                    dash_table.DataTable(
                        id='db-table',
                        columns=[
                            {"name": "ID", "id": "id", "editable": False},
                            {"name": "Время", "id": "timestamp", "editable": False},
                            {"name": "Fe Raw", "id": "fe_raw", "editable": False},
                            {"name": "Fe Smooth", "id": "fe_smooth", "editable": False},
                            {"name": "Прогноз ML", "id": "predicted_class", "editable": False},
                            {"name": "Уверенность %", "id": "confidence", "editable": False},
                            {"name": "ИСТИННЫЙ СОРТ", "id": "actual_class", "editable": True}
                            # <--- СЮДА ОПЕРАТОР ВПИСЫВАЕТ ПРАВКИ
                        ],
                        data=[], page_size=15, style_table={'overflowX': 'auto'},
                        style_header={'backgroundColor': '#2c3e50', 'color': 'white'},
                        style_cell={'backgroundColor': '#34495e', 'color': 'white', 'textAlign': 'center'}
                    )
                ])
            ])
        ]),

        # ---------------- ВКЛАДКА 3: ОТЧЕТЫ И ЭКСПОРТ ----------------
        dbc.Tab(label="📈 Отчеты", children=[
            dbc.Row(className="mt-4", children=[
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Генерация отчета за период"),
                        dbc.CardBody([
                            html.Label("От (ГГГГ-ММ-ДД ЧЧ:ММ:СС):"),
                            dbc.Input(id="input-start", value="2025-05-20 00:00:00", type="text", className="mb-3"),
                            html.Label("До (ГГГГ-ММ-ДД ЧЧ:ММ:СС):"),
                            dbc.Input(id="input-end", value="2025-05-21 23:59:59", type="text", className="mb-4"),
                            dbc.Button("📊 Скачать Excel", id="btn-export", color="success", className="w-100"),
                            dcc.Download(id="download-excel")
                        ])
                    ])
                ], width=4)
            ])
        ])
    ])
], fluid=True)



@app.callback(
    Output('interval-update', 'disabled'),
    Output('interval-update', 'interval'),
    Input('btn-start', 'n_clicks'),
    Input('btn-stop', 'n_clicks'),
    Input('slider-speed', 'value'),
    prevent_initial_call=True
)
def control_timer(start_clicks, stop_clicks, speed):
    trigger = ctx.triggered_id
    if trigger == 'btn-start':
        return False, speed  # Запустить таймер
    elif trigger == 'btn-stop':
        return True, speed  # Оставновить таймер
    return dash.no_update, speed  # Если дернули ползунок скорости

@app.callback(
    Output("kpi-status", "children"), Output("kpi-status", "style"),
    Output("kpi-conf", "children"), Output("kpi-moist", "children"), Output("kpi-load", "children"),
    Output("main-graph", "figure"), Output("conveyor-visual", "children"),
    Output("main-table", "data"), Output("window-text", "children"), Output("feature-graph", "figure"),
    Input("interval-update", "n_intervals"),
    State("slider-noise", "value"),
    State("main-table", "data"), State("conveyor-visual", "children")
)
def update_system(n, noise_level, table_data, conveyor_blocks):
    global plot_x, plot_fe_raw, plot_fe_smooth

    if table_data is None: table_data = []
    if conveyor_blocks is None: conveyor_blocks = []

    try:
        idx, row = next(stream)
        current_time = row['Timestamp'].strftime('%H:%M:%S')

        raw_fe = row['Fe_Sensor'] + np.random.normal(0, noise_level / 2)
        raw_sio2 = row['SiO2_Sensor'] + np.random.normal(0, noise_level / 2)
        moist, load = row['Moisture'], row['Belt_Load']

        res = engine.process_data(raw_fe, raw_sio2, row['Al2O3_Sensor'], moist, load, row['Target_Class'])

        if res['status'] == 'БУФЕРИЗАЦИЯ...':
            window_text = f"Накопление данных...\nFe в буфере:\n{[round(x, 1) for x in engine.buffer_fe]}"
            return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update, window_text, dash.no_update

        action = "ОСТАНОВКА" if res['is_anomaly'] else "Увеличить воду" if res['pred_idx'] == 0 else "Штатный режим" if \
        res['pred_idx'] == 1 else "Снизить подачу"
        color = "#e74c3c" if res['is_anomaly'] else COLORS.get(res['pred_idx'], "#95a5a6")

        status_text = "АНОМАЛИЯ!" if res['is_anomaly'] else res['pred_class']
        status_style = {"backgroundColor": color, "color": "white"}

        database.insert_log(row['Timestamp'].strftime('%Y-%m-%d %H:%M:%S'), res['fe_raw'], res['fe_smooth'],
                            res['sio2_smooth'], res['pred_class'], res['confidence'], res['is_anomaly'],
                            res['accuracy'])

        new_row = {"time": current_time, "fe_raw": f"{res['fe_raw']:.1f}", "fe_smooth": f"{res['fe_smooth']:.1f}",
                   "pred": res['pred_class'], "conf": f"{res['confidence']:.1f}%", "action": action}
        table_data.insert(0, new_row)
        if len(table_data) > 5: table_data.pop()

        conveyor_blocks.insert(0, html.Div(
            style={"minWidth": "20px", "height": "30px", "backgroundColor": color, "border": "1px solid black"}))
        if len(conveyor_blocks) > 40: conveyor_blocks.pop()

        plot_x.append(current_time);
        plot_fe_raw.append(res['fe_raw']);
        plot_fe_smooth.append(res['fe_smooth'])
        if len(plot_x) > 60: plot_x.pop(0); plot_fe_raw.pop(0); plot_fe_smooth.pop(0)

        fig_main = go.Figure()
        fig_main.add_trace(go.Scatter(x=plot_x, y=plot_fe_raw, mode='lines', name='Сырой сигнал',
                                      line=dict(color='gray', dash='dash')))
        fig_main.add_trace(
            go.Scatter(x=plot_x, y=plot_fe_smooth, mode='lines', name='ML Фильтр', line=dict(color='#e74c3c', width=3)))
        fig_main.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=30, b=20), yaxis=dict(range=[10, 80]))

        fig_feat = go.Figure()
        fig_feat.add_vrect(x0=15, x1=28, fillcolor="#e74c3c", opacity=0.2, layer="below", line_width=0)
        fig_feat.add_vrect(x0=28, x1=36, fillcolor="#f1c40f", opacity=0.2, layer="below", line_width=0)
        fig_feat.add_vrect(x0=36, x1=65, fillcolor="#2ecc71", opacity=0.2, layer="below", line_width=0)
        fig_feat.add_trace(go.Scatter(x=[res['fe_smooth']], y=[res['sio2_smooth']], mode='markers+text',
                                      marker=dict(size=15, color='white', line=dict(width=2, color='black')),
                                      text=[f"ТЕКУЩАЯ РУДА"], textposition="top center", showlegend=False))
        fig_feat.update_layout(template="plotly_dark", title="Карта состава: Железо vs Кремний", xaxis_title="Fe (%)",
                               yaxis_title="SiO2 (%)", xaxis=dict(range=[15, 65]), yaxis=dict(range=[5, 80]))

        window_text = f"ТЕКУЩИЙ БУФЕР (N=6):\nFe: {[round(x, 1) for x in engine.buffer_fe]}\nSi: {[round(x, 1) for x in engine.buffer_sio2]}\n\nИТОГ ФИЛЬТРАЦИИ:\nСреднее Fe: {res['fe_smooth']:.2f}%\nСреднее SiO2: {res['sio2_smooth']:.2f}%\nRatio: {(res['sio2_smooth'] / (res['fe_smooth'] + 0.001)):.2f}"

        return status_text, status_style, f"Уверенность: {res['confidence']:.1f}%", f"Влага: {moist:.1f}%", f"Нагрузка: {load:.0f} т/ч", fig_main, conveyor_blocks, table_data, window_text, fig_feat

    except StopIteration:
        return "ДАННЫЕ ЗАКОНЧИЛИСЬ", {"backgroundColor": "gray",
                                      "color": "white"}, dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update


@app.callback(Output("noise-val-display", "children"), Input("slider-noise", "value"))
def update_noise_lbl(val): return f"{val}%"

@app.callback(Output("speed-val-display", "children"), Input("slider-speed", "value"))
def update_speed_lbl(val): return f"{val} мс"

@app.callback(
    Output("db-table", "data"),
    Input("btn-refresh-db", "n_clicks")
)
def update_db_table(n):
    try:
        df = database.get_recent_logs(50)

        if df is None or df.empty:
            print("Таблица БД: данных пока нет.")
            return []

        if 'timestamp' in df.columns:
            df['timestamp'] = df['timestamp'].astype(str)

        df = df.fillna("")

        if 'fe_raw' in df.columns:
            df['fe_raw'] = df['fe_raw'].round(1)
        if 'fe_smooth' in df.columns:
            df['fe_smooth'] = df['fe_smooth'].round(1)
        if 'confidence' in df.columns:
            df['confidence'] = df['confidence'].round(1)

        print(f"Таблица БД: успешно загружено {len(df)} строк.")
        return df.to_dict('records')

    except Exception as e:
        print(f"КРИТИЧЕСКАЯ ОШИБКА В ТАБЛИЦЕ БД: {e}")
        return []

@app.callback(
    Output("db-msg", "children"),
    Input("btn-save-db", "n_clicks"),
    State("db-table", "data"),
    prevent_initial_call=True
)
def save_corrections(n_clicks, table_data):
    if not table_data: return ""
    updated_count = 0
    for row in table_data:
        act = row.get('actual_class')
        if act and str(act).strip() != "" and str(act).strip() != "None":
            database.update_actual_class(row['id'], str(act).strip())
            updated_count += 1
    return f"✅ Успешно сохранено {updated_count} корректировок в MySQL!"


@app.callback(Output("download-excel", "data"), Input("btn-export", "n_clicks"), State("input-start", "value"),
              State("input-end", "value"), prevent_initial_call=True)
def export_excel(n, start, end):
    conn = database.get_db_connection()
    df = pd.read_sql(f"SELECT * FROM system_logs WHERE timestamp >= '{start}' AND timestamp <= '{end}'", conn)
    conn.close()
    return dcc.send_data_frame(df.to_excel, "Ore_Report.xlsx", index=False)

@app.callback(Output("noise-val-display", "children"), Input("slider-noise", "value"))
def update_noise_lbl(val):
    return f"{val}%"

@app.callback(Output("speed-val-display", "children"), Input("slider-speed", "value"))
def update_speed_lbl(val):
    return f"{val} мс"

if __name__ == "__main__":
    database.init_db()
    app.run(debug=False, port=8050)