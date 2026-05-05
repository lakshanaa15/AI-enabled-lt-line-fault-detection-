import tkinter as tk
from tkinter import font
import serial
import csv
import time
import numpy as np
import joblib
import threading
from datetime import datetime
from collections import deque
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- CONFIGURATION ---
SERIAL_PORT = 'COM10'
BAUD_RATE = 9600
CSV_FILENAME = 'electrical_data_log.csv'
TIME_STEPS = 5

# --- STYLING (Modern Dark Theme) ---
BG_COLOR = "#121212"          # App Background
CARD_COLOR = "#1E1E1E"        # Sensor Card Background
TEXT_COLOR = "#FFFFFF"        # Main Text
VALUE_COLOR = "#00B0FF"       # Bright Blue for numbers
NORMAL_COLOR = "#00C853"      # Bright Green for Normal Status
ALERT_COLOR = "#D50000"       # Bright Red for Alerts
WARNING_COLOR = "#FFD600"     # Yellow for warnings

# --- ML MODEL LOADING ---
try:
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    ML_AVAILABLE = True
    print("Scikit-Learn Model loaded successfully.")
except Exception as e:
    ML_AVAILABLE = False
    print("Model not found. Using placeholder logic. Please run the training script to generate .pkl files.")

class DashboardApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Electrical System Monitor")
        self.root.geometry("1400x700")
        self.root.configure(bg=BG_COLOR)
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Variables for UI
        self.v_var = tk.StringVar(value="--.-")
        self.i_var = tk.StringVar(value="--.-")
        self.t_var = tk.StringVar(value="--.-")
        self.h_var = tk.StringVar(value="--.-")
        self.status_var = tk.StringVar(value="WAITING FOR DATA...")
        
        # Buffer and state
        self.data_buffer = deque(maxlen=TIME_STEPS)
        self.is_running = True
        self.serial_conn = None

        # History for graphs (last 60 readings)
        HISTORY_LEN = 60
        self.history_v = deque(maxlen=HISTORY_LEN)
        self.history_i = deque(maxlen=HISTORY_LEN)
        self.history_t = deque(maxlen=HISTORY_LEN)
        self.history_h = deque(maxlen=HISTORY_LEN)

        self.initialize_csv()
        self.build_ui()
        self.start_serial_thread()

    def initialize_csv(self):
        with open(CSV_FILENAME, mode='a', newline='') as file:
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow(["Date", "Time", "Voltage(V)", "Current(A)", "Temperature(C)", "Humidity(%)", "Anomaly_Status"])

    def build_ui(self):
        # Fonts
        title_font = font.Font(family="Helvetica", size=24, weight="bold")
        card_title_font = font.Font(family="Helvetica", size=14, weight="bold")
        self.value_font = font.Font(family="Helvetica", size=36, weight="bold")
        self.status_font = font.Font(family="Helvetica", size=20, weight="bold")

        # Top Header
        header = tk.Label(self.root, text="TL FAULT MONITOR", bg=BG_COLOR, fg=TEXT_COLOR, font=title_font, pady=15)
        header.pack(fill=tk.X)

        # Bottom Status Banner
        self.status_banner = tk.Label(self.root, textvariable=self.status_var, bg=WARNING_COLOR, fg="#000000", font=self.status_font, pady=10)
        self.status_banner.pack(fill=tk.X, side=tk.BOTTOM)

        # Main content: left (cards) + right (graphs)
        content_frame = tk.Frame(self.root, bg=BG_COLOR)
        content_frame.pack(expand=True, fill=tk.BOTH, padx=10, pady=5)
        content_frame.columnconfigure(0, weight=1)
        content_frame.columnconfigure(1, weight=2)
        content_frame.rowconfigure(0, weight=1)

        # --- Left: Sensor Cards ---
        grid_frame = tk.Frame(content_frame, bg=BG_COLOR)
        grid_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        grid_frame.columnconfigure((0, 1), weight=1)
        grid_frame.rowconfigure((0, 1), weight=1)

        self.create_card(grid_frame, "VOLTAGE (V)", self.v_var, 0, 0, card_title_font)
        self.create_card(grid_frame, "CURRENT (A)", self.i_var, 0, 1, card_title_font)
        self.create_card(grid_frame, "TEMPERATURE (°C)", self.t_var, 1, 0, card_title_font)
        self.create_card(grid_frame, "HUMIDITY (%)", self.h_var, 1, 1, card_title_font)

        # --- Right: Live Graphs ---
        graph_frame = tk.Frame(content_frame, bg=BG_COLOR)
        graph_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        self.fig = Figure(figsize=(7, 5), facecolor="#1E1E1E")
        self.fig.subplots_adjust(hspace=0.5, wspace=0.35)

        graph_configs = [
            (0, "Voltage (V)",     "#00B0FF"),
            (1, "Current (A)",     "#FF6D00"),
            (2, "Temperature (°C)","#FF4081"),
            (3, "Humidity (%)",    "#69F0AE"),
        ]
        self.axes = []
        self.lines = []
        for idx, label, color in graph_configs:
            ax = self.fig.add_subplot(2, 2, idx + 1)
            ax.set_facecolor("#121212")
            ax.set_title(label, color="#AAAAAA", fontsize=9, pad=4)
            ax.tick_params(colors="#666666", labelsize=7)
            for spine in ax.spines.values():
                spine.set_edgecolor("#333333")
            line, = ax.plot([], [], color=color, linewidth=1.5)
            self.axes.append(ax)
            self.lines.append(line)

        self.canvas = FigureCanvasTkAgg(self.fig, master=graph_frame)
        self.canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)

    def create_card(self, parent, title, var, row, col, title_font):
        card = tk.Frame(parent, bg=CARD_COLOR, bd=0, highlightbackground="#333333", highlightthickness=1)
        card.grid(row=row, column=col, padx=10, pady=10, sticky="nsew")
        
        lbl_title = tk.Label(card, text=title, bg=CARD_COLOR, fg="#AAAAAA", font=title_font)
        lbl_title.pack(anchor="nw", padx=15, pady=10)
        
        lbl_value = tk.Label(card, textvariable=var, bg=CARD_COLOR, fg=VALUE_COLOR, font=self.value_font)
        lbl_value.pack(expand=True)

    def start_serial_thread(self):
        try:
            self.serial_conn = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
            time.sleep(2) # Allow Arduino to reset
        except Exception as e:
            print(f"Failed to connect to serial port: {e}")
            self.status_var.set(f"SERIAL ERROR: {SERIAL_PORT} NOT FOUND")
            self.status_banner.config(bg=ALERT_COLOR, fg=TEXT_COLOR)

        # Start background thread
        self.thread = threading.Thread(target=self.read_serial_data, daemon=True)
        self.thread.start()

    def parse_serial_data(self, line):
        try:
            text = line.decode('utf-8').strip()
            if text.startswith('*') and text.endswith('#'):
                clean_text = text[1:-1]
                v_str, i_str, t_str, h_str = clean_text.split(',')
                return float(v_str), float(i_str), float(t_str), float(h_str)
        except Exception:
            pass
        return None, None, None, None

    def detect_anomaly(self, data_sequence):
        v, i, t, h = data_sequence[-1]
        if v > 250.0 or v < 100.0: return 1
        if i > .70: return 2
        if t > 50.0: return 3
        if h > 90.0 or h < 10.0: return 4
        return 0

    def read_serial_data(self):
        while self.is_running:
            if self.serial_conn and self.serial_conn.in_waiting > 0:
                raw_line = self.serial_conn.readline()
                voltage, current, temperature, humidity = self.parse_serial_data(raw_line)

                if voltage is not None:
                    # Append to rolling window buffer
                    self.data_buffer.append([voltage, current, temperature, humidity])
                    
                    anomaly_status = 0
                    if len(self.data_buffer) == TIME_STEPS:
                        anomaly_status = self.detect_anomaly(list(self.data_buffer))

                        # Send commands back to Arduino
                        if anomaly_status == 1: self.serial_conn.write(b'*1')
                        elif anomaly_status == 2: self.serial_conn.write(b'*2')
                        elif anomaly_status == 3: self.serial_conn.write(b'*3')
                        elif anomaly_status == 4: self.serial_conn.write(b'*4')
                        else: self.serial_conn.write(b'*0')
                        

                    # Log to CSV
                    now = datetime.now()
                    date_str, time_str = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")
                    with open(CSV_FILENAME, mode='a', newline='') as file:
                        csv.writer(file).writerow([date_str, time_str, voltage, current, temperature, humidity, anomaly_status])

                    # Safely update Tkinter UI from the thread
                    self.root.after(0, self.update_ui, voltage, current, temperature, humidity, anomaly_status)
            
            time.sleep(0.01) # Tiny sleep to prevent 100% CPU usage on the thread

    def update_graphs(self):
        histories = [self.history_v, self.history_i, self.history_t, self.history_h]
        for ax, line, hist in zip(self.axes, self.lines, histories):
            data = list(hist)
            x = list(range(len(data)))
            line.set_data(x, data)
            ax.set_xlim(0, max(len(data) - 1, 1))
            if data:
                pad = (max(data) - min(data)) * 0.1 or 1
                ax.set_ylim(min(data) - pad, max(data) + pad)
        self.canvas.draw_idle()

    def update_ui(self, v, i, t, h, status):
        # Update text variables
        self.v_var.set(f"{v:.1f}")
        self.i_var.set(f"{i:.1f}")
        self.t_var.set(f"{t:.1f}")
        self.h_var.set(f"{h:.1f}")

        # Append to graph histories and redraw
        self.history_v.append(v)
        self.history_i.append(i)
        self.history_t.append(t)
        self.history_h.append(h)
        self.update_graphs()

        # Update Status Banner colors and messages
        if len(self.data_buffer) < TIME_STEPS:
            self.status_var.set(f"BUFFERING DATA ({len(self.data_buffer)}/{TIME_STEPS})...")
            self.status_banner.config(bg=WARNING_COLOR, fg="#000000")
        elif status == 0:
            self.status_var.set("SYSTEM NORMAL")
            self.status_banner.config(bg=NORMAL_COLOR, fg=TEXT_COLOR)
        elif status == 1:
            self.status_var.set("ALERT: ABNORMAL VOLTAGE")
            self.status_banner.config(bg=ALERT_COLOR, fg=TEXT_COLOR)
        elif status == 2:
            self.status_var.set("ALERT: ABNORMAL CURRENT")
            self.status_banner.config(bg=ALERT_COLOR, fg=TEXT_COLOR)
        elif status == 3:
            self.status_var.set("ALERT: ABNORMAL TEMPERATURE")
            self.status_banner.config(bg=ALERT_COLOR, fg=TEXT_COLOR)
        elif status == 4:
            self.status_var.set("ALERT: ABNORMAL HUMIDITY")
            self.status_banner.config(bg=ALERT_COLOR, fg=TEXT_COLOR)

    def on_closing(self):
        self.is_running = False # Stop the background thread
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = DashboardApp(root)
    root.mainloop()