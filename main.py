# -*- coding: utf-8 -*-
"""Windows helper that OCR-scans a user-selected visible WeChat chat region.

This is not an official WeChat event API. It does not access WeChat databases,
inject into the client, hook processes, or emulate the WeChat protocol.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import mss
import numpy as np
from rapidocr_onnxruntime import RapidOCR

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.json"
DB_PATH = APP_DIR / "quit_records.db"
DEFAULT_CONFIG = {
    "groups": ["测试群"],
    "region": None,
    "scan_interval_seconds": 3,
    "confidence_threshold": 0.55,
    "dedupe_minutes": 10,
}
PATTERNS = [
    (re.compile(r"(?P<name>[^，。\s]{1,24})退出了群聊"), "退出群聊"),
    (re.compile(r"(?P<name>[^，。\s]{1,24})已退出群聊"), "退出群聊"),
    (re.compile(r"(?P<name>[^，。\s]{1,24})被移出了群聊"), "被移出群聊"),
    (re.compile(r"(?P<name>[^，。\s]{1,24})被移出群聊"), "被移出群聊"),
]


def load_config():
    if not CONFIG_PATH.exists():
        CONFIG_PATH.write_text(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        value = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        value = {}
    config = DEFAULT_CONFIG.copy()
    if isinstance(value, dict):
        config.update(value)
    return config


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            group_name TEXT NOT NULL,
            nickname TEXT NOT NULL,
            event_type TEXT NOT NULL,
            detected_at TEXT NOT NULL,
            ocr_text TEXT
        )""")


def compact(text):
    return re.sub(r"[\s\u3000]+", "", text or "")


class RegionSelector:
    def __init__(self, root, callback):
        self.root, self.callback = root, callback
        self.top = tk.Toplevel(root)
        self.top.attributes("-fullscreen", True)
        self.top.attributes("-alpha", 0.25)
        self.top.attributes("-topmost", True)
        self.top.configure(bg="black")
        self.canvas = tk.Canvas(self.top, bg="black", cursor="cross", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.start = None
        self.rect = None
        self.canvas.create_text(24, 24, anchor="nw", fill="white",
            text="拖动鼠标框选微信群消息区域，按 Esc 取消", font=("Microsoft YaHei", 18))
        self.canvas.bind("<ButtonPress-1>", self.down)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.up)
        self.top.bind("<Escape>", lambda _e: self.top.destroy())

    def down(self, event):
        self.start = (event.x_root, event.y_root)
        if self.rect:
            self.canvas.delete(self.rect)
        self.rect = self.canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="red", width=3)

    def move(self, event):
        if self.start and self.rect:
            x0, y0 = self.start
            self.canvas.coords(self.rect, x0-self.top.winfo_rootx(), y0-self.top.winfo_rooty(), event.x, event.y)

    def up(self, event):
        if not self.start:
            return
        x0, y0 = self.start
        x1, y1 = event.x_root, event.y_root
        region = {"left": min(x0, x1), "top": min(y0, y1),
                  "width": abs(x1-x0), "height": abs(y1-y0)}
        self.top.destroy()
        if region["width"] >= 40 and region["height"] >= 30:
            self.callback(region)


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("微信群退群通知监测")
        self.root.geometry("720x520")
        self.root.minsize(620, 440)
        self.config = load_config()
        init_db()
        self.ocr = None
        self.running = False
        self.stop_event = threading.Event()
        self.group = tk.StringVar(value=(self.config.get("groups") or ["测试群"])[0])
        self.status = tk.StringVar(value="未开始监测")
        self.region_text = tk.StringVar(value=self._region_label())
        self.build()
        self.root.protocol("WM_DELETE_WINDOW", self.root.iconify)

    def _region_label(self):
        return f"已设置：{self.config['region']}" if self.config.get("region") else "尚未选择截图区域"

    def build(self):
        body = ttk.Frame(self.root, padding=16)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="微信群退群通知监测", font=("Microsoft YaHei", 18, "bold")).pack(anchor="w")
        ttk.Label(body, text="通过 OCR 识别微信 PC 界面中当前可见的群聊系统通知").pack(anchor="w", pady=(4, 14))
        settings = ttk.LabelFrame(body, text="监测设置", padding=10)
        settings.pack(fill="x")
        ttk.Label(settings, text="当前群聊：").grid(row=0, column=0, padx=4, pady=5, sticky="w")
        self.combo = ttk.Combobox(settings, textvariable=self.group, values=self.config.get("groups", ["测试群"]), width=28)
        self.combo.grid(row=0, column=1, padx=4, pady=5, sticky="w")
        ttk.Button(settings, text="保存群名", command=self.save_group).grid(row=0, column=2, padx=4)
        ttk.Button(settings, text="框选微信消息区域", command=self.select_region).grid(row=1, column=0, padx=4, pady=8)
        ttk.Label(settings, textvariable=self.region_text, wraplength=430).grid(row=1, column=1, columnspan=2, sticky="w")
        bar = ttk.Frame(body)
        bar.pack(fill="x", pady=12)
        self.start_btn = ttk.Button(bar, text="开始监测", command=self.start)
        self.start_btn.pack(side="left", padx=(0, 8))
        self.stop_btn = ttk.Button(bar, text="停止监测", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left")
        ttk.Button(bar, text="查看记录", command=self.records).pack(side="left", padx=8)
        ttk.Button(bar, text="退出程序", command=self.quit).pack(side="right")
        ttk.Label(body, textvariable=self.status, foreground="#176b36").pack(anchor="w", pady=(0, 8))
        ttk.Label(body, text="最近识别记录").pack(anchor="w")
        self.log = tk.Text(body, height=12, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True, pady=(4, 0))
        ttk.Label(body, text="仅识别所选屏幕区域内可见的通知。窗口被遮挡、最小化或切换到其他群聊时可能漏检；并非官方实时事件接口。",
                  foreground="#8a4b08", wraplength=660).pack(anchor="w", pady=(10, 0))

    def write_log(self, line):
        def update():
            self.log.configure(state="normal")
            self.log.insert("end", line + "\n")
            self.log.see("end")
            self.log.configure(state="disabled")
        self.root.after(0, update)

    def save_config(self):
        CONFIG_PATH.write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")

    def save_group(self):
        name = self.group.get().strip()
        if not name:
            messagebox.showwarning("提示", "请输入群名称")
            return
        groups = list(dict.fromkeys(self.config.get("groups", []) + [name]))
        if len(groups) > 5:
            messagebox.showwarning("提示", "最多保存 5 个群名称；当前版本一次只能监测一个群")
            return
        self.config["groups"] = groups
        self.combo.configure(values=groups)
        self.save_config()
        self.write_log("已保存群名称：" + name)

    def select_region(self):
        self.root.withdraw()
        self.root.after(300, lambda: RegionSelector(self.root, self.region_selected))

    def region_selected(self, region):
        self.config["region"] = region
        self.save_config()
        self.region_text.set(self._region_label())
        self.root.deiconify()
        self.write_log("截图区域已更新")

    def start(self):
        if self.running:
            return
        if not self.config.get("region"):
            messagebox.showwarning("尚未设置区域", "请先框选微信聊天消息区域")
            return
        if not self.group.get().strip():
            messagebox.showwarning("提示", "请填写当前微信群名称")
            return
        try:
            if self.ocr is None:
                self.ocr = RapidOCR()
        except Exception as exc:
            messagebox.showerror("OCR 初始化失败", str(exc))
            return
        self.stop_event.clear()
        self.running = True
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status.set("正在监测当前选定群聊；请保持微信窗口可见")
        threading.Thread(target=self.monitor, daemon=True).start()

    def stop(self):
        self.stop_event.set()
        self.running = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status.set("已停止监测")

    def monitor(self):
        import mss
        interval = max(1, int(self.config.get("scan_interval_seconds", 3)))
        threshold = float(self.config.get("confidence_threshold", 0.55))
        group_name = self.group.get().strip()
        try:
            with mss.mss() as screen:
                while not self.stop_event.is_set():
                    frame = np.array(screen.grab(self.config["region"]))[:, :, :3]
                    result, _ = self.ocr(frame[:, :, ::-1].copy())
                    pieces = []
                    if result:
                        for item in result:
                            if len(item) >= 3 and float(item[2]) >= threshold:
                                pieces.append(str(item[1]))
                    raw = " ".join(pieces)
                    self.detect(group_name, compact(raw), raw)
                    self.stop_event.wait(interval)
        except Exception as exc:
            self.root.after(0, lambda msg=str(exc): self.worker_error(msg))

    def worker_error(self, error):
        self.stop()
        messagebox.showerror("监测出错", error)

    def detect(self, group_name, text, raw):
        for pattern, event in PATTERNS:
            for match in pattern.finditer(text):
                nickname = match.group("name").strip("：:，,。.!！")
                if not nickname:
                    continue
                now = datetime.now()
                cutoff = (now - timedelta(minutes=int(self.config.get("dedupe_minutes", 10)))).isoformat(timespec="seconds")
                with sqlite3.connect(DB_PATH) as conn:
                    old = conn.execute("SELECT 1 FROM events WHERE group_name=? AND nickname=? AND event_type=? AND detected_at>=? LIMIT 1",
                        (group_name, nickname, event, cutoff)).fetchone()
                    if old:
                        continue
                    conn.execute("INSERT INTO events(group_name,nickname,event_type,detected_at,ocr_text) VALUES(?,?,?,?,?)",
                        (group_name, nickname, event, now.isoformat(timespec="seconds"), raw))
                    conn.commit()
                msg = f"[{now:%Y-%m-%d %H:%M:%S}] 群「{group_name}」：{nickname} {event}"
                self.write_log(msg)
                self.root.after(0, lambda value=msg: messagebox.showinfo("检测到群成员变动", value))

    def records(self):
        win = tk.Toplevel(self.root)
        win.title("退群检测记录")
        win.geometry("680x360")
        tree = ttk.Treeview(win, columns=("time", "group", "nickname", "event"), show="headings")
        for key, label, width in [("time", "检测时间", 155), ("group", "微信群", 150),
                                  ("nickname", "成员昵称", 150), ("event", "事件", 120)]:
            tree.heading(key, text=label)
            tree.column(key, width=width, anchor="center")
        tree.pack(fill="both", expand=True, padx=10, pady=10)
        with sqlite3.connect(DB_PATH) as conn:
            rows = conn.execute("SELECT detected_at,group_name,nickname,event_type FROM events ORDER BY id DESC LIMIT 300").fetchall()
        for row in rows:
            tree.insert("", "end", values=row)

    def quit(self):
        self.stop_event.set()
        self.running = False
        self.root.destroy()


def main():
    root = tk.Tk()
    try:
        if "vista" in ttk.Style().theme_names():
            ttk.Style().theme_use("vista")
    except Exception:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
