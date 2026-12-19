# -*- coding: utf-8 -*-
"""QQ AI 机器人 · 总控制台

一个页面管全部：
  - 各服务状态（在线/离线、端口、PID）
  - 一键启动 / 停止 / 重启单个服务
  - 语音克隆、语音通话、AstrBot 面板、NapCat WebUI 的内嵌入口
  - 关键配置速查 + 日志查看

启动：双击 F:\\QQ-AI-Robot\\打开控制台.bat
端口：6100
"""
import os, sys, json, time, socket, subprocess, urllib.request
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

ROOT = Path(r"F:\QQ-AI-Robot")
VENV = ROOT / "astrbot" / ".venv" / "Scripts"
PY = str(VENV / "python.exe")
ASTRBOT_EXE = str(VENV / "astrbot.exe")
TMP = ROOT / ".tmp"
TMP.mkdir(exist_ok=True)
PORT = 6100

BASE_ENV = os.environ.copy()
BASE_ENV.pop("http_proxy", None); BASE_ENV.pop("https_proxy", None)
BASE_ENV.pop("HTTP_PROXY", None); BASE_ENV.pop("HTTPS_PROXY", None)

# ---------------- 服务定义 ----------------
SERVICES = [
    {
        "id": "ollama", "name": "Ollama", "port": 11434, "health": "http://127.0.0.1:11434/api/tags",
        "desc": "本地大模型（qwen2.5:7b 聊天 / minicpm-v:8b 看图）",
        "cwd": str(ROOT), "cmd": ["ollama", "serve"],
        "env": {"OLLAMA_MODELS": "D:\\models", "OLLAMA_LLM_LIBRARY": "cuda_v12"},
        "log": str(TMP / "ollama.log"),
    },
    {
        "id": "stt", "name": "本地 STT", "port": 8001, "health": "http://127.0.0.1:8001/health",
        "desc": "faster-whisper 语音识别（语音通话 / 听语音）",
        "cwd": str(ROOT / "stt"), "cmd": [PY, "server.py"],
        "env": {"STT_DEVICE": "cuda"},
        "log": str(ROOT / "stt" / "stt.log"),
    },
    {
        "id": "tts", "name": "语音克隆 TTS", "port": 8002, "health": "http://127.0.0.1:8002/health",
        "desc": "F5-TTS 克隆声线（QQ 语音条 + 通话）",
        "cwd": str(ROOT / "voice_clone"), "cmd": [PY, "tts_server.py"],
        "env": {"HF_HUB_OFFLINE": "1", "HF_HOME": str(ROOT / "voice_clone" / "hf"),
                "TORCH_HOME": str(ROOT / "voice_clone" / "torch")},
        "log": str(ROOT / "voice_clone" / "tts.log"),
    },
    {
        "id": "astrbot", "name": "AstrBot", "port": 6185, "health": "http://127.0.0.1:6185/",
        "desc": "机器人核心（LLM 调度 / 人格 / 插件 / 反向 WS 6199）",
        "cwd": str(ROOT / "astrbot"), "cmd": [ASTRBOT_EXE, "run"],
        "env": {}, "log": str(ROOT / "astrbot" / "run_console.log"),
    },
    {
        "id": "napcat", "name": "NapCat", "port": 6099, "health": "http://127.0.0.1:6099/",
        "desc": "QQ 协议端（小号 3485312275，WebUI 6099）",
        "cwd": str(ROOT / "napcat" / "shell"), "cmd": ["napcat.bat", "-q", "3485312275"],
        "env": {}, "log": str(ROOT / "napcat" / "shell" / "napcat_console.log"),
        "webui": "http://127.0.0.1:6099/webui?token=b379d47295a0",
    },
]

# 不独立启停、但需要展示的入口
LINKS = [
    {"id": "clone", "name": "语音克隆", "url": "http://127.0.0.1:8002/", "port": 8002,
     "desc": "独立入口：输入文字 → 用 tjy 声线合成，试听/下载"},
    {"id": "call", "name": "语音通话", "url": "http://127.0.0.1:6888/", "port": 6888,
     "desc": "浏览器打电话（密码 voicecall）", "password": "voicecall"},
    {"id": "panel", "name": "AstrBot 面板", "url": "http://127.0.0.1:6185/", "port": 6185,
     "desc": "人格 / 模型 / 插件 / 消息记录", "password": "astrbot2026"},
    {"id": "napcat", "name": "NapCat WebUI", "url": "http://127.0.0.1:6099/webui?token=b379d47295a0",
     "port": 6099, "desc": "QQ 登录状态 / OneBot 配置"},
]


# ---------------- 工具 ----------------
def port_open(port: int, timeout: float = 0.35) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


_PID_CACHE = {"t": 0.0, "map": {}}


def _netstat_map():
    """一次 netstat 拿全部 LISTENING 端口→PID（比 psutil.net_connections 快得多）"""
    import re
    if time.time() - _PID_CACHE["t"] < 1.5:
        return _PID_CACHE["map"]
    m = {}
    try:
        out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True,
                             errors="ignore", timeout=5).stdout
        for line in out.splitlines():
            mm = re.search(r"TCP\s+\S+:(\d+)\s+\S+\s+LISTENING\s+(\d+)", line)
            if mm:
                m.setdefault(int(mm.group(1)), set()).add(int(mm.group(2)))
    except Exception:
        pass
    _PID_CACHE["t"] = time.time()
    _PID_CACHE["map"] = m
    return m


def port_pids(port: int):
    return sorted(_netstat_map().get(port, set()))


def http_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "console"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return 200 <= r.status < 500
    except Exception:
        return False


def svc_by_id(sid: str):
    for s in SERVICES:
        if s["id"] == sid:
            return s
    return None


def kill_port(port: int):
    import psutil
    _PID_CACHE["t"] = 0.0               # 强制刷新端口表
    pids = port_pids(port)
    for pid in pids:
        try:
            p = psutil.Process(pid)
            for ch in p.children(recursive=True):
                try:
                    ch.kill()
                except Exception:
                    pass
            p.kill()
        except Exception:
            pass
    return pids


def start_service(s: dict):
    env = BASE_ENV.copy()
    env.update(s.get("env") or {})
    cmd = s["cmd"]
    if cmd[0].lower().endswith(".bat"):
        full = ["cmd.exe", "/c"] + cmd          # .bat 需经 cmd
    else:
        full = cmd
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    logf = open(s["log"], "ab")
    subprocess.Popen(full, cwd=s["cwd"], env=env, stdout=logf, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
    return True


app = FastAPI(title="QQ AI Robot Console")


# ---------------- API ----------------
@app.get("/api/status")
def api_status():
    from concurrent.futures import ThreadPoolExecutor
    ports = [s["port"] for s in SERVICES] + [l["port"] for l in LINKS]
    with ThreadPoolExecutor(max_workers=len(ports)) as ex:
        ups = dict(zip(ports, ex.map(port_open, ports)))
    _PID_CACHE["t"] = 0.0                    # 强制刷新
    pmap = _netstat_map() if any(ups.values()) else {}
    items = []
    for s in SERVICES:
        up = ups[s["port"]]
        items.append({
            "id": s["id"], "name": s["name"], "port": s["port"], "up": up,
            "pids": sorted(pmap.get(s["port"], set())) if up else [], "desc": s["desc"],
            "log": s["log"],
        })
    links = [{**l, "up": ups[l["port"]]} for l in LINKS]
    return {"services": items, "links": links, "ts": int(time.time())}


@app.post("/api/start/{sid}")
def api_start(sid: str):
    s = svc_by_id(sid)
    if not s:
        return JSONResponse({"ok": False, "msg": "未知服务"}, status_code=404)
    if port_open(s["port"]):
        return {"ok": True, "msg": "已在运行"}
    try:
        start_service(s)
        return {"ok": True, "msg": "启动指令已发出"}
    except Exception as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=500)


@app.post("/api/stop/{sid}")
def api_stop(sid: str):
    s = svc_by_id(sid)
    if not s:
        return JSONResponse({"ok": False, "msg": "未知服务"}, status_code=404)
    pids = kill_port(s["port"])
    return {"ok": True, "msg": f"已停止 {len(pids)} 个进程" if pids else "本来就没在运行"}


@app.post("/api/restart/{sid}")
def api_restart(sid: str):
    s = svc_by_id(sid)
    if not s:
        return JSONResponse({"ok": False, "msg": "未知服务"}, status_code=404)
    kill_port(s["port"])
    time.sleep(1.2)
    try:
        start_service(s)
        return {"ok": True, "msg": "已重启"}
    except Exception as e:
        return JSONResponse({"ok": False, "msg": str(e)}, status_code=500)


@app.post("/api/start-all")
def api_start_all():
    started = []
    for s in SERVICES:                 # 顺序启动：Ollama 最先
        if not port_open(s["port"]):
            try:
                start_service(s)
                started.append(s["name"])
                time.sleep(3.0)
            except Exception:
                pass
    return {"ok": True, "msg": "已启动: " + ("、".join(started) if started else "无需启动")}


@app.get("/api/logs/{sid}")
def api_logs(sid: str, lines: int = 60):
    s = svc_by_id(sid)
    if not s:
        return JSONResponse({"ok": False, "msg": "未知服务"}, status_code=404)
    p = Path(s["log"])
    if not p.exists():
        return {"ok": True, "text": "(还没有日志)"}
    try:
        data = p.read_bytes()[-60000:].decode("utf-8", "ignore").splitlines()[-lines:]
        return {"ok": True, "text": "\n".join(data)}
    except Exception as e:
        return {"ok": False, "msg": str(e)}


@app.get("/api/info")
def api_info():
    info = {"model": "?", "vision": "?", "tts_prob": "?", "tts_voice": "?", "whitelist": {}}
    try:
        cfg = json.loads((ROOT / "astrbot" / "data" / "cmd_config.json").read_text(encoding="utf-8-sig"))
        for p in cfg.get("provider", []):
            if p.get("id") == "ollama":
                info["model"] = p.get("model", "?")
            if p.get("id") == "ollama_vision":
                info["vision"] = p.get("model", "?")
        ts = cfg.get("provider_tts_settings", {})
        info["tts_prob"] = ts.get("trigger_probability", "?")
        info["tts_voice"] = ts.get("provider_id", "?")
    except Exception as e:
        info["err"] = str(e)
    try:
        wl = json.loads((ROOT / "astrbot" / "data" / "plugins" / "risk_guard" / "whitelist.json").read_text(encoding="utf-8"))
        info["whitelist"] = {k: wl.get(k) for k in ("private", "groups", "open_private")}
    except Exception:
        pass
    return info


# ---------------- 页面 ----------------
UI_HTML = Path(__file__).parent / "ui.html"


@app.get("/", response_class=HTMLResponse)
def index():
    return UI_HTML.read_text(encoding="utf-8")


@app.get("/api/boot")
def api_boot():
    """控制台自身被打开时，如果语音克隆没起就顺手拉起（可选）"""
    return {"ok": True}


if __name__ == "__main__":
    # 若 8002 未启动，控制台一打开就顺手把语音克隆拉起（后台），保证「单独入口」随时可用
    try:
        if not port_open(8002):
            s = svc_by_id("tts")
            start_service(s)
    except Exception as e:
        print("auto-start tts failed:", e)
    print(f"[console] http://127.0.0.1:{PORT}/")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
