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
PAGE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QQ AI Robot · 控制台</title>
<style>
:root{--bg:#0e1116;--card:#161a22;--card2:#1c212b;--fg:#e8eaed;--mut:#8a93a6;--acc:#4f8cff;--ok:#22c55e;--bad:#ef4444;--warn:#f59e0b;--line:#242b38}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 -apple-system,"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
a{color:var(--acc);text-decoration:none}
.wrap{max-width:1100px;margin:0 auto;padding:22px 20px 60px}
header{display:flex;align-items:center;gap:14px;margin-bottom:18px;flex-wrap:wrap}
h1{font-size:19px;margin:0}
.sub{color:var(--mut);font-size:12px}
.spacer{flex:1}
button{background:#202634;color:var(--fg);border:1px solid #2c3546;border-radius:9px;padding:8px 13px;font:inherit;cursor:pointer;transition:.15s}
button:hover{border-color:#3d4a63;background:#283042}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
button.primary:hover{filter:brightness(1.08)}
button.danger:hover{border-color:var(--bad);color:#fecaca}
button:disabled{opacity:.45;cursor:default}
.tabs{display:flex;gap:6px;margin-bottom:16px;border-bottom:1px solid var(--line);padding-bottom:0}
.tab{padding:9px 16px;border-radius:9px 9px 0 0;cursor:pointer;color:var(--mut);border:1px solid transparent;border-bottom:none}
.tab.on{color:var(--fg);background:var(--card);border-color:var(--line);position:relative;top:1px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 16px 13px}
.card-top{display:flex;align-items:center;gap:9px}
.dot{width:9px;height:9px;border-radius:50%;background:#555;flex:none}
.dot.on{background:var(--ok);box-shadow:0 0 0 4px rgba(34,197,94,.14)}
.dot.off{background:var(--bad)}
.name{font-weight:600;font-size:15px}
.port{color:var(--mut);font-size:12px;margin-left:auto;font-family:Consolas,monospace}
.desc{color:var(--mut);font-size:12px;margin:7px 0 12px;min-height:18px}
.acts{display:flex;gap:7px;flex-wrap:wrap}
.acts button{padding:6px 11px;font-size:13px}
.st{font-size:12px;color:var(--mut);margin-top:8px;font-family:Consolas,monospace}
.iframe-box{background:var(--card);border:1px solid var(--line);border-radius:14px;overflow:hidden}
.iframe-bar{display:flex;align-items:center;gap:10px;padding:10px 14px;border-bottom:1px solid var(--line);font-size:13px}
.iframe-bar .t{font-weight:600}
iframe{width:100%;height:min(72vh,720px);border:0;background:#0f1115;display:block}
pre{background:#0b0e13;border:1px solid var(--line);border-radius:10px;padding:12px;overflow:auto;max-height:440px;font:12px/1.5 Consolas,monospace;color:#c9d2e0;white-space:pre-wrap;word-break:break-all}
.kv{display:grid;grid-template-columns:120px 1fr;gap:7px 14px;font-size:13px}
.kv b{color:var(--mut);font-weight:500}
.hidden{display:none}
.tip{color:var(--mut);font-size:12px;margin-top:10px}
.banner{background:rgba(245,158,11,.09);border:1px solid rgba(245,158,11,.35);color:#fcd34d;border-radius:10px;padding:9px 13px;font-size:12.5px;margin-bottom:14px}
</style></head><body><div class="wrap">
<header>
  <div>
    <h1>QQ AI Robot · 控制台</h1>
    <div class="sub">NapCat + AstrBot + Ollama · 语音克隆 · 语音通话</div>
  </div>
  <div class="spacer"></div>
  <button class="primary" onclick="startAll(this)">一键启动全部</button>
  <button onclick="refresh()">刷新状态</button>
</header>

<div class="tabs">
  <div class="tab on" data-tab="overview" onclick="tab('overview')">总览</div>
  <div class="tab" data-tab="clone" onclick="tab('clone')">语音克隆</div>
  <div class="tab" data-tab="call" onclick="tab('call')">语音通话</div>
  <div class="tab" data-tab="config" onclick="tab('config')">配置</div>
</div>

<div id="tab-overview">
  <div id="banner"></div>
  <div class="grid" id="SERVICES"></div>
  <h3 style="margin:22px 0 10px;font-size:14px;color:#aab2c5;font-weight:600">入口</h3>
  <div class="grid" id="LINKS"></div>
</div>

<div id="tab-clone" class="hidden">
  <div class="iframe-box">
    <div class="iframe-bar"><span class="t">语音克隆</span>
      <span class="sub">独立入口 http://127.0.0.1:8002/</span>
      <span class="spacer" style="flex:1"></span>
      <a href="http://127.0.0.1:8002/" target="_blank">新窗口打开 ↗</a></div>
    <iframe id="f-clone" src="about:blank"></iframe>
  </div>
  <div class="tip">首次打开需要 7 秒左右加载模型；离线模式，不会联网。</div>
</div>

<div id="tab-call" class="hidden">
  <div class="iframe-box">
    <div class="iframe-bar"><span class="t">语音通话</span>
      <span class="sub">http://127.0.0.1:6888/ · 密码 voicecall · 需 AstrBot 在线</span>
      <span class="spacer" style="flex:1"></span>
      <a href="http://127.0.0.1:6888/" target="_blank">新窗口打开 ↗</a></div>
    <iframe id="f-call" src="about:blank"></iframe>
  </div>
  <div class="tip">电脑浏览器可直接用；手机要开麦克风需要 HTTPS + 改 webui_host=0.0.0.0。</div>
</div>

<div id="tab-config" class="hidden">
  <div class="card">
    <div class="name" style="margin-bottom:12px">当前配置</div>
    <div class="kv" id="INFO"></div>
    <div class="tip">改人格：AstrBot 面板 → 人格；改聊天模型：面板 → 服务提供商；改风控：astrbot\data\plugins\risk_guard\whitelist.json（改完即生效）</div>
  </div>
</div>

<script>
const $=s=>document.querySelector(s);
let STATE={services:[],links:[]};
let CUR_TAB='overview';

function tab(t){
  CUR_TAB=t;
  document.querySelectorAll('.tab').forEach(e=>e.classList.toggle('on',e.dataset.tab===t));
  ['overview','clone','call','config'].forEach(x=>$('#tab-'+x).classList.toggle('hidden',x!==t));
  if(t==='clone'){const f=$('#f-clone'); if(f.dataset.armed!=='1'){f.src='http://127.0.0.1:8002/';f.dataset.armed='1';}}
  if(t==='call'){const f=$('#f-call'); if(f.dataset.armed!=='1'){f.src='http://127.0.0.1:6888/';f.dataset.armed='1';}}
  if(t==='config'){loadInfo();}
}

async function post(u){const r=await fetch(u,{method:'POST'});return r.json();}
async function api(u){const r=await fetch(u);return r.json();}

function svcCard(s){
  const st=s.up?(s.pids.length?'运行中 · PID '+s.pids.join(','):'运行中'):'已停止';
  return `<div class="card" id="c-${s.id}">
    <div class="card-top"><span class="dot ${s.up?'on':'off'}"></span><span class="name">${s.name}</span><span class="port">:${s.port}</span></div>
    <div class="desc">${s.desc}</div>
    <div class="acts">
      ${s.up?`<button class="danger" onclick="svc('stop','${s.id}',this)">停止</button>`:`<button class="primary" onclick="svc('start','${s.id}',this)">启动</button>`}
      <button onclick="svc('restart','${s.id}',this)">重启</button>
      <button onclick="showLog('${s.id}','${s.name}')">日志</button>
    </div>
    <div class="st">${st}</div>
  </div>`;
}
function linkCard(l){
  return `<div class="card">
    <div class="card-top"><span class="dot ${l.up?'on':'off'}"></span><span class="name">${l.name}</span><span class="port">:${l.port}</span></div>
    <div class="desc">${l.desc||''}${l.password?' · 密码 '+l.password:''}</div>
    <div class="acts">
      <button class="primary" onclick="window.open('${l.url}','_blank')">打开</button>
      ${l.id==='clone'?`<button onclick="tab('clone')">内嵌打开</button>`:''}
      ${l.id==='call'?`<button onclick="tab('call')">内嵌打开</button>`:''}
    </div>
    <div class="st">${l.up?'在线':'离线'}</div>
  </div>`;
}

function render(){
  $('#SERVICES').innerHTML=STATE.services.map(svcCard).join('');
  $('#LINKS').innerHTML=STATE.links.map(linkCard).join('');
  const down=STATE.services.filter(s=>!s.up).map(s=>s.name);
  $('#banner').innerHTML=down.length? `<div class="banner">离线：${down.join('、')} —— 点卡片里的「启动」，或右上「一键启动全部」</div>`:'';
}

async function refresh(){
  STATE=await api('/api/status');
  render();
}
async function svc(act,id,btn){
  if(btn){btn.disabled=true;const o=btn.textContent;btn.textContent='…';}
  await post('/api/'+act+'/'+id);
  await new Promise(r=>setTimeout(r,1800));
  await refresh();
}
async function startAll(btn){
  btn.disabled=true;btn.textContent='启动中…';
  await post('/api/start-all');
  btn.disabled=false;btn.textContent='一键启动全部';
  refresh();
}
let logTimer=null;
async function showLog(id,name){
  let box=$('#logbox');
  if(!box){
    box=document.createElement('div');
    box.id='logbox';
    box.style.cssText='position:fixed;inset:0;background:rgba(0,0,0,.55);display:flex;align-items:center;justify-content:center;padding:24px;z-index:99';
    box.innerHTML=`<div style="width:min(920px,100%);background:#161a22;border:1px solid #242b38;border-radius:14px;padding:16px">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px">
        <b id="logtitle"></b><span id="logpath" class="sub" style="font-size:11px"></span>
        <span style="flex:1"></span><button onclick="closeLog()">关闭</button></div>
      <pre id="logtext">加载中…</pre></div>`;
    document.body.appendChild(box);
  }
  $('#logbox').style.display='flex';
  $('#logtitle').textContent=name+' 日志（末 60 行）';
  const s=STATE.services.find(x=>x.id===id);
  $('#logpath').textContent=s?s.log:'';
  $('#logtext').textContent='加载中…';
  const d=await api('/api/logs/'+id+'?lines=60');
  $('#logtext').textContent=d.text||d.msg||'';
  clearInterval(logTimer);
  logTimer=setInterval(async()=>{ if($('#logbox').style.display!=='flex')return;
    const dd=await api('/api/logs/'+id+'?lines=60'); $('#logtext').textContent=dd.text||''; },2500);
}
function closeLog(){ $('#logbox').style.display='none'; clearInterval(logTimer); }

async function loadInfo(){
  const i=await api('/api/info');
  $('#INFO').innerHTML=`
    <b>聊天模型</b><span>${i.model}</span>
    <b>视觉模型</b><span>${i.vision}</span>
    <b>TTS 音色</b><span>${i.tts_voice}</span>
    <b>TTS 触发概率</b><span>${i.tts_prob}</span>
    <b>私聊白名单</b><span>${JSON.stringify(i.whitelist.private||[])}</span>
    <b>群白名单</b><span>${JSON.stringify(i.whitelist.groups||[])}</span>
    <b>开放私聊</b><span>${i.whitelist.open_private}</span>`;
}

refresh();
setInterval(refresh,5000);
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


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
