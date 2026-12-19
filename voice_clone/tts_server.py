# -*- coding: utf-8 -*-
"""本地 Voice Clone TTS 服务（F5-TTS 零样本克隆）

对外同时提供：
  1) OpenAI 兼容接口：POST /v1/audio/speech  ->  AstrBot 可直接当 TTS provider 用
  2) 独立网页入口：  GET  /                   ->  浏览器里试听/下载

启动：F:\\QQ-AI-Robot\\启动语音克隆.bat
端口：8002
"""
import os, io, json, re, time, asyncio, threading, traceback
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", r"F:\QQ-AI-Robot\voice_clone\hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # 模型已缓存，禁止联网校验，否则会卡死几十秒~无限
os.environ.setdefault("TORCH_HOME", r"F:\QQ-AI-Robot\voice_clone\torch")
os.environ.setdefault("MODELSCOPE_CACHE", r"F:\QQ-AI-Robot\voice_clone\ms")

HERE = Path(__file__).parent
REFS = HERE / "refs"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
PORT = 8002

# ---------------- 参考音（音色）配置 ----------------
# voice 名 -> (wav 文件, 参考文本)
VOICES = {
    # tjy 用 ref_42：干净不串词（ref_26 会把参考句“绝对是不玩了的”带进输出）
    "tjy": ("ref_42.wav", "我打算到时候跟我们班玩的比较好的那几个朋友,也就是我们的班干团体,我们到时候可以拍个照,我到时候发给你看。"),
    "tjy2": ("ref_33.wav", "我还以为是我那边那么多,就是都是从十八出来的,会很熟呢,结果感觉还好吧。"),
    "tjy3": ("ref_26.wav", "其实如果你从现在开始补 然后就是不睡觉然后也不做别的事情的话 应该到明天中午绝对是不玩了的"),
}
DEFAULT_VOICE = "tjy"
MODEL_NAME = "F5TTS_v1_Base"
NFE = 24          # 采样步数：24 兼顾速度/质量（32 更稳但慢 1/3）
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen2.5:7b-instruct-q4_K_M"
UNLOAD_OLLAMA = True   # 合成前把聊天模型从显存卸载，避免 8G 显存打架（否则 TTS 会慢到 200s）


def _free_vram():
    """让 Ollama 立即卸载模型，腾出显存给 F5-TTS；下一条聊天会自动重新加载（约 5s）"""
    if not UNLOAD_OLLAMA:
        return
    try:
        import urllib.request
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/generate",
            data=json.dumps({"model": OLLAMA_MODEL, "keep_alive": 0}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=8).read()
    except Exception as e:
        print("[tts] 卸载 ollama 失败(忽略):", e)

_engine = None
_lock = threading.Lock()


def get_engine():
    global _engine
    if _engine is None:
        from f5_tts.api import F5TTS
        try:
            _engine = F5TTS(model=MODEL_NAME, device="cuda")
        except Exception:
            _engine = F5TTS(model=MODEL_NAME, device="cpu")
    return _engine


def split_text(t: str, limit: int = 40):
    """按标点切句，避免一次性生成过长导致跑飞"""
    t = re.sub(r"\s+", " ", t.strip())
    parts = re.split(r"(?<=[。！？!?；;…\.])\s*", t)
    out, buf = [], ""
    for p in parts:
        if not p:
            continue
        if len(buf) + len(p) <= limit:
            buf += p
        else:
            if buf:
                out.append(buf)
            while len(p) > limit:                       # 超长再按逗号切
                seg = re.split(r"(?<=[，,、])", p)
                acc = ""
                for s in seg:
                    if len(acc) + len(s) <= limit:
                        acc += s
                    else:
                        if acc:
                            out.append(acc)
                        acc = s
                p = acc
            buf = p
    if buf:
        out.append(buf)
    out = [x for x in out if re.search(r"[\u4e00-\u9fffA-Za-z0-9]", x)]   # 丢掉纯表情/标点段
    return out or [t]


def synth(text: str, voice: str = DEFAULT_VOICE, speed: float = 1.0) -> bytes:
    """返回 wav 字节"""
    import soundfile as sf
    import numpy as np
    v = VOICES.get(voice) or VOICES[DEFAULT_VOICE]
    ref_wav = str(REFS / v[0])
    ref_txt = v[1]
    eng = get_engine()
    _free_vram()
    chunks = split_text(text)
    audios = []
    sr = 24000
    for c in chunks:
        a = None
        # 去掉句尾标点再合成：F5 对“在呢。”这类短句+句号会合成出静音
        c_tts = c.rstrip("。．.!！?？、,，;；~ 　")
        if not c_tts:
            continue
        for _try in range(3):          # 太短的句子偶尔合成出静音，换种子重试
            wav, sr, _ = eng.infer(
                ref_file=ref_wav, ref_text=ref_txt, gen_text=c_tts,
                speed=speed, nfe_step=NFE, remove_silence=False,
                seed=None if _try == 0 else np.random.randint(1, 2**31 - 1),
                show_info=lambda *a, **k: None,
            )
            a = np.asarray(wav, dtype=np.float32)
            if float(np.sqrt((a ** 2).mean())) > 0.005:
                break
        if a is None:
            continue
        # 按字数估算合理时长，超长说明模型顺着参考音多念了 → 砍掉尾巴，避免串词露馅
        n_chars = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", c))
        expect = max(1.0, n_chars * 0.26 + 0.45) / max(speed, 0.5)
        if a.size / sr > expect * 1.45:
            cap = int(expect * 1.25 * sr)
            fade = int(sr * 0.05)
            a = a[:cap].copy()
            if a.size > fade:
                a[-fade:] *= np.linspace(1, 0, fade)
        audios.append(a)
    audio = np.concatenate(audios) if len(audios) > 1 else audios[0]
    # 首尾淡入淡出 10ms，去爆音
    n = int(sr * 0.01)
    if audio.size > 2 * n:
        audio[:n] *= np.linspace(0, 1, n)
        audio[-n:] *= np.linspace(1, 0, n)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ---------------- HTTP ----------------
from fastapi import FastAPI, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="Voice Clone TTS")


class SpeechReq(BaseModel):
    model: str = "f5-tjy"
    input: str = ""
    voice: str = DEFAULT_VOICE
    response_format: str = "wav"
    speed: float = 1.0


@app.get("/health")
def health():
    return {"status": "ok", "engine": "f5-tts", "model": MODEL_NAME,
            "loaded": _engine is not None, "voices": list(VOICES)}


@app.post("/v1/audio/speech")
def speech(req: SpeechReq):
    t0 = time.time()
    try:
        data = synth(req.input, req.voice, req.speed)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)
    print(f"[tts] {len(req.input)}字 voice={req.voice} {time.time()-t0:.1f}s")
    return Response(content=data, media_type="audio/wav",
                    headers={"X-Cost": f"{time.time()-t0:.2f}"})


@app.get("/api/voices")
def voices():
    return {"voices": [{"id": k, "ref": v[0], "text": v[1]} for k, v in VOICES.items()],
            "default": DEFAULT_VOICE}


PAGE = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>Voice Clone · tjy</title>
<style>
:root{--bg:#0f1115;--card:#171a21;--fg:#e8eaed;--mut:#8b93a7;--acc:#4f8cff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"Segoe UI",system-ui,sans-serif;
display:flex;min-height:100vh;align-items:center;justify-content:center;padding:24px}
.card{width:min(720px,100%);background:var(--card);border:1px solid #232833;border-radius:16px;padding:28px}
h1{font-size:18px;margin:0 0 4px}
.sub{color:var(--mut);font-size:13px;margin-bottom:20px}
textarea{width:100%;height:120px;background:#0d0f14;color:var(--fg);border:1px solid #2a3040;
border-radius:10px;padding:12px;font:inherit;resize:vertical;outline:none}
textarea:focus{border-color:var(--acc)}
.row{display:flex;gap:10px;margin-top:12px;flex-wrap:wrap;align-items:center}
select,button{background:#0d0f14;color:var(--fg);border:1px solid #2a3040;border-radius:9px;
padding:9px 14px;font:inherit;cursor:pointer}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
button:disabled{opacity:.5;cursor:default}
audio{width:100%;margin-top:18px}
.stat{color:var(--mut);font-size:12px;margin-top:8px;white-space:pre-wrap}
</style></head><body><div class="card">
<h1>Voice Clone</h1>
<div class="sub">F5-TTS 零样本克隆 · 参考音来自 tjy 本人语音</div>
<textarea id="txt">嗯……你说这个啊，我想想。其实我也没太想明白，反正先这样吧。</textarea>
<div class="row">
  <select id="voice"></select>
  <select id="speed">
    <option value="0.9">慢</option>
    <option value="1.0" selected>正常</option>
    <option value="1.1">快</option>
  </select>
  <button class="primary" id="go">生成语音</button>
  <button id="dl" disabled>下载</button>
</div>
<audio id="au" controls></audio>
<div class="stat" id="st"></div>
</div><script>
const $=s=>document.querySelector(s);
let cur=null;
fetch('/api/voices').then(r=>r.json()).then(d=>{
  $('#voice').innerHTML=d.voices.map(v=>`<option value="${v.id}">${v.id}（${v.ref}）</option>`).join('');
});
$('#go').onclick=async()=>{
  const t=$('#txt').value.trim(); if(!t)return;
  $('#go').disabled=true; $('#st').textContent='合成中…（首次加载模型约 20-60 秒）';
  const t0=Date.now();
  try{
    const r=await fetch('/v1/audio/speech',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({input:t,voice:$('#voice').value,speed:parseFloat($('#speed').value)})});
    if(!r.ok){throw new Error((await r.json()).error||r.status)}
    const b=await r.blob();
    if(cur)URL.revokeObjectURL(cur);
    cur=URL.createObjectURL(b);
    $('#au').src=cur; $('#au').play();
    $('#dl').disabled=false;
    $('#st').textContent='完成 · '+((Date.now()-t0)/1000).toFixed(1)+'s · '+(b.size/1024).toFixed(0)+'KB';
  }catch(e){$('#st').textContent='失败：'+e.message}
  $('#go').disabled=false;
};
$('#dl').onclick=()=>{const a=document.createElement('a');a.href=cur;a.download='tjy_'+Date.now()+'.wav';a.click()};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


if __name__ == "__main__":
    print(f"[tts] 启动 http://127.0.0.1:{PORT}/  （OpenAI 接口 /v1/audio/speech）")
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
