# -*- coding: utf-8 -*-
"""本地 Voice Clone TTS 服务（F5-TTS 零样本克隆）

对外同时提供：
  1) OpenAI 兼容接口：POST /v1/audio/speech  ->  AstrBot 可直接当 TTS provider 用
  2) 独立网页入口：  GET  /                   ->  ui.html（效果 / 试听 / 下载）
  3) 音色管理：      GET/POST /api/voices、DELETE /api/voices/{id}、POST /api/transcribe
      支持导入 mp3/wav/m4a 等文件，或浏览器现场录音（webm）；自动 ffmpeg 转 24k 单声道

参考音只在本机参与合成，不会外发、也不会被 HTTP 接口读取下载。

启动：F:\\QQ-AI-Robot\\启动语音克隆.bat
端口：8002
"""
import os, io, json, re, time, uuid, threading, traceback, shutil, wave, subprocess
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", r"F:\QQ-AI-Robot\voice_clone\hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # 模型已缓存，禁止联网校验，否则会卡死几十秒~无限
os.environ.setdefault("TORCH_HOME", r"F:\QQ-AI-Robot\voice_clone\torch")
os.environ.setdefault("MODELSCOPE_CACHE", r"F:\QQ-AI-Robot\voice_clone\ms")

HERE = Path(__file__).parent
REFS = HERE / "refs"
OUT = HERE / "out"
TMP = HERE / "tmp_upload"
OUT.mkdir(exist_ok=True)
TMP.mkdir(exist_ok=True)
PORT = 8002
STT_URL = "http://127.0.0.1:8001/v1/audio/transcriptions"
UI_HTML = HERE / "ui.html"

# ---------------- 参考音（音色） ----------------
# 内置音色：id -> 元数据
BUILTIN_VOICES = {
    # tjy 用 ref_42：干净不串词（ref_26 会把参考句“绝对是不玩了的”带进输出）
    "tjy": {"ref": "ref_42.wav", "label": "tjy",
            "text": "我打算到时候跟我们班玩的比较好的那几个朋友,也就是我们的班干团体,我们到时候可以拍个照,我到时候发给你看。"},
    "tjy2": {"ref": "ref_33.wav", "label": "tjy · 备用 1",
             "text": "我还以为是我那边那么多,就是都是从十八出来的,会很熟呢,结果感觉还好吧。"},
    "tjy3": {"ref": "ref_26.wav", "label": "tjy · 备用 2",
             "text": "其实如果你从现在开始补 然后就是不睡觉然后也不做别的事情的话 应该到明天中午绝对是不玩了的"},
}
USER_VOICES_FILE = REFS / "voices.json"
VOICES = {}
DEFAULT_VOICE = "tjy"
MODEL_NAME = "F5TTS_v1_Base"
NFE = 24          # 采样步数：24 兼顾速度/质量（32 更稳但慢 1/3）
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen2.5:7b-instruct-q4_K_M"
UNLOAD_OLLAMA = True   # 合成前把聊天模型从显存卸载，避免 8G 显存打架（否则 TTS 会慢到 200s）
MAX_REF_SEC = 30
TRIM_REF_SEC = 20


def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path)) as w:
            return w.getnframes() / float(w.getframerate() or 24000)
    except Exception:
        return 0.0


def _load_voices():
    """载入内置 + 用户音色到 VOICES"""
    VOICES.clear()
    for vid, v in BUILTIN_VOICES.items():
        if (REFS / v["ref"]).exists():
            VOICES[vid] = {**v, "builtin": True, "duration": round(_wav_duration(REFS / v["ref"]), 1)}
    if USER_VOICES_FILE.exists():
        try:
            data = json.loads(USER_VOICES_FILE.read_text(encoding="utf-8"))
            for vid, v in data.items():
                if (REFS / v["ref"]).exists():
                    VOICES[vid] = {**v, "builtin": False, "duration": float(v.get("duration") or _wav_duration(REFS / v["ref"]))}
        except Exception as e:
            print("[tts] 读取用户音色失败:", e)


def _save_user_voices():
    data = {k: {kk: v[kk] for kk in ("ref", "label", "text", "duration")}
            for k, v in VOICES.items() if not v.get("builtin")}
    USER_VOICES_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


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
_engine_lock = threading.Lock()


def get_engine():
    global _engine
    with _engine_lock:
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
    v = VOICES.get(voice) or VOICES.get(DEFAULT_VOICE)
    if v is None:
        raise RuntimeError("no voice available")
    ref_wav = str(REFS / v["ref"])
    ref_txt = v["text"]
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
                seed=None if _try == 0 else int(np.random.randint(1, 2**31 - 1)),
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
    if not audios:
        raise RuntimeError("没有可合成的有效文本")
    audio = np.concatenate(audios) if len(audios) > 1 else audios[0]
    # 首尾淡入淡出 10ms，去爆音
    n = int(sr * 0.01)
    if audio.size > 2 * n:
        audio[:n] *= np.linspace(0, 1, n)
        audio[-n:] *= np.linspace(1, 0, n)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ---------------- 参考音导入 ----------------
def _ffmpeg_to_ref(src: Path, dst: Path, max_sec: float = TRIM_REF_SEC) -> float:
    """任意音频 → 24k 单声道 wav；超过 max_sec 截前 max_sec 秒。返回时长"""
    cmd = ["ffmpeg", "-y", "-nostdin", "-loglevel", "error", "-i", str(src.resolve()), "-vn",
           "-t", str(max_sec), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(dst.resolve())]
    last = None
    for _try in range(4):       # 服务进程内偶发 rc=5（空 stderr，疑似被杀软短暂锁定），退避重试
        dst.unlink(missing_ok=True)
        p = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if p.returncode == 0 and dst.exists() and dst.stat().st_size >= 2000:
            return _wav_duration(dst)
        last = p
        time.sleep(0.4 * (_try + 1))
    raise RuntimeError("音频解析失败：" + (last.stderr.decode("utf-8", "ignore")[:160] or f"rc={last.returncode} insize={src.stat().st_size if src.exists() else -1} head={src.read_bytes()[:16] if src.exists() else b""}"))


def _resample_to_24k(data, sr):
    import numpy as np
    if sr == 24000:
        return data
    try:
        import soxr
        return soxr.resample(data, sr, 24000).astype("float32")
    except Exception:
        n = int(round(len(data) * 24000 / sr))
        x = np.linspace(0, len(data) - 1, n)
        return np.interp(x, np.arange(len(data)), data).astype("float32")


def _decode_to_ref(src: Path, dst: Path, max_sec: float = TRIM_REF_SEC) -> float:
    """任意音频 → 24k 单声道 wav。优先用 soundfile（支持 mp3/wav/ogg-opus/flac，不依赖外部进程），
    不认识的容器（如 webm）再退回 ffmpeg。"""
    import numpy as np
    # --- 1) soundfile ---
    try:
        import soundfile as sf
        data, sr = sf.read(str(src), always_2d=True)
        mono = data.mean(axis=1).astype("float32")
        if sr != 24000:
            mono = _resample_to_24k(mono, sr)
        cap = int(24000 * max_sec)
        if mono.size > cap:
            mono = mono[:cap]
        if mono.size >= 24000 * 0.9:
            sf.write(str(dst), mono, 24000, subtype="PCM_16")
            return _wav_duration(dst)
    except Exception as e:
        print("[tts] soundfile 解码跳过:", str(e)[:80])
    # --- 2) ffmpeg 兜底（webm 等） ---
    return _ffmpeg_to_ref(src, dst, max_sec)


def _transcribe(path: Path) -> str:
    """调用本地 STT(8001) 识别参考文本；未启动时抛错"""
    import requests
    with open(path, "rb") as f:
        r = requests.post(STT_URL, files={"file": ("ref.wav", f, "audio/wav")},
                          data={"model": "whisper-1", "language": "zh"}, timeout=180)
    r.raise_for_status()
    d = r.json()
    return (d.get("text") or "").strip()


# ---------------- HTTP ----------------
from fastapi import FastAPI, File, Form, UploadFile, Response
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
def api_voices():
    return {
        "default": DEFAULT_VOICE,
        "voices": [{
            "id": k, "label": v["label"], "builtin": bool(v.get("builtin")),
            "duration": round(float(v.get("duration") or 0), 1),
        } for k, v in VOICES.items()],
    }


@app.post("/api/voices")
async def api_add_voice(file: UploadFile = File(...), name: str = Form(""), text: str = Form("")):
    """导入 mp3/wav/m4a/webm… 作为新音色。名称可空，参考文本必填。"""
    tmp_in = TMP / f"in_{uuid.uuid4().hex[:8]}"
    try:
        raw = await file.read()
        if len(raw) < 1024:
            return JSONResponse({"error": "音频文件太小，无法使用"}, status_code=400)
        if len(raw) > 30 * 1024 * 1024:
            return JSONResponse({"error": "音频文件超过 30MB"}, status_code=400)
        tmp_in.write_bytes(raw)

        vid = "u_" + uuid.uuid4().hex[:6]
        out_wav = REFS / f"{vid}.wav"
        try:
            dur = _decode_to_ref(tmp_in, out_wav)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        if dur < 1.0:
            out_wav.unlink(missing_ok=True)
            return JSONResponse({"error": "音频太短（至少 1 秒），请录 5–15 秒"}, status_code=400)

        text = (text or "").strip()
        if not text:
            try:
                text = _transcribe(out_wav)
            except Exception as e:
                print("[tts] 自动识别失败:", e)
            if not text:
                out_wav.unlink(missing_ok=True)
                return JSONResponse({"error": "需要填写参考文本（音频里说的原话）"}, status_code=400)

        label = (name or "").strip()[:20] or f"自定义音色 {vid[-4:]}"
        VOICES[vid] = {"ref": out_wav.name, "label": label, "text": text,
                       "builtin": False, "duration": round(dur, 1)}
        _save_user_voices()
        trimmed = dur >= TRIM_REF_SEC - 0.2
        print(f"[tts] 新增音色 {vid} '{label}' {dur:.1f}s")
        return {"ok": True, "id": vid, "label": label, "duration": round(dur, 1),
                "text": text, "trimmed": trimmed}
    finally:
        tmp_in.unlink(missing_ok=True)


@app.delete("/api/voices/{vid}")
def api_del_voice(vid: str):
    v = VOICES.get(vid)
    if not v:
        return JSONResponse({"error": "音色不存在"}, status_code=404)
    if v.get("builtin"):
        return JSONResponse({"error": "内置音色不可删除"}, status_code=400)
    p = REFS / v["ref"]
    VOICES.pop(vid, None)
    _save_user_voices()
    if p.exists() and p.name.startswith("u_"):
        p.unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/transcribe")
async def api_transcribe(file: UploadFile = File(...)):
    """把上传/录制的音频转成文字（调本地 STT 8001），用于自动填写参考文本"""
    tmp = TMP / f"asr_{uuid.uuid4().hex[:8]}"
    wav = TMP / (tmp.name + ".wav")
    try:
        tmp.write_bytes(await file.read())
        _decode_to_ref(tmp, wav, max_sec=60)
        text = _transcribe(wav)
        return {"ok": True, "text": text}
    except Exception as e:
        msg = str(e)
        if "Connection" in msg or "11434" in msg or "8001" in msg or "Max retries" in msg:
            msg = "本地 STT（8001）没启动，无法自动识别；可手动填写参考文本"
        return JSONResponse({"error": msg}, status_code=502)
    finally:
        tmp.unlink(missing_ok=True)
        wav.unlink(missing_ok=True)


@app.get("/", response_class=HTMLResponse)
def index():
    if UI_HTML.exists():
        return UI_HTML.read_text(encoding="utf-8")
    return "<h1>ui.html 缺失</h1>"


_load_voices()

if __name__ == "__main__":
    print(f"[tts] 启动 http://127.0.0.1:{PORT}/  （OpenAI 接口 /v1/audio/speech）")
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
