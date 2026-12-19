"""本地 STT 服务：OpenAI 兼容 /v1/audio/transcriptions（faster-whisper）。

启动: python server.py
默认端口 8001，供 AstrBot voice_call_webui 插件调用。
"""

import os
import tempfile

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

MODEL_SIZE = os.environ.get("STT_MODEL", "small")
app = FastAPI(title="local-whisper-stt")
_model = None


def _add_cuda_dlls() -> None:
    """把 pip 安装的 cuBLAS / cuDNN 目录加进 DLL 搜索路径。"""
    import glob
    import sys
    from pathlib import Path

    site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    for d in glob.glob(str(site / "*" / "bin")):
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass


def get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        prefer = os.environ.get("STT_DEVICE", "cpu")
        order = [("cuda", "float16"), ("cpu", "int8")] if prefer == "cuda" else [("cpu", "int8")]
        if prefer == "cuda":
            _add_cuda_dlls()
        for device, ctype in order:
            try:
                _model = WhisperModel(MODEL_SIZE, device=device, compute_type=ctype)
                print(f"[stt] 模型已加载: {MODEL_SIZE} on {device}/{ctype}", flush=True)
                break
            except Exception as e:  # noqa: BLE001
                print(f"[stt] {device} 加载失败: {e}", flush=True)
        if _model is None:
            raise RuntimeError("模型加载失败")
    return _model


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_SIZE}


def _to_array(path: str):
    """用 ffmpeg 统一转 16k 单声道，避开 PyAV 版本兼容问题。"""
    import subprocess
    import wave

    import numpy as np

    tmpdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp")
    os.makedirs(tmpdir, exist_ok=True)
    wav = os.path.join(tmpdir, os.path.basename(path) + ".16k.wav")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-nostdin", "-loglevel", "error", "-i", path, "-ar", "16000", "-ac", "1", wav],
        capture_output=True, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 转换失败: rc={proc.returncode} {proc.stderr.decode('utf-8','ignore')[:300]}")
    try:
        with wave.open(wav, "rb") as w:
            raw = w.readframes(w.getnframes())
    finally:
        try:
            os.unlink(wav)
        except OSError:
            pass
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),
    language: str = Form("zh"),
    prompt: str = Form(""),
    response_format: str = Form("json"),
):
    raw = await file.read()
    suffix = os.path.splitext(file.filename or "a.webm")[1] or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(raw)
        path = f.name
    try:
        m = get_model()
        eff_prompt = prompt or ("以下是普通话的句子。" if (language or "").startswith("zh") else None)
        segments, _info = m.transcribe(
            _to_array(path),
            language=language or None,
            initial_prompt=eff_prompt,
            vad_filter=True,
            beam_size=5,
        )
        text = "".join(s.text for s in segments).strip()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if response_format == "text":
        return text
    return {"text": text}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("STT_PORT", "8001")))
