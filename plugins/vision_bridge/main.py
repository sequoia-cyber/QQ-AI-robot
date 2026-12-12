"""视觉桥接插件。

背景：qwen2.5:7b 是纯文本模型，AstrBot 把图片直接塞给它会 400。
做法：在 LLM 请求前拦下图，用本地视觉模型（minicpm-v）转成中文描述，
      清空 image_urls，把描述拼进 prompt，纯文本模型就不会再报错。
"""

import asyncio
import base64
import json
import mimetypes
import urllib.request
from pathlib import Path

from astrbot.api import logger, star
from astrbot.api.event import AstrMessageEvent, filter

# ==================== 配置区 ====================
VISION_MODEL = "minicpm-v:8b"  # ollama list 里的视觉模型
OLLAMA_HOST = "http://127.0.0.1:11434"
CAPTION_PROMPT = (
    "用中文客观描述这张图片：主体是什么、有什么文字、什么场景。"
    "控制在80字内，不要评论，不要加前缀。"
)
MAX_IMAGES = 3  # 一次最多看几张
TIMEOUT = 180
# ================================================


class Main(star.Star):
    def __init__(self, context: star.Context) -> None:
        self.context = context

    # ---------- 图片 -> 文字 ----------
    async def describe(self, ref: str) -> str:
        try:
            data, mime = await asyncio.to_thread(self._load, ref)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[vision_bridge] 读取图片失败 {ref[:60]}: {e}")
            return "（这张图没读出来）"
        try:
            return await asyncio.to_thread(self._infer, data, mime)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[vision_bridge] 视觉模型失败: {e}")
            return "（这张图我没看清）"

    @staticmethod
    def _load(ref: str) -> tuple[bytes, str]:
        if ref.startswith("base64://"):
            return base64.b64decode(ref[len("base64://") :]), "image/jpeg"
        p = Path(ref)
        if p.exists():
            mime = mimetypes.guess_type(p.name)[0] or "image/jpeg"
            return p.read_bytes(), mime
        if ref.startswith("http"):
            with urllib.request.urlopen(ref, timeout=30) as r:
                return r.read(), r.headers.get_content_type() or "image/jpeg"
        raise ValueError(f"不支持的图片引用: {ref[:60]}")

    @staticmethod
    def _infer(data: bytes, mime: str) -> str:
        b64 = base64.b64encode(data).decode()
        payload = {
            "model": VISION_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": CAPTION_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }
            ],
            "max_tokens": 200,
            "temperature": 0.2,
        }
        req = urllib.request.Request(
            f"{OLLAMA_HOST.rstrip('/')}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            out = json.loads(r.read().decode())
        return (out["choices"][0]["message"]["content"] or "").strip()

    # ---------- 拦截请求 ----------
    @filter.on_llm_request()
    async def bridge(self, event: AstrMessageEvent, req) -> None:
        refs = list(getattr(req, "image_urls", None) or [])
        if not refs:
            return
        refs = refs[:MAX_IMAGES]
        logger.info(f"[vision_bridge] 收到 {len(refs)} 张图，转文字中…")
        captions = await asyncio.gather(*(self.describe(r) for r in refs))
        # 关键：清空图片，纯文本模型就不会收到多模态数据
        req.image_urls = []
        lines = [
            f"[用户发来第{i + 1}张图片的内容] {c}" for i, c in enumerate(captions) if c
        ]
        if lines:
            req.prompt = ((req.prompt or "").strip() + "\n\n" + "\n".join(lines)).strip()
        logger.info(f"[vision_bridge] 已注入描述: {lines[:1]}")

    # 清掉历史里残留的图片块，避免上下文又带上多模态数据
    @filter.on_llm_request(priority=999)
    async def scrub_history(self, event: AstrMessageEvent, req) -> None:
        for msg in getattr(req, "contexts", None) or []:
            content = msg.get("content")
            if isinstance(content, list):
                kept = [p for p in content if not (isinstance(p, dict) and p.get("type") == "image_url")]
                msg["content"] = kept or [{"type": "text", "text": "[图片]"}]
