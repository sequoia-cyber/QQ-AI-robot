"""风控插件：限制机器人发送频率，降低 QQ 风控风险。

所有可调参数都在下面的「配置区」。
"""

import asyncio
import json
import random
import time
from pathlib import Path

from astrbot.api import logger, star
from astrbot.api.event import AstrMessageEvent, filter

# ==================== 配置区 ====================
DELAY_RANGE = (1.0, 3.0)  # 回复前随机延迟（秒），模拟真人打字
SESSION_COOLDOWN = 3.0  # 同一会话两次回复的最小间隔（秒）
HOURLY_LIMIT = 120  # 全局每小时最多发出条数
DAILY_LIMIT = 500  # 全局每天最多发出条数
PRIVATE_WHITELIST = []  # 私聊白名单 QQ 号（字符串）；留空 [] 表示不限制
GROUP_WHITELIST = ["960531933"]  # 允许响应的群号；留空 [] 表示所有群
GROUP_REQUIRE_AT = True  # 群聊必须 @机器人 才回复
NOTICE_ON_LIMIT = True  # 超限时是否回一句提示
NOTICE_INTERVAL = 600  # 同一会话超限提示的最小间隔（秒）
PER_USER_COOLDOWN = 8  # 同一个人两次触发的最小间隔（秒），防单人刷屏
# ================================================

STATE_FILE = Path(__file__).parent / "state.json"
WL_FILE = Path(__file__).parent / "whitelist.json"


class Main(star.Star):
    def __init__(self, context: star.Context) -> None:
        self.context = context
        self.state = self._load()
        self.last_reply: dict[str, float] = {}
        self.last_user: dict[str, float] = {}
        self.last_notice: dict[str, float] = {}

    # ---------- 状态持久化 ----------
    def _load(self) -> dict:
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            return {"hour": data.get("hour", []), "day": data.get("day", [])}
        except Exception:
            return {"hour": [], "day": []}

    def _save(self) -> None:
        try:
            STATE_FILE.write_text(json.dumps(self.state), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[risk_guard] 状态保存失败: {e}")

    def _gc(self, now: float) -> None:
        self.state["hour"] = [t for t in self.state["hour"] if now - t < 3600]
        self.state["day"] = [t for t in self.state["day"] if now - t < 86400]

    # ---------- 白名单（每次实时读文件，改完即生效） ----------
    def _wl(self) -> dict:
        try:
            return json.loads(WL_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}

    # ---------- 拦截 ----------
    @filter.on_llm_request()
    async def guard(self, event: AstrMessageEvent, req) -> None:
        uid = str(event.get_sender_id())
        wl = self._wl()
        now = time.time()

        # 群聊：白名单群 + 必须 @
        if not event.is_private_chat():
            gid = str(event.get_group_id() or "")
            groups = wl.get("groups", GROUP_WHITELIST)
            if groups and gid not in groups:
                logger.info(f"[risk_guard] 群 {gid} 不在白名单，忽略")
                event.stop_event()
                return
            if wl.get("group_require_at", GROUP_REQUIRE_AT) and not event.is_wake_up():
                logger.info(f"[risk_guard] 群 {gid} 未 @ 机器人，忽略")
                event.stop_event()
                return
        # 私聊：open_private=true 时所有人可用，否则只认名单
        elif not wl.get("open_private", False):
            priv = wl.get("private", PRIVATE_WHITELIST)
            if priv and uid not in priv:
                logger.info(f"[risk_guard] 私聊 {uid} 不在白名单，忽略")
                event.stop_event()
                return

        # 单人冷却，防止一个人刷屏把全局配额吃光
        per_user = float(wl.get("per_user_cooldown", PER_USER_COOLDOWN))
        if per_user > 0 and now - self.last_user.get(uid, 0) < per_user:
            logger.info(f"[risk_guard] 用户 {uid} 冷却中，忽略")
            event.stop_event()
            return

        sid = event.unified_msg_origin

        if now - self.last_reply.get(sid, 0) < SESSION_COOLDOWN:
            logger.info(f"[risk_guard] {sid} 冷却中，忽略")
            event.stop_event()
            return

        self._gc(now)
        if len(self.state["hour"]) >= HOURLY_LIMIT or len(self.state["day"]) >= DAILY_LIMIT:
            logger.warning(
                f"[risk_guard] 配额用尽 小时={len(self.state['hour'])} 天={len(self.state['day'])}"
            )
            event.stop_event()
            if NOTICE_ON_LIMIT and now - self.last_notice.get(sid, 0) > NOTICE_INTERVAL:
                self.last_notice[sid] = now
                event.set_result(event.plain_result("我先歇会儿，晚点再聊。"))
            return

        await asyncio.sleep(random.uniform(*DELAY_RANGE))
        self.last_reply[sid] = time.time()
        self.last_user[uid] = time.time()

    # ---------- 计数 ----------
    @filter.on_decorating_result()
    async def count(self, event: AstrMessageEvent) -> None:
        res = event.get_result()
        if not res or not getattr(res, "chain", None):
            return
        now = time.time()
        self._gc(now)
        self.state["hour"].append(now)
        self.state["day"].append(now)
        self._save()
