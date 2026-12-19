# QQ AI 机器人（NapCat + AstrBot + Ollama 全本地）

全免费链路：QQ 小号 → NapCat(OneBot v11) → AstrBot → 本地 Ollama，附带看图、语音条、语音克隆与浏览器语音通话。

```
QQ 小号 ──NapCat(6099/WebUI, 6199/WS)──> AstrBot(6185) ──> Ollama(11434) qwen2.5:7b
                                            ├─ vision_bridge → minicpm-v:8b（看图）
                                            ├─ TTS → voice_clone(8002) F5-TTS 克隆音色
                                            ├─ STT(8001) faster-whisper（语音通话/听语音）
                                            └─ risk_guard 风控（延迟/冷却/配额/白名单）
```

## 1. 组件与端口

| 服务 | 端口 | 说明 |
|---|---|---|
| AstrBot 面板 | 6185 | 默认 `astrbot` / 自设密码 |
| aiocqhttp 反向 WS | 6199 | NapCat 连这里，需 token |
| NapCat WebUI | 6099 | 扫码登录 QQ |
| 语音通话网页 | 6888 | 浏览器点拨打 |
| 本地 STT | 8001 | OpenAI 兼容 `/v1/audio/transcriptions` |
| 语音克隆 TTS | 8002 | OpenAI 兼容 `/v1/audio/speech` |

## 2. 依赖安装（Windows）

```bat
uv venv .venv --python 3.12
uv pip install astrbot
:: torch 用官方源（国内 PyPI 极慢，直接下 wheel 再用本地文件装）
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
uv pip install f5-tts --no-deps
uv pip install accelerate cached_path pypinyin rjieba soundfile hydra-core unidecode tomli tqdm safetensors wandb xxhash
uv pip install -i https://mirrors.aliyun.com/pypi/simple/ librosa transformers==4.46.3 datasets==3.2.0
uv pip install -i https://mirrors.aliyun.com/pypi/simple/ --no-deps tokenizers==0.20.3 huggingface-hub==0.26.5 x-transformers==1.31.14
uv pip install -i https://mirrors.aliyun.com/pypi/simple/ antlr4-python3-runtime==4.9.3 omegaconf==2.3.0 google-cloud-storage boto3 encodec
uv pip install faster-whisper edge-tts imageio-ffmpeg audioread
```

模型：
```bat
ollama pull qwen2.5:7b-instruct-q4_K_M   :: 聊天
ollama pull minicpm-v:8b                 :: 看图
```

## 3. 配置位置

| 要改什么 | 改哪里 |
|---|---|
| 聊天模型 | `astrbot\data\cmd_config.json` → `provider[id=ollama].model` |
| 人格设定 | 面板「人格」页，或 `data\data_v4.db` 表 `personas.system_prompt` |
| 风控（延迟/冷却/配额/白名单） | `astrbot\data\plugins\risk_guard\main.py` 顶部 + `whitelist.json`（改完即时生效） |
| QQ 号 / 群号白名单 | `plugins\risk_guard\whitelist.json` |
| WS token | `cmd_config.json` → `platform[0].ws_reverse_token`，NapCat 的 `onebot11_<QQ>.json` 要一致 |
| 语音克隆音色 | `voice_clone\tts_server.py` → `VOICES`（参考音放 `refs\`，同时写参考文本） |
| TTS 触发概率 | `cmd_config.json` → `provider_tts_settings.trigger_probability` |

## 4. 启动

双击 `启动机器人.bat`（依次起 Ollama / STT / 克隆 TTS / AstrBot / NapCat）。
首次或换机需在 NapCat 扫码登录小号；同机可用 `-q <QQ号>` 快速登录。

## 5. 语音克隆

```bat
python voice_clone\tts_server.py        :: 起服务，浏览器开 http://127.0.0.1:8002/
```
- 参考音要求：单人、无伴奏、3–15 秒、信噪比高
- 4060Ti 实测：12 字约 1.9 秒，RTF≈0.5（nfe_step=24）
- 声纹校验：克隆音与本人相似度 0.69–0.80（同人阈值 >0.55）

## 6. 说话人分类工具

```bat
python voice_clone\speaker_onnx.py <目录>              :: 聚类，输出 cluster_result.json
python voice_clone\classify_folder.py <目录> --ref <参考目录> --out <输出>
```
WeSpeaker ResNet34-LM ONNX + Kaldi fbank（纯 numpy），无需 torch。

## 7. 风险提示

- 小号不要绑支付、不要加重要好友；前 3 天只在自己的群/私聊测试
- 默认 120 条/时、500 条/天、会话 3 秒冷却、每人 8 秒冷却
- 群聊默认「只 @ 才回」；私聊默认白名单制
- 语音克隆仅用于本人授权的音色，上传/传播他人语音可能违法
- 本项目不含任何账号凭据；`config.sample.json` 需自行填 QQ、token、密码

## 8. 目录

```
astrbot/data/plugins/risk_guard      风控插件
astrbot/data/plugins/vision_bridge   看图桥接
stt/server.py                        本地 STT（faster-whisper）
voice_clone/tts_server.py            克隆 TTS + 网页入口
voice_clone/speaker_onnx.py          声纹聚类
voice_clone/classify_folder.py       按人分类
scripts/启动机器人.bat                一键启动
```

## 9. 上传到 GitHub

本机 `hosts` 把 `github.com` / `api.github.com` 指向了 `127.0.0.1`，git 还会报 `CRYPT_E_NO_REVOCATION_CHECK`，先修：

```bat
git config --global http.schannelCheckRevoke false
```

推送（token 只在命令行出现一次，不写进 .git/config）：

```bat
git remote add origin https://github.com/<用户名>/qq-ai-robot.git
git -c http.extraHeader="Authorization: Basic <base64(x-access-token:TOKEN)>" push -u origin master
```

或用 API 创建仓库（需要 token 具备 **Administration: Read and write** 或经典 token 的 `repo` 权限）：

```bash
curl --resolve api.github.com:443:20.205.243.168 -X POST \
  -H "Authorization: Bearer $GITHUB_TOKEN" \
  -H "Accept: application/vnd.github+json" \
  https://api.github.com/user/repos \
  -d '{"name":"qq-ai-robot","private":true}'
```

## 10. 已知环境坑（本机实测）

| 现象 | 原因 | 解决 |
|---|---|---|
| `llama-server process has terminated: exit status 5` | Ollama 0.32 自带 `cuda_v13` 缺 `cudart64_13.dll`，驱动 610.x 下 GPU 初始化失败 | `set OLLAMA_LLM_LIBRARY=cuda_v12` 后再 `ollama serve` |
| `model not found` | 桌面版把模型放在 `D://models` | `set OLLAMA_MODELS=D://models` |
| PyPI 下 torch 只有 120MB CPU 版且 0.2MB/s | 国内直连 PyPI 极慢 | 从 download.pytorch.org 直下 cu121 wheel（15MB/s）再本地安装 |
| 模型下载慢 | ollama registry 2-4MB/s | **优先去魔搭社区（ModelScope）下 GGUF，再 `ollama create`** |

## 11. 语音克隆：导入 MP3 / 现场录音（2026-12-19）

- 页面：`voice_clone/ui.html`（Apple HIG 风格，明暗自动；tokens 取自 apple-design skill）
- 接口：`POST /api/voices`（multipart: file / name / text，text 为空则调 STT 8001 自动识别）、`POST /api/transcribe`、`DELETE /api/voices/{id}`；自定义音色存 `refs/u_*.wav` + `refs/voices.json`
- 解码：优先 soundfile（mp3 / wav / ogg-opus / flac），webm 才回退 ffmpeg；浏览器录音优先 `audio/ogg;codecs=opus`
- 坑：后台服务里 ffmpeg 偶发 rc=5（空 stderr）→ 重试 + 退避；子进程加 `stdin=DEVNULL, CREATE_NO_WINDOW`
