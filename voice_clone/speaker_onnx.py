# -*- coding: utf-8 -*-
"""声纹精确分类：WeSpeaker ResNet34-LM (ONNX) + Kaldi fbank(numpy) + 平均链接聚类。
不依赖 torch。用法：
  python speaker_onnx.py <音频目录> [--out out.json]
支持 mp3/wav/amr/silk(需 ffmpeg 可解)。
"""
import os, sys, json, glob, subprocess, wave, math
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "wespeaker_resnet34.onnx")
TMP = os.path.join(HERE, "tmp")
SR = 16000
NFFT = 512
WIN = 400          # 25ms
HOP = 160          # 10ms
NMEL = 80
LOW_F, HIGH_F = 20.0, 8000.0
PREEMPH = 0.97


def _mel(f):
    return 1127.0 * np.log(1.0 + f / 700.0)


def _mel_inv(m):
    return 700.0 * (np.exp(m / 1127.0) - 1.0)


def mel_bank():
    mels = np.linspace(_mel(LOW_F), _mel(HIGH_F), NMEL + 2)
    hz = _mel_inv(mels)
    bins = np.floor((NFFT + 1) * hz / SR).astype(int)
    fb = np.zeros((NMEL, NFFT // 2 + 1), dtype=np.float64)
    for m in range(1, NMEL + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        if c == l:
            c = l + 1
        if r == c:
            r = c + 1
        for k in range(l, c):
            if 0 <= k < fb.shape[1]:
                fb[m - 1, k] = (k - l) / (c - l)
        for k in range(c, r):
            if 0 <= k < fb.shape[1]:
                fb[m - 1, k] = (r - k) / (r - c)
    return fb


FB = mel_bank()
WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / (WIN - 1))) ** 0.85


def fbank(x):
    """x: float32 mono 16k -> (T,80) log-mel, Kaldi 风格"""
    if x.size < WIN:
        x = np.pad(x, (0, WIN - x.size))
    x = np.append(x[0], x[1:] - PREEMPH * x[:-1])
    n = 1 + (x.size - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    fr = x[idx] * WINDOW
    spec = np.abs(np.fft.rfft(fr, NFFT)) ** 2
    feat = np.log(np.maximum(spec @ FB.T, 1e-10))
    return feat.astype(np.float32)


def load_audio(path, tag):
    os.makedirs(TMP, exist_ok=True)
    wav = os.path.join(TMP, tag + ".wav")
    if not os.path.exists(wav):
        p = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", path,
             "-ac", "1", "-ar", str(SR), wav],
            capture_output=True)
        if p.returncode != 0:
            raise RuntimeError("ffmpeg失败: " + p.stderr.decode("utf-8", "ignore")[:200])
    with wave.open(wav) as w:
        raw = w.readframes(w.getnframes())
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return a


def f0_median(x, sr=SR):
    """自相关估基频中位数（只看有声帧），用于识别高音/夹子音"""
    win, hop = 1024, 320
    lo, hi = int(sr / 450), int(sr / 60)
    vals = []
    if x.size < win:
        return 0.0
    idx = np.arange(win)[None, :] + hop * np.arange(1 + (x.size - win) // hop)[:, None]
    fr = x[idx]
    fr = fr - fr.mean(axis=1, keepdims=True)
    energy = (fr ** 2).mean(axis=1)
    thr = max(1e-5, energy.mean() * 0.5)
    for i, s in enumerate(fr):
        if energy[i] < thr:
            continue
        ac = np.correlate(s, s, mode="full")[win - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[lo:hi]
        if seg.size == 0:
            continue
        k = int(np.argmax(seg)) + lo
        if ac[k] > 0.3:
            vals.append(sr / k)
    return float(np.median(vals)) if vals else 0.0


_sess = None


def sess():
    global _sess
    if _sess is None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        _sess = ort.InferenceSession(MODEL, sess_options=so,
                                     providers=["CPUExecutionProvider"])
    return _sess


def embed(path, tag):
    a = load_audio(path, tag)
    if a.size < SR // 2:            # 太短，跳过
        return None, None, a.size / SR
    f = fbank(a)
    # 去掉静音段：能量最低 10% 的帧裁掉
    e = f.mean(axis=1)
    keep = e > np.percentile(e, 10)
    f = f[keep]
    f = f - f.mean(axis=0, keepdims=True)   # utterance-level CMN
    if f.shape[0] < 20:
        return None, None, a.size / SR
    out = sess().run(None, {"feats": f[None, :, :].astype(np.float32)})[0][0]
    v = out / (np.linalg.norm(out) + 1e-9)
    return v, f0_median(a), a.size / SR


def avg_linkage_cluster(embs, thr):
    """简单平均链接层次聚类（cosine 相似度 >= thr 归并）"""
    n = len(embs)
    clusters = [[i] for i in range(n)]

    def sim(a, b):
        A = np.stack([embs[i] for i in a])
        B = np.stack([embs[i] for i in b])
        return float((A @ B.T).mean())

    while True:
        best, pair = -1.0, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                s = sim(clusters[i], clusters[j])
                if s > best:
                    best, pair = s, (i, j)
        if pair is None or best < thr:
            break
        i, j = pair
        clusters[i] += clusters[j]
        clusters.pop(j)
    return clusters


def collect(directory):
    exts = (".mp3", ".wav", ".amr", ".silk", ".m4a", ".ogg", ".flac", ".slk")
    fs = [p for p in glob.glob(os.path.join(directory, "*"))
          if os.path.splitext(p)[1].lower() in exts]
    return sorted(fs)


def main():
    directory = sys.argv[1] if len(sys.argv) > 1 else r"F:\silk2mp3-master\silk2mp3-master\windows"
    thr = 0.55
    for i, a in enumerate(sys.argv):
        if a == "--thr":
            thr = float(sys.argv[i + 1])
    files = collect(directory)
    print(f"文件数: {len(files)}  thr={thr}\n")
    recs, embs, names = [], [], []
    for p in files:
        name = os.path.basename(p)
        try:
            v, f0, dur = embed(p, "spk_%d" % len(recs))
        except Exception as e:
            print(f"  !! {name}: {e}")
            continue
        recs.append({"file": name, "dur": round(dur, 2), "f0": round(f0, 1),
                     "emb_ok": v is not None})
        if v is not None:
            embs.append(v)
            names.append(name)
    print(f"可用样本: {len(embs)}\n")

    clusters = avg_linkage_cluster(embs, thr)
    clusters.sort(key=len, reverse=True)
    idx_of = {n: i for i, n in enumerate(names)}
    assign = {}
    for ci, c in enumerate(clusters):
        for k in c:
            assign[names[k]] = ci
    for r in recs:
        r["cluster"] = assign.get(r["file"])

    print("=== 聚类结果（按簇大小）===")
    for ci, c in enumerate(clusters):
        members = [names[k] for k in c]
        sub = np.stack([embs[k] for k in c])
        intra = float((sub @ sub.T)[np.triu_indices(len(c), 1)].mean()) if len(c) > 1 else 1.0
        f0s = [r["f0"] for r in recs if r["file"] in members and r["f0"]]
        print(f"[簇{ci}] n={len(c)} 内部相似度={intra:.3f} 基频中位={np.median(f0s) if f0s else 0:.0f}Hz")
        for m in members:
            r = next((x for x in recs if x["file"] == m), None)
            print(f"    {m}  {r['dur']}s  f0={r['f0']}")

    print("\n=== 簇间相似度 ===")
    if len(clusters) > 1:
        cen = [np.mean(np.stack([embs[k] for k in c]), axis=0) for c in clusters]
        cen = [x / np.linalg.norm(x) for x in cen]
        M = np.stack(cen) @ np.stack(cen).T
        hdr = "      " + "".join(f"  簇{i:<4}" for i in range(len(cen)))
        print(hdr)
        for i, row in enumerate(M):
            print(f"簇{i:<4}" + "".join(f"  {v:5.2f}" for v in row))

    out = os.path.join(HERE, "cluster_result.json")
    json.dump(recs, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入", out)


if __name__ == "__main__":
    main()
