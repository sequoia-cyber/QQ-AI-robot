# -*- coding: utf-8 -*-
"""对任意语音目录做「按人」分类：以已知说话人为锚点，其余人自动聚类分簇。

用法：
  python classify_folder.py <目标目录> [--ref 参考目录] [--out 输出目录] [--thr 0.55]

逻辑：
  1. 用 --ref 目录（默认 sorted/tjy）建目标说话人声纹中心
  2. 目标目录每个文件算余弦相似度
       >= thr            -> 目标说话人（tjy）
       thr-0.08 ~ thr    -> 存疑，单独放 _review
       < thr-0.08        -> 其他人，再对这些人做平均链接聚类，成簇
  3. 复制到 out/tjy、out/_review、out/其他-簇N
输出 report.csv 便于核对。
"""
import os, sys, json, glob, shutil, csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from speaker_onnx import embed, collect, avg_linkage_cluster  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))


def build_centroid(ref_dir):
    fs = collect(ref_dir)
    vs = []
    for i, p in enumerate(fs):
        v, _, _ = embed(p, "ref_%d" % i)
        if v is not None:
            vs.append(v)
    if not vs:
        raise RuntimeError("参考目录没有可用音频: " + ref_dir)
    E = np.stack(vs)
    c = E.mean(axis=0)
    c /= np.linalg.norm(c)
    print(f"参考集: {len(vs)} 条")
    return c


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    target = args[0]
    ref_dir = os.path.join(HERE, "sorted", "tjy")
    out = os.path.join(HERE, "sorted_big")
    thr = 0.55
    for i, a in enumerate(args):
        if a == "--ref":
            ref_dir = args[i + 1]
        elif a == "--out":
            out = args[i + 1]
        elif a == "--thr":
            thr = float(args[i + 1])
    gray = thr - 0.08

    cen = build_centroid(ref_dir)
    files = collect(target)
    print(f"目标: {target}  共 {len(files)} 个文件")

    rows, other_embs, other_names = [], [], []
    for i, p in enumerate(files):
        name = os.path.basename(p)
        try:
            v, f0, dur = embed(p, "bg_%d" % i)
        except Exception as e:
            rows.append((name, "", "", "", "解码失败:" + str(e)[:60]))
            continue
        if v is None:
            rows.append((name, "", "", "", "过短跳过"))
            continue
        s = float(v.dot(cen))
        rows.append([name, round(dur, 1), round(f0, 1), round(s, 3), ""])
        if s < gray:
            other_embs.append(v)
            other_names.append(name)

    # 其他人聚类
    groups = {}
    if other_embs:
        cl = avg_linkage_cluster(other_embs, 0.55)
        cl.sort(key=len, reverse=True)
        for ci, c in enumerate(cl):
            for k in c:
                groups[other_names[k]] = ci
        print(f"其他说话人分簇: {len(cl)} 簇 -> " + ", ".join(str(len(c)) for c in cl))

    os.makedirs(out, exist_ok=True)
    buckets = {"tjy": os.path.join(out, "tjy"),
               "_review": os.path.join(out, "_review")}
    for d in buckets.values():
        os.makedirs(d, exist_ok=True)

    for r in rows:
        name, s = r[0], r[3]
        if not s:
            continue
        if s >= thr:
            dst = buckets["tjy"]
        elif s >= gray:
            dst = buckets["_review"]
        else:
            gi = groups.get(name, 99)
            dst = os.path.join(out, f"其他-簇{gi}")
            os.makedirs(dst, exist_ok=True)
        try:
            shutil.copy2(os.path.join(target, name), os.path.join(dst, name))
        except Exception:
            pass

    rep = os.path.join(out, "report.csv")
    with open(rep, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["文件", "时长s", "基频Hz", "与tjy相似度", "备注"])
        for r in rows:
            w.writerow(r)
    n_t = sum(1 for r in rows if r[3] and r[3] >= thr)
    n_r = sum(1 for r in rows if r[3] and gray <= r[3] < thr)
    print(f"\n完成: tjy={n_t}  存疑={n_r}  其他={len(other_embs)}")
    print("输出:", out)
    print("报表:", rep)


if __name__ == "__main__":
    main()
