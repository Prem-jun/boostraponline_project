"""ตรวจว่า UCR Anomaly Archive ใช้กับงานตั้งเส้นตัดสินได้หรือไม่ (pre-mortem รอบสาม ข้อ C1, C3)

นับจากไฟล์ข้อมูลเท่านั้น ไม่รันวิธีตั้งเส้นใด ๆ
  1. จำนวนอนุกรม ความยาวช่วง train จำนวนแหล่งที่มา
  2. ความผิดปกติมีค่าเกินช่วงของช่วง train หรือไม่ (กลุ่ม "เกินช่วง")
  3. ระดับปกติเปลี่ยนระหว่างช่วง train กับช่วงทดสอบหรือไม่

ใช้:  .conda/bin/python -I experiments/exp_ucr_suitability.py datasets/ucr_anomaly results/ucr_suitability
"""
import csv
import glob
import os
import re
import sys

import numpy as np


def load(path):
    with open(path) as fh:
        return np.array(fh.read().split(), dtype=float)


def source_of(stem):
    """ชื่อแหล่งที่มา: ตัดเลขนำหน้า คำว่า UCR_Anomaly คำนำ DISTORTED/NOISE และเลขท้ายชื่อ"""
    s = re.sub(r"^\d+_UCR_Anomaly_", "", stem)
    s = re.sub(r"_\d+_\d+_\d+$", "", s)
    s = re.sub(r"^(DISTORTED|NOISE)", "", s)
    base = re.sub(r"\d+$", "", s)          # แหล่งหยาบ: ตัดเลขท้ายชื่อด้วย
    return s, base


def main():
    root, out = sys.argv[1], sys.argv[2]
    files = sorted(glob.glob(os.path.join(root, "**", "*UCR_Anomaly_*.txt"), recursive=True))
    rows = []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        m = re.search(r"_(\d+)_(\d+)_(\d+)$", stem)
        if not m:
            print("skip (ชื่อไฟล์ไม่ตรงรูปแบบ):", stem)
            continue
        tr, a0, a1 = (int(v) for v in m.groups())
        x = load(f)
        n = x.size
        train = x[:tr]
        anom = x[a0 - 1:a1]                               # ดัชนีในชื่อไฟล์เริ่มที่ 1
        pad = 100                                         # เว้นรอบช่วงความผิดปกติ
        normal_test = np.concatenate([x[tr:max(a0 - 1 - pad, tr)], x[min(a1 + pad, n):]])
        src, base = source_of(stem)
        sd = train.std() if train.std() > 0 else np.nan
        r = {"file": stem, "source": src, "source_base": base, "n": n, "train": tr,
             "anom_len": a1 - a0 + 1, "normal_test": normal_test.size,
             # ---- ข้อ 2: ความผิดปกติเกินช่วงของ train หรือไม่
             "exceed_range": int((anom > train.max()).any() or (anom < train.min()).any()),
             # ขนาดที่เกิน เทียบ sd ของ train (0 ถ้าไม่เกิน)
             "exceed_sd": float(max(anom.max() - train.max(), train.min() - anom.min(), 0) / sd),
             # จุดปกติในช่วงทดสอบก็เกินช่วงของ train ด้วยหรือไม่ (ถ้าใช่ เส้นคงที่จะเตือนผิด)
             "normal_exceed_range": int(normal_test.size > 0 and
                                        ((normal_test > train.max()).any() or (normal_test < train.min()).any())),
             # ---- ข้อ 3: ระดับปกติเปลี่ยนหรือไม่
             "mean_shift_sd": float((normal_test.mean() - train.mean()) / sd) if normal_test.size else np.nan,
             "sd_ratio": float(normal_test.std() / sd) if normal_test.size else np.nan}
        # อัตราที่จุดปกติของช่วงทดสอบหลุดขอบคงที่จาก train ที่ระดับ p ต่อข้าง หารด้วย p
        for a in (0.01, 0.001):
            p = a / 2
            lo, hi = np.quantile(train, [p, 1 - p])
            if normal_test.size:
                r[f"far_ratio_up_a{a}"] = float((normal_test > hi).mean() / p)
                r[f"far_ratio_lo_a{a}"] = float((normal_test < lo).mean() / p)
            else:
                r[f"far_ratio_up_a{a}"] = r[f"far_ratio_lo_a{a}"] = np.nan
            r[f"anom_hit_a{a}"] = int((anom > hi).any() or (anom < lo).any())
        rows.append(r)

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "ucr_suitability.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def col(k):
        return np.array([r[k] for r in rows], dtype=float)

    N = len(rows)
    q = lambda v: np.nanquantile(v, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).round(2)
    print(f"# อนุกรม {N} · แหล่งที่มา (ละเอียด) {len({r['source'] for r in rows})} · "
          f"แหล่งที่มา (หยาบ) {len({r['source_base'] for r in rows})}")
    print("ความยาวทั้งอนุกรม   min/10%/25%/50%/75%/90%/max:", q(col("n")))
    print("ความยาวช่วง train                              :", q(col("train")))
    print("ความยาวความผิดปกติ                             :", q(col("anom_len")))
    print("จุดปกติในช่วงทดสอบ                             :", q(col("normal_test")))
    tr = col("train")
    for k in (100, 500):
        print(f"ช่วง train < 10 chunk (k={k}): {(tr < 10 * k).sum()} · < 40 chunk: {(tr < 40 * k).sum()}")
    for a in (0.01, 0.0027, 0.001):
        print(f"จุดปกติในช่วงทดสอบ < 5 หน้าต่างขนาด 40/α (α={a}): {(col('normal_test') < 5 * 40 / a).sum()}")

    ex = col("exceed_range")
    print(f"\n## ข้อ 2  ความผิดปกติเกินช่วงของ train: {int(ex.sum())}/{N} = {ex.mean():.1%}")
    by = {}
    for r in rows:
        by.setdefault(r["source_base"], []).append(r["exceed_range"])
    print(f"   นับตามแหล่ง (หยาบ): {sum(1 for v in by.values() if any(v))}/{len(by)} แหล่งมีอย่างน้อยหนึ่งอนุกรมที่เกินช่วง")
    print("   ขนาดที่เกิน (sd ของ train) ในกลุ่มเกินช่วง:", q(col("exceed_sd")[ex == 1]))
    print(f"   เกินช่วง และจุดปกติของช่วงทดสอบไม่เกินช่วง: {int(((ex == 1) & (col('normal_exceed_range') == 0)).sum())}")
    print(f"   จุดปกติของช่วงทดสอบเกินช่วงของ train: {int(col('normal_exceed_range').sum())}/{N}")
    for a in (0.01, 0.001):
        print(f"   ขอบคงที่จาก quantile ของ train (α={a}) จับความผิดปกติได้อย่างน้อยหนึ่งจุด: "
              f"{int(col(f'anom_hit_a{a}').sum())}/{N}")

    print("\n## ข้อ 3  ระดับปกติเปลี่ยนระหว่าง train กับช่วงทดสอบ")
    ms, sr = np.abs(col("mean_shift_sd")), col("sd_ratio")
    print("   |ค่าเฉลี่ยเลื่อน| (sd):", q(ms), f"· > 0.5 sd: {(ms > 0.5).sum()} · > 1 sd: {(ms > 1).sum()}")
    print("   อัตราส่วน sd        :", q(sr), f"· นอก [0.8, 1.25]: {((sr < 0.8) | (sr > 1.25)).sum()}")
    for a in (0.01, 0.001):
        up, lo = col(f"far_ratio_up_a{a}"), col(f"far_ratio_lo_a{a}")
        worst = np.maximum(up, lo)
        print(f"   ขอบคงที่ α={a}: FAR ของจุดปกติในช่วงทดสอบ หารเป้า (ข้างที่แย่กว่า):", q(worst),
              f"· > 2 เท่า: {(worst > 2).sum()} · > 5 เท่า: {(worst > 5).sum()} · ทั้งสองข้าง = 0: {((up == 0) & (lo == 0)).sum()}")


if __name__ == "__main__":
    main()
