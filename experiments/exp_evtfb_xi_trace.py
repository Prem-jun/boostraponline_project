"""บันทึกค่า xi ราย chunk ของ W-POT และทดสอบว่าการทำให้ xi เปลี่ยนช้าช่วยหรือไม่

คำถาม
  1. xi ที่ประมาณได้แกว่งเท่าใด และตรงกับค่าที่ทฤษฎีคาด ((1+xi)/sqrt(N_u)) หรือไม่
  2. ความคลาดเคลื่อนของเส้นอธิบายได้ด้วยความคลาดเคลื่อนของ xi เท่าใด
  3. ถ้าเฉลี่ย xi ข้ามเวลา (EWMA) หรือกำหนด xi = 0 แล้วให้ u และ sigma ปรับเร็วเหมือนเดิม
     ความคลาดเคลื่อนบน stream คงที่ลดลงหรือไม่ และความล่าช้าหลังการเลื่อน +-1 sigma เปลี่ยนหรือไม่

ใช้เฉพาะขอบบน alpha/2 = 0.0005 ตัวสร้างข้อมูลและตัว fit เดียวกับ exp_evtfb_pilot_q1.py
ใช้:  .conda/bin/python experiments/exp_evtfb_xi_trace.py --dist normal --phi 0
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_evtfb_pilot_q1 import (BURN, DISTS, K, M, curve_delay, gpd_fit,   # noqa: E402
                                make_stream, oracle_far)

W_LIST = [10, 20, 40]
LAMS = [0.05, 0.02]          # อัตราของ EWMA ของ xi (ครึ่งชีวิตราว 14 และ 34 chunk)


def bound_from(u, xi, sg, r):
    if abs(xi) < 1e-8:
        return u - sg * np.log(r)
    return u + sg / xi * (r ** (-xi) - 1.0)


def run_rep(args):
    dist_name, phi, n_chunks, shift_sd, c0, p, seed = args
    rng = np.random.default_rng(seed)
    X, delta = make_stream(dist_name, phi, n_chunks, shift_sd, c0, rng)
    dist, _ = DISTS[dist_name]
    tops = np.sort(np.partition(X, K - M, axis=1)[:, K - M:], axis=1)
    thr = tops[:, 0]
    T = n_chunks - BURN
    out = {}
    for W in W_LIST:
        keys = ["mle"] + [f"ewma{l}" for l in LAMS] + ["xi0"]
        far = {k: np.empty(T) for k in keys}
        xi_hat = np.full(T, np.nan)
        nu_arr = np.zeros(T)
        xs = {l: None for l in LAMS}
        for t in range(BURN, n_chunks):
            vals = tops[t - W:t].ravel()
            u = thr[t - W:t].max()
            exc = vals[vals > u] - u
            nu = exc.size
            r = p * W * K / nu
            xi, sg, _ = gpd_fit(exc)
            i = t - BURN
            xi_hat[i], nu_arr[i] = xi, nu
            mean_exc = exc.mean()
            far["mle"][i] = oracle_far(dist, 1, bound_from(u, xi, sg, r), delta[t])
            for l in LAMS:
                xs[l] = xi if xs[l] is None else (1 - l) * xs[l] + l * xi
                # เมื่อกำหนด xi แล้ว ประมาณ sigma จากค่าเฉลี่ยของส่วนเกิน: E[ส่วนเกิน] = sigma/(1 - xi)
                far[f"ewma{l}"][i] = oracle_far(dist, 1, bound_from(u, xs[l], mean_exc * (1 - xs[l]), r), delta[t])
            far["xi0"][i] = oracle_far(dist, 1, bound_from(u, 0.0, mean_exc, r), delta[t])
        out[W] = {"far": far, "xi": xi_hat, "nu": nu_arr}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", default="normal")
    ap.add_argument("--phi", type=float, default=0.0)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--reps-stat", type=int, default=40)
    ap.add_argument("--reps-shift", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default="results/evtfb_pilot")
    a = ap.parse_args()
    p = a.alpha / 2
    t0 = time.time()
    pre, post = 100, 250
    c0 = BURN + pre
    with Pool(a.procs) as pool:
        stat = pool.map(run_rep, [(a.dist, a.phi, BURN + 400, 0.0, 0, p, a.seed + i) for i in range(a.reps_stat)])
        shift = {sd: pool.map(run_rep, [(a.dist, a.phi, c0 + post, sd, c0, p, a.seed + 50000 + i)
                                        for i in range(a.reps_shift)]) for sd in (1.0, -1.0)}

    res = {}
    print(f"# {a.dist} phi={a.phi} alpha={a.alpha}  reps {a.reps_stat}/{a.reps_shift}")
    for W in W_LIST:
        xi = np.array([r[W]["xi"] for r in stat])
        nu = np.array([r[W]["nu"] for r in stat])
        lf = np.log(np.array([r[W]["far"]["mle"] for r in stat]) / p)
        ok = np.isfinite(lf) & np.isfinite(xi)
        # สหสัมพันธ์ภายใน replicate ระหว่าง xi กับ log(oracle FAR/เป้า) หักค่าเฉลี่ยราย replicate ออกก่อน
        xc = (xi - np.nanmean(xi, axis=1, keepdims=True))[ok]
        fc = (lf - np.nanmean(np.where(np.isfinite(lf), lf, np.nan), axis=1, keepdims=True))[ok]
        corr = float(np.corrcoef(xc, fc)[0, 1])
        lag1 = float(np.mean([np.corrcoef(x[:-1], x[1:])[0, 1] for x in xi]))
        row = {"xi_mean": float(xi.mean()), "xi_sd_within": float(xi.std(axis=1).mean()),
               "xi_sd_theory": float((1 + xi.mean()) / np.sqrt(nu.mean())), "nu_mean": float(nu.mean()),
               "xi_lag1": lag1, "corr_xi_logfar": corr, "methods": {}}
        print(f"\nW={W}  N_u เฉลี่ย {nu.mean():.0f}  xi เฉลี่ย {xi.mean():+.3f}  sd ภายใน replicate {row['xi_sd_within']:.3f} "
              f"(ทฤษฎีแบบอิสระ {row['xi_sd_theory']:.3f})  lag-1 {lag1:.2f}  corr(xi, log FAR) {corr:+.2f} (R2 {corr * corr:.2f})")
        for k in stat[0][W]["far"]:
            F = np.array([r[W]["far"][k] for r in stat])
            err = float(np.median(np.median(np.abs(F / p - 1), axis=1)))
            farm = float(F.mean() / p)
            du = curve_delay(np.array([r[W]["far"][k][pre:] for r in shift[1.0]]), p)
            dd = curve_delay(np.array([r[W]["far"][k][pre:] for r in shift[-1.0]]), p)
            row["methods"][k] = {"err": err, "far_over_target": farm, "delay_up": du, "delay_down": dd}
            print(f"   {k:10s} err {err:5.3f}  FAR/เป้า {farm:5.2f}  ล่าช้าขึ้น {du:5.1f}  ลง {dd:5.1f}")
        res[W] = row

    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.dist}_phi{a.phi}_a{a.alpha}"
    with open(os.path.join(a.out, f"xitrace_{tag}.json"), "w") as fh:
        json.dump({"args": vars(a), "res": res, "seconds": time.time() - t0}, fh, indent=1)
    np.save(os.path.join(a.out, f"xitrace_{tag}_rep0.npy"),
            np.array([stat[0][W]["xi"] for W in W_LIST]))
    print(f"\n{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
