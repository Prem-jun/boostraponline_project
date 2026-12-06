"""Pilot ข้อ 1 ของ designs/evt-streaming-bounds.md

คำถาม: ที่ alpha/2 = 0.0005 เมื่อเทียบที่ความเร็วเท่ากัน W-POT มีความคลาดเคลื่อน
oracle FAR ราย chunk ต่ำกว่าวิธีป้อนกลับหนึ่งบิต (quantile tracking, ACI) และ
วิธีที่ใช้ขนาดแต่ไม่ใช้ EVT (quantile เชิงประจักษ์ของคลัง, EWSA) หรือไม่

ผลของแต่ละวิธีและแต่ละค่าความเร็วคือจุดหนึ่งจุดบนระนาบ
  แกนนอน: ความล่าช้าในการปรับตัวหลังการเลื่อนถาวร +1 sigma (chunk)
  แกนตั้ง: ความคลาดเคลื่อน oracle FAR ราย chunk บน stream คงที่

สิ่งที่ยังไม่มีในไฟล์นี้: ECI, Conformal PID, DtACI, SPOT, วิธีผสม POT-FB
EWSA เขียนจากความจำของ Claude ยังไม่ได้ตรวจกับ Chen, Lambert & Pinheiro (KDD 2000)

ใช้:  .conda/bin/python experiments/exp_evtfb_pilot_q1.py --dist normal --phi 0
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy import optimize, signal, stats

K = 500          # ขนาด chunk
TAU = 0.05       # สัดส่วนค่าปลายราย chunk
M = int(np.ceil(TAU * K))   # 25 ค่าต่อข้างต่อ chunk
BURN = 40        # ช่วงเริ่มต้น (chunk)
W_LIST = [2, 4, 10, 20, 40]
QT_C = [round(float(v), 4) for v in np.geomspace(0.005, 0.5, 13)]
ECI_C = [0.005]   # ECI ในรูปที่ดัดแปลงใช้ไม่ได้ (FAR ราว 230 เท่าของเป้า) เก็บไว้ค่าเดียวเป็นหลักฐาน
ACI_G = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4]
ACI_W = 10
EWSA_W = [0.01, 0.02, 0.035, 0.05, 0.07, 0.1, 0.15]
BAND = (0.8, 1.25)

DISTS = {
    "normal": (stats.norm(), 1.0),
    "t4": (stats.t(4), np.sqrt(2.0)),
    "uniform": (stats.uniform(), np.sqrt(1.0 / 12.0)),
}


# ---------------------------------------------------------------- GPD
def gpd_mom(y):
    mean, var = y.mean(), y.var()
    if var <= 0:
        return 0.0, max(mean, 1e-12)
    r = mean * mean / var
    return 0.5 * (1.0 - r), 0.5 * mean * (r + 1.0)


def gpd_fit(y):
    """MLE ของ GPD ด้วย profile likelihood ใน tau = xi/sigma คืน (xi, sigma, ok)"""
    n = y.size
    if n < 30:
        xi, sg = gpd_mom(y)
        return xi, sg, False
    mean, ymax = y.mean(), y.max()
    lo = -0.999 * mean / ymax

    def g(t):
        if abs(t) < 1e-9:
            return np.log(mean)
        tau = t / mean
        xi = np.log1p(tau * y).mean()
        return np.log(xi / tau) + xi

    neg = -np.geomspace(1e-3, -lo, 12)[::-1] if lo < -1e-3 else np.array([lo])
    grid = np.concatenate([neg, np.geomspace(1e-3, 5.0, 24)])
    tau = grid / mean
    xi = np.log1p(np.outer(tau, y)).mean(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        gv = np.log(xi / tau) + xi
    gv[~np.isfinite(gv)] = np.inf
    i = int(np.argmin(gv))
    a = grid[max(i - 1, 0)]
    b = grid[min(i + 1, grid.size - 1)]
    try:
        res = optimize.minimize_scalar(g, bounds=(a, b), method="bounded",
                                       options={"xatol": 1e-6})
        t = res.x if res.fun <= gv[i] else grid[i]
    except Exception:
        xi, sg = gpd_mom(y)
        return xi, sg, False
    if abs(t) < 1e-6:
        return 0.0, mean, True
    tau = t / mean
    xi = np.log1p(tau * y).mean()
    return xi, xi / tau, True


def pot_quantile(vals, thr, n_eff, p):
    """vals: ค่าปลายในคลัง, thr: threshold ราย chunk คืนขอบที่ระดับหางขวา p"""
    u = thr.max()
    exc = vals[vals > u] - u
    nu = exc.size
    if nu < 5:
        return np.sort(vals)[-max(int(np.ceil(n_eff * p)), 1)]
    r = p * n_eff / nu
    if r >= 1.0:
        return np.sort(vals)[-min(int(np.ceil(n_eff * p)), vals.size)]
    xi, sg, _ = gpd_fit(exc)
    if abs(xi) < 1e-8:
        return u - sg * np.log(r)
    return u + sg / xi * (r ** (-xi) - 1.0)


# ---------------------------------------------------------------- data
def make_stream(dist_name, phi, n_chunks, shift_sd, c0, rng):
    dist, sd = DISTS[dist_name]
    n = n_chunks * K
    z = rng.standard_normal(n + 500)
    if phi > 0:
        z = signal.lfilter([np.sqrt(1 - phi * phi)], [1, -phi], z)
    z = z[500:]
    x = z if dist_name == "normal" else dist.ppf(stats.norm.cdf(z))
    delta = np.zeros(n_chunks)
    if shift_sd != 0:
        delta[c0:] = shift_sd * sd
    return x.reshape(n_chunks, K) + delta[:, None], delta


def oracle_far(dist, side, bound, delta):
    """โอกาสหลุดขอบจริงของขอบที่ประกาศ side=+1 ขอบบน, side=-1 ขอบล่าง (bound อยู่ในสเกล s*X)"""
    if not np.isfinite(bound):
        return 0.0
    if side > 0:
        return float(dist.sf(bound - delta))
    return float(dist.cdf(-bound - delta))


# ---------------------------------------------------------------- one replicate
def run_rep(args):
    dist_name, phi, n_chunks, shift_sd, c0, p, seed, sides = args
    rng = np.random.default_rng(seed)
    X, delta = make_stream(dist_name, phi, n_chunks, shift_sd, c0, rng)
    dist, _ = DISTS[dist_name]
    T = n_chunks - BURN
    out = {}
    for side in sides:
        Y = side * X
        tops = np.sort(np.partition(Y, K - M, axis=1)[:, K - M:], axis=1)
        thr = tops[:, 0]
        sig0 = Y[:BURN].std()
        z0 = pot_quantile(tops[:BURN].ravel(), thr[:BURN], BURN * K, p)
        far = {}

        def rec(key, t, bound):
            far.setdefault(key, np.empty(T))[t - BURN] = oracle_far(dist, side, bound, delta[t])

        q = {c: z0 for c in QT_C}
        qe = {c: z0 for c in ECI_C}
        a = {g: p for g in ACI_G}
        S = {w: z0 for w in EWSA_W}
        cwin = 0.5 * sig0
        f0 = max(np.mean(np.abs(Y[:BURN] - z0) <= cwin) / (2 * cwin), 1e-12)
        f = {w: f0 for w in EWSA_W}

        for t in range(BURN, n_chunks):
            y = Y[t]
            rec("frozen", t, z0)
            for W in W_LIST:
                vals = tops[t - W:t].ravel()
                rec(f"wpot_W{W}", t, pot_quantile(vals, thr[t - W:t], W * K, p))
                E = W * K * p
                if E >= 1.0:
                    rec(f"emp_W{W}", t, np.sort(vals)[-int(np.ceil(E))])
            for c in QT_C:
                rec(f"qt_c{c}", t, q[c])
                q[c] += c * sig0 * ((y > q[c]).sum() - K * p)
            for c in ECI_C:
                # ECI แบบพื้นฐาน (สมการ 5 ของ arXiv 2502.00818) f = sigmoid, c = 1
                # ระยะ s - q วัดในหน่วย sig0 (การปรับสเกลนี้เป็นของ Claude ไม่ใช่ของ paper)
                rec(f"eci_c{c}", t, qe[c])
                d = (y - qe[c]) / sig0
                sg = 1.0 / (1.0 + np.exp(-d))
                qe[c] += c * sig0 * (((y > qe[c]).sum() - K * p) + (d * sg * (1 - sg)).sum())
            sv = np.sort(tops[t - ACI_W:t].ravel())
            for g in ACI_G:
                rank = a[g] * ACI_W * K
                if rank < 1.0:
                    b = np.inf
                else:
                    b = sv[-min(int(np.ceil(rank)), sv.size)]
                rec(f"aci_g{g}", t, b)
                a[g] += g * (K * p - (y > b).sum())
            for w in EWSA_W:
                rec(f"ewsa_w{w}", t, S[w])
                s_old = S[w]
                S[w] = s_old + (w / f[w]) * ((y > s_old).mean() - p)
                fn = (1 - w) * f[w] + w * np.mean(np.abs(y - s_old) <= cwin) / (2 * cwin)
                f[w] = max(fn, 0.1 * f0)   # พื้นกันค่าความหนาแน่นเป็นศูนย์ (เพิ่มโดย Claude)
        out[side] = far
    return out


# ---------------------------------------------------------------- summaries
HOLD = 10


def curve_delay(F, p):
    """F: replicate x chunk หลังการเปลี่ยน คืน chunk แรกที่มัธยฐานข้าม replicate ของ oracle FAR
    เข้าช่วง BAND และอยู่ต่ออีก HOLD chunk (nan = ไม่เข้าช่วง)
    ใช้มัธยฐานข้าม replicate เพราะนิยามราย replicate ไม่เรียงตามความเร็วเมื่อวิธีแกว่งมาก"""
    med = np.median(F, axis=0)
    ok = (med >= BAND[0] * p) & (med <= BAND[1] * p)
    run = np.convolve(ok.astype(int), np.ones(HOLD + 1, dtype=int), mode="valid") == HOLD + 1
    idx = np.flatnonzero(run)
    return float(idx[0]) if idx.size else np.nan


FAMILIES = {"qt": "qt_c", "eci": "eci_c", "ewsa": "ewsa_w", "emp": "emp_W", "aci": "aci_g"}


def matched_ratio(err, dly, wkey, prefix):
    """err ของ W-POT หารด้วย err ต่ำสุดที่วิธีตระกูล prefix ทำได้เมื่อความล่าช้าไม่เกินของ W-POT
    ใช้แนว Pareto ของ (ความล่าช้า, err) ของตระกูลนั้น ประมาณค่าใน log ของความล่าช้า
    คืน nan ถ้า W-POT ไม่เข้าช่วง และ inf ถ้าตระกูลนั้นไม่มีค่าใดเร็วเท่า W-POT"""
    d0 = dly[wkey]
    if not np.isfinite(d0):
        return np.nan
    pts = sorted((max(dly[k], 0.5), err[k]) for k in err if k.startswith(prefix) and np.isfinite(dly[k]))
    front, best = [], np.inf
    for d, e in pts:                      # เรียงตามความล่าช้า เก็บเฉพาะจุดที่ err ต่ำกว่าทุกจุดที่เร็วกว่า
        if e < best:
            if front and front[-1][0] == d:
                front[-1] = (d, e)
            else:
                front.append((d, e))
            best = e
    d0 = max(d0, 0.5)
    if not front or d0 < front[0][0]:
        return np.inf
    x = np.log([a for a, _ in front]); yv = np.array([b for _, b in front])
    return err[wkey] / float(np.interp(np.log(d0), x, yv))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", default="normal")
    ap.add_argument("--phi", type=float, default=0.0)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--reps-stat", type=int, default=50)
    ap.add_argument("--reps-shift", type=int, default=200)
    ap.add_argument("--chunks-stat", type=int, default=400)
    ap.add_argument("--pre", type=int, default=100)
    ap.add_argument("--post", type=int, default=300)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261118)   # seed ของ pilot แยกจากการทดลองหลัก
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default="results/evtfb_pilot")
    a = ap.parse_args()
    p = a.alpha / 2
    t0 = time.time()

    stat_args = [(a.dist, a.phi, BURN + a.chunks_stat, 0.0, 0, p, a.seed + i, (1, -1))
                 for i in range(a.reps_stat)]
    c0 = BURN + a.pre
    with Pool(a.procs) as pool:
        stat = pool.map(run_rep, stat_args)
        shift = {sd: pool.map(run_rep, [(a.dist, a.phi, c0 + a.post, sd, c0, p, a.seed + 100000 + i, (1,))
                                        for i in range(a.reps_shift)]) for sd in (1.0, -1.0)}

    keys = list(stat[0][1].keys())
    # ความคลาดเคลื่อนราย replicate (เฉลี่ยสองข้าง) และ oracle FAR หลังการเปลี่ยน
    E = {k: np.array([0.5 * (np.median(np.abs(r[1][k] / p - 1)) + np.median(np.abs(r[-1][k] / p - 1)))
                      for r in stat]) for k in keys}
    FARM = {k: float(np.mean([r[1][k].mean() for r in stat]) / p) for k in keys}
    S = {sd: {k: np.array([r[1][k][a.pre:] for r in shift[sd]]) for k in keys} for sd in shift}
    MODES = ("up", "down", "worst")

    def summarise(ie, isf):
        err = {k: float(np.median(E[k][ie])) for k in keys}
        du = {k: curve_delay(S[1.0][k][isf], p) for k in keys}      # ขอบแคบเกินหลังการเลื่อนขึ้น
        dd = {k: curve_delay(S[-1.0][k][isf], p) for k in keys}     # ขอบกว้างเกินหลังการเลื่อนลง
        dw = {k: max(du[k], dd[k]) if np.isfinite(du[k]) and np.isfinite(dd[k]) else np.nan for k in keys}
        return err, {"up": du, "down": dd, "worst": dw}

    err, dly = summarise(np.arange(a.reps_stat), np.arange(a.reps_shift))
    rng = np.random.default_rng(a.seed + 999)
    wkeys = [f"wpot_W{W}" for W in W_LIST]
    boot = {(w, f, m): [] for w in wkeys for f in FAMILIES for m in MODES}
    for _ in range(a.boot):
        eb, db = summarise(rng.integers(0, a.reps_stat, a.reps_stat),
                           rng.integers(0, a.reps_shift, a.reps_shift))
        for w in wkeys:
            for f, pref in FAMILIES.items():
                for m in MODES:
                    boot[(w, f, m)].append(matched_ratio(eb, db[m], w, pref))

    ratios = {}
    for w in wkeys:
        for f, pref in FAMILIES.items():
            for m in MODES:
                b = np.array(boot[(w, f, m)])
                nn = ~np.isnan(b)
                ratios[f"{w}|{f}|{m}"] = {
                    "ratio": matched_ratio(err, dly[m], w, pref),
                    "lo": float(np.quantile(b[nn], 0.025)) if nn.mean() > 0.9 else None,
                    "hi": float(np.quantile(b[nn], 0.975)) if nn.mean() > 0.9 else None,
                    "unreachable": float(np.mean(np.isinf(b))), "wpot_nan": float(1 - nn.mean())}

    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.dist}_phi{a.phi}_a{a.alpha}"
    rows = [{"method": k, "err": err[k], "delay_up": dly["up"][k], "delay_down": dly["down"][k],
             "far_mean_up": FARM[k]} for k in keys]
    with open(os.path.join(a.out, f"q1v3_{tag}.json"), "w") as fh:
        json.dump({"args": vars(a), "rows": rows, "ratios": ratios, "seconds": time.time() - t0}, fh, indent=1)

    print(f"# {tag}  reps_stat={a.reps_stat} reps_shift={a.reps_shift}  {time.time() - t0:.0f}s")
    for r in rows:
        print(f"{r['method']:14s} err {r['err']:6.3f}  d_up {r['delay_up']:6.1f}  d_down {r['delay_down']:6.1f}  "
              f"FAR/p {r['far_mean_up']:5.2f}")
    print("## ratio = err(W-POT) / best err of family with delay <= W-POT's  [95% CI]  inf = family cannot be that fast")
    for kk, v in ratios.items():
        ci = f"[{v['lo']:.2f}, {v['hi']:.2f}]" if v["lo"] is not None else "[n/a]"
        print(f"{kk:24s} {v['ratio']:6.2f} {ci}  unreachable {v['unreachable']:.2f}")


if __name__ == "__main__":
    main()
