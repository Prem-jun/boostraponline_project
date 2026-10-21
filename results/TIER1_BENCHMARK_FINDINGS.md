# ข้อค้นพบจากการตรวจสอบ benchmark ของ Tier 1 (1D สังเคราะห์)

**สคริปต์:** `experiments/exp_1d_noise_benchmark.py`
**ผลดิบ:** `results_1d_noise_benchmark/exp_1d_noise_benchmark_results.csv` — **1,260 แถว**
**วันที่ตรวจ:** 21 ตุลาคม 2026 · ข้อมูลผลิตเมื่อ 8 ก.ย. 2026 (หลัง arm B migration)

> เอกสารนี้สรุป **Tier 1** ให้เข้าชุดกับเอกสาร Tier 2 ทั้งห้าไฟล์
> ⚠️ **Tier 1 ใช้ชุดคู่เทียบและตัววัดคนละชุดกับ Tier 2** — อ่าน §5 ก่อนเทียบข้ามเทียร์

---

## 1. ออกแบบการทดลองอะไร

**ข้อมูลสังเคราะห์ที่รู้คำตอบจริง** — ช่วง $1-\alpha$ ของการแจกแจงต้นทางคำนวณได้จากสูตรปิด
จึงมี **oracle จริง** ต่างจาก Tier 2 ที่มีเพียง empirical quantile

### ปัจจัยแบบ factorial

| ปัจจัย | ระดับ | จำนวน |
|---|---|---:|
| การแจกแจง | F-Distribution · Gamma · Normal · Uniform · Wald | 5 |
| **ฉาก noise** | สะอาด · GAWN 0.1σ/0.2σ/0.3σ · impulse spike 1%/5%/10% | **7** |
| **protocol** | In-Sample Adaptation · **One-Step-Ahead Pre-Sequential** | 2 |
| ขนาด chunk | 50 · 100 · 500 | 3 |
| $\alpha$ | 0.05 · 0.01 | 2 |
| วิธี | 3 (ด้านล่าง) | 3 |

$5 \times 7 \times 2 \times 3 \times 2 \times 3 = \mathbf{1{,}260}$ แถว

> **Tier 1 มี protocol ทั้งสองมาตั้งแต่ต้น** — Tier 2 เพิ่งได้ครบเมื่อ 18 ก.ย. 2026
> นี่คือสิ่งที่ทำให้สองเทียร์เทียบกันได้เป็นครั้งแรก

## 2. เปรียบเทียบวิธีอะไร

| วิธี | state | บทบาท |
|---|---|---|
| **Traditional Offline** | $O(N)$ | percentile จากประวัติทั้งหมด — **ขอบบนของคุณภาพ** |
| **Cumulative Online** | $O(1)$ | **ablation** — RBULT ที่ `outlier=False` คือปิด spike filter |
| **Proposed RBULT** | $O(1)$ | arm B (`alpha_driven_filter=True`) |

⚠️ **ไม่มี Shewhart / EWMA / bootstrap** — ต่างจาก Tier 2 ที่มี 4–6 arm
Tier 1 เทียบกับ baseline สถิติและ ablation ของตัวเอง **ไม่มี control chart ให้เทียบเลย**

## 3. ตัววัด 8 ตัว

| ตัววัด | ความหมาย |
|---|---|
| **`Width_Efficiency`** | ความกว้าง ÷ **oracle รูปปิด** · **1.0 = พอดี** ← ตัวหลัก |
| `Empirical_Coverage_Pct` | เทียบ `Target_Coverage_Pct` |
| `Left_FAR_Pct` / `Right_FAR_Pct` | อัตราเตือนผิด **แยกหางซ้าย-ขวา** |
| `Noise_Sensitivity_Ratio_NSR` | ความกว้างภายใต้ noise ÷ ความกว้างบนข้อมูลสะอาด |
| `Sigma_L_Stability` / `Sigma_R_Stability` | **sd ของขอบข้าม chunk** — วัดว่าขอบขยับไหม |
| `Latency_per_Chunk_ms` | |
| `Alpha_Responsive` | ธงว่า $\alpha$ มีผลต่อขอบจริงไหม |

**ต่างจาก Tier 2:** ไม่มี detection, chunk FAR, ARL₀/ARL₁, joint coverage, state cardinality
— เพราะ $D=1$ จึงไม่มี joint และไม่มี label ให้วัด detection

---

## 4. ผล (One-Step-Ahead)

### ภาพรวม — RBULT อยู่ระหว่าง baseline กับ ablation ทุกตัววัด

| วิธี | **Width_Eff** | Coverage | L-FAR | R-FAR | NSR | latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Traditional Offline | **1.454** | 96.87 | 1.58 | 1.56 | 1.473 | **0.58** |
| **Proposed RBULT** | **1.671** | 98.50 | 0.52 | 0.98 | 1.539 | 14.90 |
| Cumulative Online | 2.417 | 99.83 | 0.09 | 0.08 | 1.449 | 29.28 |

**ตัวกรองช่วยจริง** — RBULT แคบกว่า ablation 1.45 เท่า **แต่ยังไม่ถึง full-history**

### 🔑 ตัวกรองคุ้มค่าที่ 1% และพังระหว่าง 1% กับ 5%

Width_Efficiency รายฉาก ($\alpha$=0.05, $k$=100, เฉลี่ย 5 การแจกแจง):

| ฉาก | Cumulative | **RBULT** | Offline |
|---|---:|---:|---:|
| **A สะอาด** | 2.068 | **1.070** | 0.997 |
| B1 GAWN 0.1σ | 2.162 | 1.111 | 1.026 |
| B2 GAWN 0.2σ | 2.274 | 1.169 | 1.068 |
| B3 GAWN 0.3σ | 2.392 | 1.251 | 1.119 |
| **C1 spike 1%** | 3.509 | **1.106** ✅ | 1.051 |
| **C2 spike 5%** | 3.607 | **2.919** ❌ | **2.082** |
| C3 spike 10% | 3.613 | 3.292 | 2.757 |

**ที่ 1% ตัวกรองทำให้ RBULT อยู่ที่ 1.106 ขณะที่ ablation พุ่งเป็น 3.509** — เป็นผลที่ชัดที่สุดของ Tier 1

**ที่ 5% มันแย่กว่า full-history (2.919 vs 2.082)** — ตัวกรองหยุดแยก spike ออกจากมวลหาง

> **จุดที่พังจริงยังไม่ได้วัด** — grid มีแค่ 1%, 5%, 10% ไม่มี 2% และ 3% การอ้างว่า
> "ทนต่อ impulse contamination" ต้องระบุทั้งเลข 1% และ 5% คู่กันเสมอ

### รายการแจกแจง (ฉากสะอาด)

| การแจกแจง | Cumulative | **RBULT** | Offline |
|---|---:|---:|---:|
| F-Distribution | 2.684 | **1.257** | 0.985 |
| Normal | 1.828 | **1.170** | 0.995 |
| Wald | 2.388 | **1.085** | 1.021 |
| Gamma | 2.346 | **1.009** | 0.985 |
| **Uniform** | **1.050** | **1.024** | 0.997 |

**Uniform เป็นเคสที่ ablation แทบไม่เสียเปรียบ** (1.050) เพราะมีขอบเขตสิ้นสุดจริง จึงไม่มีหางให้ spike ดันออก

### calibration error $\lvert$coverage − target$\rvert$

| วิธี | $\alpha$=0.01 | $\alpha$=0.05 |
|---|---:|---:|
| Traditional Offline | **0.141** | **0.180** |
| **Proposed RBULT** | 0.430 | **2.581** |
| Cumulative Online | 0.875 | 4.789 |

**RBULT calibrate แย่กว่า full-history 3–14 เท่า** และแย่ที่สุดที่ $\alpha$=0.05 (ได้ 97.58% จากเป้า 95%)
คือ **conservative เกินไป** ทิศทางเดียวกับที่ Tier 2 พบว่า per-dim FAR ต่ำกว่าเป้า

### NSR — ความไวต่อ noise

| ฉาก (RBULT) | NSR |
|---|---:|
| สะอาด | 1.000 |
| GAWN 0.3σ | 1.176 |
| spike 1% | 1.334 |
| **spike 5%** | **2.422** |
| spike 10% | 2.645 |

**กระโดดระหว่าง 1% กับ 5% (1.33 → 2.42)** ยืนยันจุดพังเดียวกัน

### ขนาด chunk แทบไม่มีผล

| $k$ | RBULT Width_Eff |
|---|---:|
| 50 | 1.670 |
| 100 | 1.636 |
| 500 | 1.707 |

ต่างกันไม่ถึง 5% — **ต่างจาก Tier 2 ที่ $k$ กำหนด state cardinality โดยตรง**

### protocol แทบไม่ต่างใน Tier 1

| RBULT | Width_Eff | Coverage | L-FAR | R-FAR |
|---|---:|---:|---:|---:|
| In-Sample | 1.677 | 98.611 | 0.465 | 0.923 |
| **One-Step-Ahead** | **1.671** | **98.498** | 0.522 | 0.980 |

ต่างกัน **< 0.15 จุด** — ตรงข้ามกับ Tier 2 ที่ joint coverage ต่าง 7–18 จุด

**เหตุผล:** ที่ $D=1$ และข้อมูล i.i.d. ขอบลู่เข้าเร็วมาก chunk หลัง ๆ จึงแทบไม่เปลี่ยนอะไร

---

## 5. 🔴 บันทึกเดิมล้าสมัย — ขอบของ Tier 1 **ขยับจริง** ภายใต้ arm B

บันทึก `tier1-one-shot-not-streaming` ระบุว่า **79 จาก 210 แถว** ของ RBULT มี
`Sigma_L_Stability` และ `Sigma_R_Stability` เป็น **0.0 พอดี** จึงสรุปว่า Tier 1 ไม่ได้ทดสอบ streaming
และ **"อย่ารัน mechanism ablation ที่นั่น"**

**ตรวจ CSV ปัจจุบันแล้วไม่จริงอีกต่อไป:**

| | ค่า |
|---|---|
| แถวที่ stability ทั้งสองเป็น 0.0 | **0 จาก 210** |
| `Sigma_L` | min 0.001 · median **0.0946** · max 32.97 |
| `Sigma_R` | min 0.0002 · median **0.199** · max 25.36 |
| เฉพาะฉากสะอาด | **0 จาก 30** · median `Sigma_R` = 0.215 |
| `Alpha_Responsive` | **True ทั้ง 420 แถว** |

**สาเหตุ:** CSV ถูกสร้างใหม่เมื่อ 8 ก.ย. 20:48 **หลัง** arm B migration (commits `37cd048`, `4d83593`)
ส่วนบันทึกเขียนจากข้อมูล arm A ก่อน migration

**arm A ใช้ $\theta$ ตายตัว 3.0 ซึ่งต่ำกว่าค่าวิกฤต 4 → ขอบไม่ขยับหลัง chunk แรก**
**arm B ตั้ง $\theta$ จาก $\alpha_{\text{dim}}$ ซึ่งที่ $D=1$ ออกมา ≈ 3.6–4.05 คร่อมค่าวิกฤต → ขอบขยับ**

**ผลคือ Tier 1 ทดสอบ streaming ได้แล้ว และ mechanism ablation ที่นั่นจะไม่กลับมาเป็นผลนิ่ง**

---

## 6. ⚠️ Tier 1 กับ Tier 2 เทียบกันได้แค่ไหน

| | Tier 1 | Tier 2 |
|---|---|---|
| คู่เทียบ | **3** (offline, ablation, RBULT) | **4–6** (+ Shewhart, EWMA, bootstrap) |
| **ตัวหารของ width** | **oracle รูปปิด** ✅ | empirical quantile จากแถว in-control |
| detection / ARL / chunk FAR | ❌ ไม่มี | ✅ |
| joint coverage | ❌ ไม่มี ($D=1$) | ✅ |
| state cardinality | ❌ ไม่มี | ✅ |
| protocol ทั้งสอง | ✅ มีตั้งแต่ต้น | ✅ เพิ่มเมื่อ 18 ก.ย. |

**สิ่งที่เทียบได้คือ Width_Efficiency กับ width ratio** เพราะเป็นอัตราส่วนความกว้างเหมือนกัน
(แม้ตัวหารต่างกัน — Tier 1 ใช้ oracle จริง Tier 2 ใช้ empirical)

| ชุด | $D$ | **width ratio (1-step)** |
|---|---:|---:|
| **Tier 1 สะอาด** | **1** | **1.070** |
| Industrial Pump | 5 | 1.008 |
| AI4I | 5 | 1.047 |
| Water Pump | 10 | 1.396 |
| MetroPT-3 | 7 | 1.435 |
| **TEP** | **34** | **8.7 – 12.4** |

**ภาพรวมตรงกันทั้งสองเทียร์: RBULT calibrate ได้ดีที่ $D$ ต่ำและข้อมูลสะอาด และเสื่อมลงตาม $D$**

---

## 7. สิ่งที่ยังไม่ได้ทำ

| # | งาน |
|---|---|
| 1 | **เติม grid ที่ spike 2% และ 3%** — จุดที่ตัวกรองพังอยู่ระหว่าง 1% กับ 5% และยังไม่รู้ว่าตรงไหน (ข้อมูลสังเคราะห์ จึงถูกมาก) |
| 2 | **เพิ่ม Shewhart / EWMA / CUSUM เข้า Tier 1** — ตาม `experiments/DESIGN_1d_spc_benchmark.md` พร้อมจับคู่ $\text{ARL}_0$ ก่อนเทียบ |
| 3 | **แก้บันทึก `tier1-one-shot-not-streaming`** ซึ่งห้าม mechanism ablation บน Tier 1 ด้วยเหตุผลที่ไม่เป็นจริงแล้ว |
| 4 | Tier 1 ไม่มี detection — ถ้าจะเทียบข้ามเทียร์ให้ครบต้องมี label ของ fault |

---

## 8. ทำซ้ำ

```bash
.conda/bin/python experiments/exp_1d_noise_benchmark.py
```

**ผลลัพธ์:** `results_1d_noise_benchmark/exp_1d_noise_benchmark_results.csv` ·
`exp_1d_noise_summary_table.md` · `TIER1_ARM_B_MIGRATION.md`
