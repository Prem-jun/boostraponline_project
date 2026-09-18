# ข้อค้นพบจากการตรวจสอบ benchmark ของ AI4I 2020

**สคริปต์ที่ตรวจ:** `experiments/exp_spc_benchmark.py` (381 บรรทัด)
**ชุดข้อมูล:** `ai4i2020_Predictive Maintenance Dataset.csv` — $D = 5$, $N = 10{,}000$, $k = 100$, 100 chunk
**วันที่ตรวจ:** 18 กันยายน 2026
**วิธีตรวจ:** อ่านโค้ดทีละขั้น แล้ววัดซ้ำด้วยสคริปต์แยกเพื่อยืนยัน — **ไม่ได้รัน benchmark ใหม่** ตัวเลขที่รายงานไว้เดิมจึงยังเป็นของ commit `1b5fa3e`

> **ขอบเขตของเอกสารนี้:** ทุกตัวเลขในนี้วัดจาก **AI4I เท่านั้น** ข้อ 1–4 เป็นข้อบกพร่องของ*วิธีวัด*ซึ่งอยู่ในโค้ดที่ใช้ร่วมกันหลายชุดข้อมูล จึงน่าจะกระทบชุดอื่นด้วย **แต่ยังไม่ได้ตรวจ** — ดู §8

---

## 1. 🔴 การวัด memory ใช้คนละวิธีกับแต่ละ method

### สิ่งที่พบ

`sys.getsizeof()` **ไม่นับสิ่งที่อยู่ข้างใน object** แต่ละ method ในสคริปต์เรียกใช้มันคนละแบบ จึงวัดคนละปริมาณ

| method | บรรทัด | โค้ดวัดอะไร |
|---|---|---|
| Shewhart | `exp_spc_benchmark.py:169` | `sys.getsizeof(shewhart_bounds)` — ขนาด dict เปล่า ไม่นับ tuple ข้างใน |
| EWMA | `exp_spc_benchmark.py:230` | `getsizeof(dict) + getsizeof(dict)` — เช่นเดียวกัน |
| **Bootstrap** |  `exp_spc_benchmark.py:263` | `getsizeof(dict) + sum(getsizeof(list))` — **นับ buffer ของ list จริง** |
| **RBULT** | `spc_rbult.py:591` `estimate_memory_kb()` | `getsizeof(self) + getsizeof(engine) + getsizeof(results)` — **นับแค่ object header** |

`sys.getsizeof()` บน instance ของ class คืนขนาด header เท่านั้น ไม่ว่าข้างในจะถือ state เท่าไหร่ ยืนยันแล้ว:

```
getsizeof(object ที่ถือ list 100,000 ตัว) =      48 bytes
ขนาดจริงของ __dict__ ข้างใน              = 800,160 bytes
```

### ผลกระทบ (วัดบน AI4I, $D=5$, หลังสตรีมครบ 10,000 แถว)

| method | ที่รายงานในตาราง | **ขนาดจริง (deep sizeof)** | ต่างกัน |
|---|---:|---:|---:|
| Shewhart | 0.23 KB | 0.33 KB | 1.4× |
| **RBULT-SPC** | **0.52 KB** | **engines 25.63 KB** | **49×** |
| **Full-History Bootstrap** | **413.78 KB** | **1,397.07 KB** | **3.4×** |

อัตราส่วนที่เป็นข้ออ้างหลักของ paper จึงเปลี่ยนไปมาก:

| | ที่อ้าง | **ที่วัดได้จริง** |
|---|---:|---:|
| Bootstrap ÷ RBULT บน AI4I | 413.78 / 0.52 = **796×** | 1,397 / 25.6 ≈ **55×** |

### สิ่งที่ยังยืนได้ และสิ่งที่ไม่ยืน

- ✅ **ข้ออ้าง $O(D)$ ในเชิงทฤษฎียังถูกต้อง** — RBULT เก็บเฉพาะ tail summary statistics และ 25.63 KB **ไม่โตตาม $N$** ข้อได้เปรียบเชิงอันดับ (order) ยังคงอยู่
- ❌ **ตัวเลขที่ใช้พิสูจน์ในทุกตารางวัดผิด** — เป็นการเทียบ "ขนาด header ของ object" กับ "ขนาด buffer จริง" ไม่ใช่การเทียบสิ่งเดียวกัน
- ⚠️ ข้อนี้กระทบข้ออ้างที่ `paper1_experiment_summary.md` ระบุว่าเป็น **"จุดแข็งที่แท้จริงและแข็งแรงที่สุด"** ของงาน

### ประเด็นแยก — `self.history` โตตามจำนวน chunk

| ส่วนประกอบของ `RBULTControlChart` | ขนาดจริงที่ 100 chunk |
|---|---:|
| `engines` (5 มิติ) — algorithmic state | **25.63 KB** |
| `results` (5 มิติ) | 52.86 KB |
| `self.history` — บันทึกผลราย chunk | **370.48 KB** |
| **รวมทั้ง object** | **428.32 KB** |

`self.history` เป็น bookkeeping สำหรับการประเมิน ไม่ใช่ algorithmic state แต่มัน **โตเป็น $O(M)$ ตามจำนวน chunk จริง** ถ้าจะอ้าง $O(D)$ ต้องระบุให้ชัดว่านับเฉพาะส่วนไหน และ deployment จริงต้องปิดการเก็บ history

> ยังไม่ได้ตรวจว่า `results` เป็น algorithmic state หรือ bookkeeping — ต้องดูเพิ่ม

### สิ่งที่ต้องทำ

เขียนฟังก์ชันวัดขนาดแบบ deep **ตัวเดียว** ใช้กับทั้ง 4 method เหมือนกัน แล้วรายงาน algorithmic state แยกจาก evaluation bookkeeping

---

## 2. 🔴 baseline ชื่อ "Full-History Bootstrap" ไม่มี bootstrap อยู่เลย

`exp_spc_benchmark.py:269`

```python
lcl, ucl = np.percentile(hist_vals, [0.5, 99.5])
```

**ไม่มีการ resample แม้แต่ครั้งเดียว** — นี่คือ empirical percentile ธรรมดา ชื่อ baseline ไม่ตรงกับสิ่งที่โค้ดทำ และชื่อนี้ปรากฏในตารางผลของ AI4I, MetroPT-3, Industrial Pump และ Water Pump

### จุดที่น่าสนใจ

`results/ORIGINAL_DESIGN_REPORT.md` §4.1 สรุปว่า **"คู่เทียบที่ต้องเอาชนะจริงคือ percentile ธรรมดา ไม่ใช่ traditional bootstrap"** — ปรากฏว่า Tier 2 **เทียบกับ percentile อยู่แล้วมาตลอด** เพียงแต่เรียกผิดชื่อ

นี่เป็นข่าวดี: ข้อเสนอแนะจาก ORIGINAL_DESIGN_REPORT ถูกทำไปแล้วโดยไม่รู้ตัว **แก้ได้ด้วยการเปลี่ยนชื่อในตาราง ไม่ต้องรันใหม่**

---

## 3. 🟠 Coverage ของ 4 วิธีไม่ใช่ปริมาณเดียวกัน

| method | นับอะไรว่า covered | protocol |
|---|---|---|
| Shewhart | ค่าดิบทั้งไฟล์ เทียบขอบที่ fit จาก chunk 0 | in-sample |
| **EWMA** | **สถิติ EWMA (ค่าเฉลี่ยถ่วงน้ำหนัก)** เทียบขอบ — **ไม่ใช่ค่าดิบ** | streaming |
| Bootstrap | ค่าดิบใน chunk เทียบขอบจาก history — แต่ `extend` chunk นั้นเข้า history **ก่อน** คำนวณขอบ | in-sample |
| RBULT | ค่าดิบทั้งไฟล์ เทียบ **ขอบสุดท้าย** หลังเห็นข้อมูลครบแล้ว | in-sample |

EWMA วัดคนละปริมาณกับอีกสามตัวอย่างชัดเจน ค่า coverage 58.37% ของมันจึง **เทียบกับ 99.84% ของ RBULT ไม่ได้** — ไม่ใช่ว่า EWMA แย่กว่า แต่เป็นคนละหน่วย

เอกสารมี `compute_prequential_metrics()` ที่ทำ one-step-ahead ถูกต้องอยู่แล้ว แต่ตารางเปรียบเทียบใช้ `overall_coverage_pct` ซึ่งเป็น in-sample

---

## 4. 🟠 ระดับนัยสำคัญไม่เท่ากัน แต่ใช้ $C = 5$ เท่ากัน

| method | level โดยนัย |
|---|---|
| Shewhart $3\sigma$ | ~99.73% |
| EWMA $L = 3$ | ~99.73% (บนสถิติ EWMA ซึ่งมีความแปรปรวนต่ำกว่า) |
| Bootstrap `[0.5, 99.5]` | 99.0% |
| RBULT $\alpha_{\text{dim}} = 0.05/5 = 0.01$ | 99.0% |

กติกา $C = \lceil 0.05k \rceil = 5$ ถูกใช้เหมือนกันทุก method ซึ่งยุติธรรมในแง่กติกา **แต่เมื่อ level ไม่เท่ากัน $C$ เดียวกันจึงหมายถึงคนละอย่าง**

นี่คืออาการเดียวกับที่ `experiments/DESIGN_1d_spc_benchmark.md` §1.1 ระบุไว้ว่าต้อง **จับคู่ $\text{ARL}_0$ ให้เท่ากันก่อน** จึงจะเทียบ $\text{ARL}_1$ ได้

---

## 5. 🟡 Phase I คือ chunk แรก โดยไม่กรอง in-control

`exp_spc_benchmark.py:132`

```python
phase1_df = df.iloc[0:chunk_size]
```

ปัญหาสองชั้น:

1. **ไม่กรองว่าเป็น in-control** — ถ้า 100 แถวแรกมี `Machine failure` ปนอยู่ ขอบของ Shewhart และ EWMA จะเพี้ยนทันที
2. **chunk 0 ไม่ถูกตัดออกจากการวัดผล** ทั้งที่ถูกใช้ fit ขอบไปแล้ว → false alarm ต่ำเกินจริง

`spc_rbult.py:415` มี `start_phase1()` / `calibrate_phase1()` อยู่แล้ว แต่ benchmark นี้ไม่ได้เรียกใช้

---

## 6. 🟡 ไม่ seed RNG — ผลขยับทุกครั้งที่รัน

`exp_spc_benchmark.py` ไม่ได้ seed การ resample ของ bootstrap หลักฐานอยู่ใน commit `1b5fa3e` เอง ซึ่งแก้ไฟล์ผลจากการรันซ้ำ **โดยไม่ได้แก้โค้ดใด ๆ**

| เมตริก | ก่อนรันซ้ำ | หลังรันซ้ำ | เปลี่ยน |
|---|---:|---:|---:|
| Coverage | 99.76% | 99.84% | +0.08 |
| **ARL₁** | **14.25** | **19.00** | **+33%** |
| Latency เฉลี่ย | 134.24 ms | 81.25 ms | −39% |

ARL₁ ขยับ 33% จากการรันซ้ำเปล่า ๆ — มากพอจะเปลี่ยนข้อสรุปได้

> `experiments/exp_ai4i_failure_modes.py` seed ไว้แล้ว (`seed=99`) ปัญหานี้อยู่ที่ benchmark หลักเท่านั้น

---

## 7. ✅ ส่วนที่เขียนไว้ถูกต้องและควรรักษาไว้

- **`_compute_arl1` คืน `NaN` ไม่ใช่ `1.0`** เมื่อไม่เคยตรวจเจอ พร้อม comment ว่า fallback เดิมแยกไม่ออกจาก "ตรวจเจอทันที" — สำคัญมาก เพราะเป็นบั๊กเดียวกับที่เคยทำให้เข้าใจผิดว่า sliding-window bootstrap ชนะบน TEP
- **`_compute_arl0` คืน `NaN`** เมื่อไม่มี in-control chunk แทนที่จะคืน 0
- **ไม่ทำ `diff()` กับ `Tool wear [min]`** พร้อม comment อธิบายครบว่า diff ทำให้การเปลี่ยนเครื่องมือ 119 ครั้งกลายเป็น spike −198..−253 และ 98.8% ของพิสัยของ feature ที่ได้มาจาก artefact เหล่านั้น — **ตัดสินใจถูกและบันทึกเหตุผลไว้ดี**
- **กติกา $C = \lceil 0.05k \rceil$ ใช้เหมือนกันทั้ง 4 วิธี** — scale-free และยุติธรรมในแง่กติกาการแจ้งเตือน

---

## 8. ข้อไหนน่าจะกระทบชุดข้อมูลอื่นบ้าง

| ข้อ | ขอบเขต | สถานะ |
|---|---|---|
| 1 — การวัด memory | `estimate_memory_kb()` อยู่ใน `spc_rbult.py` ใช้ร่วมกัน **ทุกชุดข้อมูล** และทุกสคริปต์ | **น่าจะกระทบทั้งหมด ยังไม่ได้ตรวจ** |
| 2 — ชื่อ baseline | ใช้ชื่อนี้กับ AI4I, MetroPT-3, Industrial Pump, Water Pump (TEP ใช้ Sliding-Window) | **น่าจะกระทบ 4 ชุด ยังไม่ได้ตรวจ** |
| 3 — coverage คนละปริมาณ | โค้ด EWMA/Shewhart ถูกคัดลอกไปยัง `exp_metropt3_benchmark.py` ฯลฯ | **ยังไม่ได้ตรวจ** |
| 4 — level ไม่เท่ากัน | เป็นการออกแบบ ไม่ใช่บั๊ก | กระทบทุกชุดโดยนิยาม |
| 5 — Phase I | ยังไม่ได้ตรวจสคริปต์อื่น | **ยังไม่ได้ตรวจ** |
| 6 — RNG | `PROJECT_STATUS.md` §4.2 ระบุว่า Tier 2 ทั้งหมดไม่ seed | ทราบอยู่แล้ว กระทบทุกชุด |

**ยังเหลือต้องตรวจ:** MetroPT-3, Industrial Pump, Water Pump, TEP Mode 1/3/4/5

---

## 9. การทำซ้ำ

ตัวเลข deep sizeof ในเอกสารนี้ได้จากสูตรมาตรฐานที่กันการเดินเข้าไปใน class/module (ถ้าไม่กัน `get_referents` จะลากทั้ง interpreter เข้ามา และให้ค่าเกินจริงหลักร้อย MB):

```python
import sys, numpy as np
from gc import get_referents
from types import ModuleType, FunctionType, MethodType
BLOCK = (type, ModuleType, FunctionType, MethodType)

def deep_size(obj):
    seen, stack, total = set(), [obj], 0
    while stack:
        o = stack.pop()
        if isinstance(o, BLOCK) or id(o) in seen:
            continue
        seen.add(id(o)); total += sys.getsizeof(o, 0)
        if isinstance(o, np.ndarray):
            total += o.nbytes
        if not isinstance(o, (str, bytes, bytearray)):
            stack.extend(r for r in get_referents(o) if not isinstance(r, BLOCK))
    return total
```

สตรีม AI4I เข้า `RBULTControlChart` ด้วย `np.random.seed(99)`, `k = 100`, `ooc_threshold_count = 5` แล้ววัด `ch.engines`, `ch.results`, `ch.history` ตามลำดับ

---

## 10. ลำดับที่แนะนำให้แก้

| # | งาน | ความพยายาม | ต้องรันใหม่ไหม |
|---|---|---|---|
| 1 | เปลี่ยนชื่อ baseline จาก "Full-History Bootstrap" เป็น "Full-History Percentile" (§2) | นาที | ❌ |
| 2 | เขียนตัววัด memory แบบ deep ตัวเดียวใช้ร่วมกัน แล้ววัดใหม่ทั้ง 4 วิธี (§1) | ชั่วโมง | ✅ เฉพาะส่วน memory |
| 3 | seed RNG ของ Tier 2 (§6) | นาที | ✅ ทั้งหมด |
| 4 | แยกรายงาน coverage เป็น in-sample กับ prequential ให้ชัด และตัด EWMA ออกจากคอลัมน์ coverage (§3) | ชั่วโมง | ❌ มีข้อมูลอยู่แล้ว |
| 5 | Phase I ที่กรอง in-control และตัด warm-up ออกจากการวัดผล (§5) | ครึ่งวัน | ✅ ทั้งหมด |
| 6 | จับคู่ $\text{ARL}_0$ ก่อนเทียบ $\text{ARL}_1$ (§4) | ตาม `DESIGN_1d_spc_benchmark.md` | ✅ |

---

**เอกสารที่เกี่ยวข้อง:** `results/DATASET_AI4I2020.md` (ลักษณะของชุดข้อมูล), `PROJECT_STATUS.md` §4 (ข้อบกพร่องที่ทราบแล้ว), `experiments/DESIGN_1d_spc_benchmark.md` (การจับคู่ $\text{ARL}_0$)
