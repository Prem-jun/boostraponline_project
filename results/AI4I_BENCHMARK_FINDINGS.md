# ข้อค้นพบจากการตรวจสอบ benchmark ของ AI4I 2020

**สคริปต์ที่ตรวจ:** `experiments/exp_spc_benchmark.py` (381 บรรทัด)
**ชุดข้อมูล:** `ai4i2020_Predictive Maintenance Dataset.csv` — $D = 5$, $N = 10{,}000$, $k = 100$, 100 chunk
**วันที่ตรวจ:** 18 กันยายน 2026
**วิธีตรวจ:** อ่านโค้ดทีละขั้น แล้ววัดซ้ำด้วยสคริปต์แยกเพื่อยืนยัน

**สถานะการแก้:** §1.1, §1.2, §2 และ §6 **แก้แล้ว** (18 ก.ย. 2026) — เปลี่ยนชื่อ baseline ทั้ง 6 สคริปต์ และเพิ่ม bootstrap จริงเป็น baseline ที่ 5 ใน `exp_spc_benchmark.py` แล้วรัน AI4I ใหม่ ตัวเลขใน `results/spc_ai4i_benchmark_comparison.md` จึงเป็นของการรันนี้ ส่วนข้อ §3, §4, §5 **ยังไม่ได้แก้**

> **ขอบเขตของเอกสารนี้:** ทุกตัวเลขในนี้วัดจาก **AI4I เท่านั้น** ข้อ 1–4 เป็นข้อบกพร่องของ*วิธีวัด*ซึ่งอยู่ในโค้ดที่ใช้ร่วมกันหลายชุดข้อมูล จึงน่าจะกระทบชุดอื่นด้วย **แต่ยังไม่ได้ตรวจ** — ดู §8

---

## 0. ผลปัจจุบัน

จาก `results/spc_ai4i_benchmark_comparison.md` — รันหลังแก้ §1.1, §1.2, §2 และ §6 แล้ว
**seed ตรึงที่ 99 จึงทำซ้ำได้** (ยืนยันด้วยการรัน 2 ครั้งติดกัน ทุกคอลัมน์ที่ไม่ใช่เวลาเท่ากันหมด)

chunk size 100, เกณฑ์แจ้งเตือน $C = 5$, in-control 6 จาก 100 chunk

| เมตริก | Shewhart | EWMA | Full-Hist Percentile | Bootstrap (B=200) | **RBULT-SPC** |
|---|---:|---:|---:|---:|---:|
| Overall Coverage (%) | 69.69 | 58.37 | 99.24 | 99.07 | **99.82** |
| **Joint Coverage (%)** | 11.51 | 0.63 | 97.26 | 96.74 | **99.20** |
| **Width ratio vs in-control** | 0.926 | 0.309² | 1.052 | 1.053 | **1.164** |
| **Detection Rate (%)** | 97.87¹ | 100.00¹ | **23.40** | **36.17** | **5.32** ⚠️ |
| Chunk-level FAR (%) | 100.00 | 100.00 | 0.00 | 0.00 | **0.00** |
| ARL₀ | 0.00 | 0.00 | 6.00 | 6.00 | 6.00 |
| ARL₁ | 1.02 | 1.00 | 2.59 | 1.68 | 11.40 |
| **State values retained** | 10 | 15 | 50,000 | 2,050,000 | **433** |
| **State KB (count × 8 B)** | 0.08 | 0.12 | 390.62 | 16,015.62 | **3.38** |

¹ **ไร้ความหมาย** — Shewhart เตือน 98 จาก 100 chunk และ EWMA เตือนครบ 100 chunk จึง "ตรวจเจอ" เกือบทุกอย่างโดยอัตโนมัติ อ่านคู่กับ chunk FAR 100% เสมอ
² EWMA วัดบนสถิติที่ถูกทำให้เรียบแล้ว ซึ่งมีความแปรปรวนต่ำกว่าค่าดิบมาก **เทียบกับแถวอื่นไม่ได้**

> **latency ถูกถอดออกจากผลแล้ว** (18 ก.ย. 2026) ด้วยเหตุผลเดียวกับ Peak Memory — มันเป็น wall-clock
> ของ CPython บนแล็ปท็อป จึงเทียบข้าม method ไม่ได้ (numpy sort ภาษา C เทียบกับ scipy ที่ fit ระดับ Python)
> และ **AI4I ไม่มีคอลัมน์เวลา** จึงไม่มีคาบการมาถึงให้แปลงเป็นข้ออ้างความเป็นไปได้ กรอบที่ถูกคือ $U = C/T$
> ด้วย worst case ซึ่งใช้ได้เฉพาะชุดที่เป็น time series แท้ (MetroPT-3, Water Pump) — ดู `PROJECT_STATUS.md` §3
> ตัวเลขที่เคยวัดไว้ยังอยู่ใน `results/latency_profile.csv`

> คอลัมน์ **Peak Memory Footprint (KB)** ถูก**ถอดออกแล้ว** (18 ก.ย. 2026) เพราะ `sys.getsizeof` ไม่ได้
> คำนวณขนาดจริง — มันวัดคนละปริมาณในแต่ละ method (§1) จึงไม่ใช่การเปรียบเทียบ แถว State values /
> State KB เข้ามาแทน `compute_spc_metrics()` ยังคืนค่า `peak_memory_kb` ไว้ให้สคริปต์เดิมที่ยังอ้างถึง

### อ่านแต่ละแถวได้แค่ไหน

| แถว | อ่านได้แค่ไหน |
|---|---|
| **Coverage / Sample FAR** | ⚠️ **เทียบข้าม method ไม่ได้** — EWMA ให้คะแนนสถิติ EWMA ของตัวเอง ไม่ใช่ค่าดิบ และทุกตัวเป็น in-sample เทียบขอบสุดท้าย (§3) |
| **Chunk FAR / ARL₀** | ⚠️ วัดจาก **in-control เพียง 6 chunk** — Clopper-Pearson บน 0/6 กว้าง 0–46% ไม่มีน้ำหนักทางสถิติ |
| **ARL₁** | ⚠️ **ยังไม่ได้จับคู่ $\text{ARL}_0$** — Shewhart/EWMA มี chunk FAR 100% จึง "ตรวจเร็ว" โดยอัตโนมัติ การเทียบตรง ๆ ไม่มีความหมาย (§4) |
| **Joint Coverage** | ✅ **เชื่อได้และสำคัญที่สุดในกลุ่ม coverage** — เป็นสิ่งที่ Bonferroni อ้างว่าคุม และเป็นตัวที่ marginal ปิดบังไว้ |
| **Width ratio** | ✅ **เชื่อได้** — ไร้หน่วย normalize ต่อมิติก่อนเฉลี่ย ตัวหารใช้เฉพาะแถว in-control (9,661 แถว ≈ 48 จุดต่อหาง) · 1.0 = พอดี, สูงกว่า = กว้างเกิน |
| **Detection Rate** | ✅ **เชื่อได้** — วัดจาก fault chunk 94 อัน · แต่ของ Shewhart/EWMA ไร้ความหมายเพราะเตือนเกือบทุก chunk ต้องอ่านคู่กับ chunk FAR |
| **State values / State KB** | ✅ **เชื่อได้** — วัดด้วยฟังก์ชันเดียวกันทุก method หน่วยเป็นสมบัติของอัลกอริทึม (§1.2) |

### 🔴 ผลใหม่ที่หนักที่สุด — detection ของ RBULT อยู่ที่ 5.32%

เพิ่ม **detection rate** เข้ามาครั้งแรก (18 ก.ย. 2026) ซึ่งเป็น**ตัวบล็อก Q1 ข้อ 1** ที่ `PROJECT_STATUS.md` §5 ระบุไว้ว่ายังไม่เคยวัด ผลคือ:

| method | เตือนกี่ chunk | เป็น fault กี่อัน | detection |
|---|---:|---:|---:|
| Shewhart | 98 / 100 | 92 | 97.87%¹ |
| EWMA | 100 / 100 | 94 | 100.00%¹ |
| Full-Hist Percentile | 22 | **22** | **23.40%** |
| Bootstrap (B=200) | 34 | **34** | **36.17%** |
| **RBULT-SPC** | **5** | **5** | **5.32%** |

**RBULT ถูกครอบงำอย่างสมบูรณ์บน AI4I** — percentile และ bootstrap มี chunk FAR = 0.00% เท่ากัน (ไม่เตือนผิดเลยสักครั้ง) **แต่ตรวจเจอมากกว่า 4.4 และ 6.8 เท่า**

นี่คือสิ่งที่ `FWER_ALPHA_FILTER_FINDINGS.md` เตือนไว้เป๊ะ:

> ARL₁ เพียงลำพังแยกไม่ออกระหว่าง "ช้าแต่เจอครบ" กับ "เร็วแต่เจอไม่กี่อัน"

**RBULT คือแบบหลัง** — ARL₁ = 11.40 คำนวณจาก fault chunk เพียง 5 อันที่มันจับได้ อีก 89 อันไม่เคยถูกนับเข้าไปเลย ตัวเลข ARL₁ ที่รายงานมาตลอดจึงไม่ได้บอกว่าตรวจจับแย่แค่ไหน

> ⚠️ chunk FAR ของทั้งสามวัดจาก in-control เพียง 6 chunk จึงยังไม่ยืนยันว่า 0.00% จริง
> แต่ **detection วัดจาก fault chunk 94 อัน** ซึ่งเป็นตัวอย่างที่มีน้ำหนักพอ ข้อสรุปเรื่อง detection จึงยืนได้

### joint coverage — จุดที่ RBULT ชนะจริง

| method | marginal | **joint** | ผลคูณรายมิติ (ถ้าเป็นอิสระ) |
|---|---:|---:|---:|
| Shewhart | 69.69 | **11.51** | 6.10 |
| EWMA | 58.37 | **0.63** | — |
| Full-Hist Percentile | 99.24 | 97.26 | — |
| **RBULT-SPC** | 99.82 | **99.20** | — |

Shewhart มี marginal 69.69% แต่ joint เหลือ 11.51% เพราะ coverage รายมิติเหลื่อมกันมาก — สองช่องอุณหภูมิได้ 24.12% และ 25.65% (Phase I คือ chunk แรกซึ่งไม่ครอบคลุมพิสัยของ random walk) ส่วนอีกสามช่องได้ 98–100%

**marginal coverage ปิดบังเรื่องนี้ไว้หมด** — และนี่คือเหตุผลที่ joint coverage ต้องอยู่ในตารางหลัก

### 1.3 width ratio — เปลี่ยนตัวหาร และปิด §4.1 ไปพร้อมกัน

ค่าเฉลี่ยความกว้างแบบดิบ **ใช้ไม่ได้** เพราะมิติอยู่คนละหน่วย (เคลวิน / rpm / นิวตัน-เมตร / นาที)

| feature | พิสัยข้อมูล | Shewhart | Percentile | RBULT |
|---|---:|---:|---:|---:|
| Air temperature [K] | 9.2 | 1.4 | 8.6 | 9.3 |
| Process temperature [K] | 8.1 | 1.3 | 7.2 | 8.1 |
| **Rotational speed [rpm]** | **1,718.0** | **1,233.3** | **1,116.0** | **1,217.3** |
| Torque [Nm] | 72.8 | 60.4 | 51.4 | 62.3 |
| Tool wear [min] | 253.0 | 390.1 | 229.0 | 233.1 |
| เฉลี่ยดิบ | | 337.3 | 282.4 | 306.0 |

**rpm กินสัดส่วน 73–80% ของค่าเฉลี่ย** และ**ลำดับกลับด้านเมื่อ normalize** — Shewhart ดูกว้างสุดด้วยค่าดิบ (337.3) แต่จริง ๆ แคบสุด (0.926) เพราะ Tool wear ของมันกว้างเกินพิสัยข้อมูล (390.1 ต่อ 253.0) ขณะที่สองช่องอุณหภูมิแคบมาก (1.4 ต่อ 9.2)

**เปลี่ยนเป็น:** normalize ต่อมิติก่อนเฉลี่ย โดยตัวหารคือช่วงที่ครอบคลุม $1-\alpha_{\text{dim}}$ ของ**แถว in-control เท่านั้น**

> **ปิด §4.1 ไปพร้อมกัน** — `oracle_widths()` เดิมรับ dataframe ทั้งก้อนรวมแถว fault ตัวหารจึงบวมด้วยสิ่งที่ chart ควรจับได้ · ตัวกรองเป็น**ระดับแถว ไม่ใช่ระดับ chunk**: AI4I มี in-control 9,661 แถว เทียบกับ 6 chunk จึงได้ ~48 จุดต่อหางที่ $\alpha_{\text{dim}} = 0.01$ แทนที่จะเป็น 3

**ผลตรงกับที่คาดไว้เป๊ะ:**

| | ค่า |
|---|---:|
| `width_ratio_global` (ตัวหารปนเปื้อน) | 1.105 |
| **`width_ratio` (ตัวหาร in-control)** | **1.164** |
| อัตราการบวมของตัวหาร | **1.053×** |

บันทึกเดิมประเมินไว้ว่า AI4I ตัวหารบวม **1.05×** และค่าจริงควรเป็น **1.11 → 1.16** — **วัดได้ตรงทุกหลัก** ซึ่งเป็นการยืนยันทั้งการวินิจฉัยเดิมและการแก้ครั้งนี้

### สิ่งที่ตารางนี้บอกจริง ๆ

**1. แกน state คือข้อได้เปรียบที่วัดได้สะอาดที่สุด** — RBULT เก็บ 433 ค่า เทียบกับ percentile 50,000 ค่า (**115×**) และ bootstrap 2,050,000 ค่า (**4,734×**) และอัตราส่วนนี้โตตาม $N$ ขณะที่ 433 ไม่โต

**2. กลไกเชื่อมกันครบแล้ว** — RBULT กว้างกว่าที่ควร **16.4%** (width ratio 1.164) ซึ่งอธิบายทั้ง coverage
ที่สูงสุด (99.82%) **และ** detection ที่ต่ำสุด (5.32%) พร้อมกัน ส่วน percentile กับ bootstrap อยู่ที่ 1.05
คือเกือบพอดี จึงตรวจเจอมากกว่า 4.4–6.8 เท่าที่ FAR เท่ากัน **ขอบที่กว้างเกินคือสาเหตุโดยตรงของ detection ที่แย่**

**3. RBULT ไม่ได้ชนะด้าน false alarm** — chunk FAR เท่ากับ percentile และ bootstrap ที่ 0.00% ทั้งสามตัว ส่วน sample FAR ที่ 0.18% ต่ำกว่าเป้า $\alpha_{\text{dim}} = 0.01$ ถึง 5.7 เท่า คือ**ช่วงกว้างเกิน** ไม่ใช่ calibrate ได้ดี

**4. RBULT ตรวจจับช้าที่สุดในกลุ่มที่เตือนจริง** — ARL₁ 11.40 เทียบกับ percentile 2.59 และ bootstrap 1.68 (ยังไม่จับคู่ $\text{ARL}_0$ จึงยังสรุปไม่ได้ แต่ทิศทางสอดคล้องกับผลของ arm B ที่อื่น)

**5. ต้นทุนต่อ chunk เป็นแบบ event-driven** — วัดไว้ก่อนถอด latency ออก: **62 จาก 100 chunk ใช้เวลา < 2 ms**
chunk ที่ขอบขยับ (52 อัน) มี median 99.69 ms เทียบกับ chunk ที่ขอบนิ่ง (48 อัน) ที่ 1.23 ms — ต่างกัน **81 เท่า**
และ chunk แพงสุด 8 อันกินเวลา 47% ของทั้งหมด

**สัดส่วน chunk ที่ขยายขอบ (52%)** เป็นสมบัติของวิธีและข้อมูล ไม่ใช่ของเครื่อง จึงเป็นตัวเลขเชิงโครงสร้าง
ที่ยังอ้างได้ ต่างจาก wall-clock ที่ถอดออกไป — **ยังไม่ได้ใส่เป็นคอลัมน์ใน benchmark**

> ผลการแยก detection รายโหมดความเสียหาย (TWF/HDF/PWF/OSF/RNF) อยู่ใน
> `results/ai4i_failure_modes_persample.csv` — ที่สำคัญคือ **HDF ได้ 0.00× ทุก method** ซึ่งเป็นข้อจำกัดเชิงสถาปัตยกรรมของการเฝ้าทีละมิติ ไม่ใช่การจูน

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

### 1.1 🔴 `0.52 KB` คงที่เพราะวิธีวัด ไม่ใช่เพราะ state คงที่ — **แก้แล้ว**

วัด state จริงตลอดสตรีม (ก่อนแก้):

| chunk | $N$ ที่เห็น | **รายงาน** | **engines จริง** | results จริง | history จริง |
|---:|---:|---:|---:|---:|---:|
| 10 | 1,000 | 0.52 KB | 17.67 KB | 24.66 KB | 39.24 KB |
| 50 | 5,000 | 0.52 KB | 24.81 KB | 40.64 KB | 188.49 KB |
| 100 | 10,000 | **0.52 KB** | **25.63 KB** | **52.86 KB** | **370.48 KB** |

ค่า 0.52 KB เป็นค่าคงที่**โดยโครงสร้างของการวัด** — จะได้ 0.52 ไม่ว่าข้างในเป็นอะไร จึงไม่ได้เป็นหลักฐานของ $O(D)$ เลย และ state จริง**โตขึ้น 45%**

### สาเหตุ — เจาะเข้าไปใน engine

| attribute | chunk 10 | chunk 100 | เป็นอะไร |
|---|---:|---:|---|
| `max_list` | 56 B | 3,320 B | จุดข้อมูลใน bin หางขวา — **เขียนทับทุก chunk** ถูกจำกัดด้วย $k$ ไม่ใช่ $N$ ✅ |
| `min_list` | 448 B | 56 B | เหมือนกัน ✅ |
| **`avg`** | 456 B | **1,224 B** | ❌ `self.avg.append()` ทุก chunk |
| **`std`** | 456 B | **1,224 B** | ❌ `self.std.append()` ทุก chunk |

`bootstrap_online.py` append เข้า `avg`, `std`, `nlearn_l`, `nlearn_r` ทุก chunk แต่**ทุกจุดที่อ่านในทั้ง package อ่านแค่ `[-1]` หรือเช็คว่าว่างเปล่า** — ไม่มีการ index ตำแหน่งอื่นเลย

**อัลกอริทึมเป็น $O(D)$ จริง แต่ implementation รั่วเป็น $O(M)$**

### การแก้ (18 ก.ย. 2026)

เพิ่ม `keep_epoch_history: bool = False` บน `BootstrapOnline` และส่งผ่านจาก `RBULTControlChart`

- **default (`False`)** — ทั้ง 4 list เก็บแค่ entry ล่าสุดผ่าน `_epoch_append()` → state คงที่
- **`True`** — สะสมทั้งหมดเหมือนเดิม สำหรับการ plot และ diagnostics

**ตรวจว่าผลไม่เปลี่ยน** (AI4I, seed ตรึงที่ 99):

| | ผล |
|---|---|
| ขอบเขตควบคุมทั้ง 5 มิติ | **เหมือนกันทุกทศนิยม (10 ตำแหน่ง)** |
| `overall_coverage_pct` | 99.824 = 99.824 ✅ |
| `joint_coverage_pct` | 99.2 = 99.2 ✅ |
| `total_ooc_chunks` | 5 = 5 ✅ |

**ตรวจว่า state คงที่จริง** — สตรีมสังเคราะห์ Gamma(2,2), $D=5$, $k=100$, 500 chunk ($N$ = 50,000):

| chunk | **default (bounded)** | `keep_epoch_history` |
|---:|---:|---:|
| 25 | 14.62 KB | 19.65 KB |
| 100 | 15.14 KB | 20.34 KB |
| 300 | 15.10 KB | 21.60 KB |
| 500 | **14.82 KB** | **21.99 KB** |
| **chunk 100 → 500** | **−2.1% (แกว่งรอบค่าคงที่)** | **+8.1% (โตต่อเนื่อง)** |

**ข้ออ้าง $O(D)$ เป็นจริงแล้ว ไม่ใช่แค่ยืนยันลอย ๆ** ส่วนที่เหลือคือ `min_list`/`max_list` ซึ่งถูกจำกัดด้วยขนาด chunk $k$ เป็น algorithmic state ที่ถูกต้อง และลู่เข้าค่าคงที่ตามที่วัดได้

> ตัวเลข AI4I ที่เคยประมาณไว้ว่า TEP จะโตถึง ~1.7 MB **ไม่เกิดขึ้นแล้ว** หลังแก้ — แต่ยังไม่ได้วัดจริงบน TEP

### 1.2 เปลี่ยนไปวัด "จำนวนค่าที่เก็บ" แทน byte — **ทำแล้ว**

การวัด byte ของ Python มีปัญหาที่แก้ไม่ได้ในตัวมันเอง: มันขึ้นกับ overhead ของ CPython (float 24 B + pointer 8 B ต่อค่า ทั้งที่ข้อมูลจริง 8 B) ขณะที่ข้ออ้าง $O(D)$ เป็นข้อความเรื่อง**อัลกอริทึม** จึงวัดคนละเรื่องกับสิ่งที่อ้างตั้งแต่ต้น

เพิ่ม `online_bootstrap/state_size.py` รายงาน **2 แกน**:

| แกน | เมตริก | ตอบคำถาม | มาตรฐานของวงการไหน |
|---|---|---|---|
| **A** | `state_cardinality()` — จำนวนค่าตัวเลขที่เก็บ | ขนาดของ**อัลกอริทึม** ไม่ขึ้นกับภาษา | data streams / sketching — P-square รายงาน "5 markers", Count-Min "d×w counters", HyperLogLog "m registers" |
| **B** | `state_bytes_kb()` = แกน A × `sizeof(dtype)` | **ฮาร์ดแวร์จะถือกี่ KB** ปราศจาก overhead ของ Python | embedded / TinyML รายงาน SRAM เป็น KB |

> **ทั้งสองแกนไม่บอกอะไรเกี่ยวกับ latency เลย** space กับ time เป็นคนละแกน และบน AI4I มันชี้กันคนละทาง — RBULT เก็บน้อยกว่า percentile 115 เท่า แต่ช้ากว่า 90 เท่า เพราะคอขวดคือ distribution fitting ไม่ใช่ปริมาณข้อมูล **ห้ามอ้าง cardinality เพื่อสนับสนุนข้ออ้างเรื่อง real-time หรือ edge latency**

### กฎการนับ (ประกาศไว้ใน docstring เพราะแต่ละข้อเป็นการตัดสินใจ)

1. `int`/`float`/`bool`/numpy scalar = 1 · `ndarray` = `.size` · container = ผลรวมสมาชิก · object = ผลรวม `__dict__` + `__slots__` · `str`/`None` = 0
2. **dedup เฉพาะ container** เพื่อกัน cycle — **ไม่ dedup scalar** เพราะ CPython intern `True`/`False`/int เล็กไว้ ตัวนับรุ่นแรกที่ผมเขียนทำแบบนั้นแล้ว**นับขาดทุก engine**
3. **ไม่นับ configuration constant** (13 ตัวต่อมิติ: `numbin`, `nboost`, ธง ablation) เพราะไม่ได้เปลี่ยนตามข้อมูล — เปิดได้ด้วย `include_config=True`

**ขอบเขต** — `RBULTControlChart.state_cardinality()` นับ `engines` + P-square ทั้ง 3 ชุด **ไม่นับ** `self.history` และ `self.results` (`ResBootstrap`) ซึ่งยืนยันแล้วว่า append ทุก chunk เพื่อการ plot → เป็น bookkeeping ไม่ใช่ state

### ผลที่ได้ (AI4I, $D=5$, $N=10{,}000$, $k=100$)

| method | **แกน A: ค่าที่เก็บ** | **แกน B: KB (×8)** | `getsizeof` เดิม | สูตร |
|---|---:|---:|---:|---|
| Shewhart | **10** | 0.08 | 0.23 | $2D$ |
| EWMA | **15** | 0.12 | 0.45 | $3D$ |
| **RBULT-SPC** | **432** | **3.38** | 0.52 | $D(c + \lvert\text{tail}\rvert)$, tail $\le 2k$ |
| Full-Hist Percentile | **50,000** | 390.62 | 413.78 | $ND$ |
| Bootstrap (B=200) | **2,050,000** | 16,015.62 | 16,038.78 | $ND + BN$ |

**Percentile ÷ RBULT = 115×** และอัตราส่วนนี้โตขึ้นเรื่อย ๆ ตาม $N$ ซึ่งคือสาระของข้ออ้าง

ตัวเลขทั้งสามคอลัมน์อยู่ใน `spc_ai4i_benchmark_results.csv` แล้ว (`state_values`, `state_kb_c`, `peak_memory_kb` ตัวหลังทำเครื่องหมาย DEPRECATED ไว้)

### ข้ออ้างที่ควรเขียนลง paper

$$\text{state} = O(D \cdot k), \quad \textbf{ไม่ขึ้นกับ } N$$

**ไม่ใช่ $O(D)$ เปล่า ๆ** เพราะ tail bin ถูกจำกัดด้วย $2k$ ต่อมิติ — แต่ $k$ คือขนาด chunk ที่ผู้ใช้เลือก ไม่ใช่ความยาวสตรีม ซึ่งเป็นสาระจริงของข้ออ้าง **และเป็นข้อความที่ป้องกันได้ดีกว่า** เพราะ reviewer ที่อ่านโค้ดจะเจอ `min_list`/`max_list` แล้วตั้งคำถามกับ $O(D)$ ทันที

### 🟡 ผลพลอยได้ — P-square 2 ใน 3 ชุดไม่เคยถูกใช้

chart สร้าง P-square 3 ชุดต่อมิติ (`_z_quantile`, `_x_lo`, `_x_hi`) แต่ **`alpha_filter_basis` เลือกใช้ได้ทีละชุด**

ตรวจบน AI4I: `_x_lo` และ `_x_hi` มี `_count = 0` — **ไม่เคยรับข้อมูลแม้แต่ค่าเดียว** ค้างอยู่ที่ 3 ค่าตั้งต้นตลอด ส่วนตัวที่ทำงานคือ `_z_quantile` (23 ค่าเมื่อ initialize ครบ)

เปลืองประมาณ 40 ค่าต่อมิติ (200 ค่าที่ $D=5$ ราว 46% ของ 432) ไม่ใช่บั๊กเชิงผลลัพธ์ แต่ถ้าจะเคลมตัวเลข state ควรสร้างเฉพาะชุดที่ใช้

> ระหว่างเขียนส่วนนี้ผมนับผิดรอบหนึ่ง — `_state_objects()` ตอนแรกนับแค่ `_x_lo`/`_x_hi` ซึ่งเป็นชุดที่ตายอยู่ จึงได้ 317 แทนที่จะเป็น 432 แก้แล้ว

### สิ่งที่ยังต้องทำ

1. ขยาย 2 แกนนี้ไปยัง benchmark อีก 4 ตัว แล้วปรับตัวเลข 180× / 130,000× ที่อ้างอยู่
2. `self.history` ยังโตเป็น $O(M)$ — deployment จริงต้องปิด
3. สร้าง P-square เฉพาะ basis ที่ใช้

---

## 2. 🔴 baseline ชื่อ "Full-History Bootstrap" ไม่มี bootstrap อยู่เลย — **แก้แล้ว**

### สิ่งที่พบ

```python
lcl, ucl = np.percentile(hist_vals, [0.5, 99.5])
```

**ไม่มีการ resample แม้แต่ครั้งเดียว** — นี่คือ empirical percentile ธรรมดา ชื่อ baseline ไม่ตรงกับสิ่งที่โค้ดทำ

**ไม่ใช่แค่ AI4I — เป็นทุกสคริปต์ benchmark ของ Tier 2** ตรวจด้วยการนับการเรียกใช้:

| สคริปต์ | ชื่อ baseline เดิม | `np.random.choice` / `resample` | `np.percentile` |
|---|---|---:|---:|
| `exp_spc_benchmark.py` | Full-History Bootstrap | **0** | 1 |
| `exp_metropt3_benchmark.py` | Full-History Bootstrap | **0** | 1 |
| `exp_pump_benchmark.py` | Full-History Bootstrap | **0** | 1 |
| `exp_waterpump_benchmark.py` | Full-History Bootstrap | **0** | 1 |
| `exp_tep_benchmark.py` | **Sliding-Window** Bootstrap (W=2000) | **0** | 1 |
| `exp_tep_sensitivity.py` | Sliding-Window Bootstrap (W=2000) | **0** | 1 |

library **มี** bootstrap จริง (`bootstrap_online.py:255,296`, `bootstrap_v1.py:73,79` ใช้ `np.random.choice(..., replace=True)`) แต่ถูกเรียกใช้โดย **RBULT เท่านั้น** ไม่เคยถูกเรียกในฝั่ง baseline

### ทำไมเรื่องนี้สำคัญ

`research_plan.md:18` วางแรงจูงใจของงานไว้ว่า *"วิศวกรคุณภาพพึ่งพา **Conventional Bootstrap** ในการประมาณ LCL/UCL แบบ non-parametric"* — paper จึงวางตัวเองเป็นทางเลือกที่ประหยัดกว่า conventional bootstrap **แต่ไม่เคยเทียบกับ conventional bootstrap จริงสักครั้ง**

### สิ่งที่ทำไปแล้ว (18 ก.ย. 2026)

**1. เปลี่ยนชื่อทั้ง 6 สคริปต์** → `Full-History Percentile` / `Sliding-Window Percentile`

**2. เพิ่ม bootstrap จริงเป็น baseline ที่ 5** ใน `exp_spc_benchmark.py` — `BOOT_B = 200` resample แบบคืนที่จากประวัติชุดเดียวกัน หา percentile ต่อ resample แล้วเฉลี่ย ใช้ `np.random.default_rng(99)` แบบ local generator จึงไม่รบกวน global state ที่ RBULT ใช้

baseline 3 กับ 4 ต่างกันแค่ขั้นเดียว: ตัวหนึ่งกด `np.percentile` ครั้งเดียว อีกตัว resample 200 รอบก่อน

### ผลที่ได้ — AI4I, รันใหม่ 18 ก.ย. 2026

เทียบเฉพาะสองตัวที่ต่างกันแค่ขั้น resample (ทั้งคู่ประเมินกับขอบสุดท้าย ระดับเป้าหมาย 99%):

| เมตริก | Full-Hist Percentile | **Bootstrap (B=200)** | ผล |
|---|---:|---:|---|
| Coverage (%) *(เป้า 99)* | 99.24 | **99.07** | bootstrap **ใกล้เป้ากว่า** |
| Joint Coverage (%) | **97.26** | 96.74 | percentile ดีกว่า |
| Mean Interval Width | **282.45** | 283.00 | ต่างกัน 0.2% |
| Detection (%) | 23.40 | **36.17** | bootstrap **เจอมากกว่า 1.5×** |
| Chunk FAR (%) | 0.00 | 0.00 | เท่ากัน |
| **State values** | **50,000** | **2,050,000** | **41× มากกว่า** |

**แก้ข้อสรุปเดิม:** ฉบับก่อนของหัวข้อนี้เขียนว่า bootstrap *"ให้ coverage ต่ำกว่า percentile"* ซึ่งวัดด้วย
protocol เก่า (สะสมราย chunk) และ**ไม่ยืนแล้ว** เมื่อประเมินทั้งคู่กับขอบสุดท้ายอย่างเท่าเทียม **bootstrap
calibrate ได้ใกล้เป้า 99% กว่าเล็กน้อย และ detect ได้มากกว่า 1.5 เท่าที่ FAR เท่ากัน**

ผลที่ยืนคือ **ต้นทุน**: bootstrap ต้องเก็บ **41 เท่า** ของ state (ประวัติ + เมทริกซ์ resample ที่ต้องมีพร้อมกัน)
เพื่อแลกกับความต่างทางสถิติระดับเศษเสี้ยว

ทิศทางนี้สอดคล้องกับ `results/ORIGINAL_DESIGN_REPORT.md` §3.1 ซึ่งพบว่าที่ระดับตื้น ($c = 0.99$)
`bs/emp` = 0.91–0.96 คือ **bootstrap ดีกว่าเล็กน้อย** ส่วนที่ระดับลึก ($c = 0.9999$) กลับเป็น 1.10–1.16
คือแย่กว่า — AI4I รันที่ $c = 0.99$ จึงตกอยู่ในแถวแรก **ข้ออ้างว่า percentile ชนะ bootstrap ใช้ได้เฉพาะที่
ระดับลึก ไม่ใช่ทุกกรณี**

กลไกยังเป็นตัวเดิมที่ §4.1 ของรายงานนั้นอธิบาย — การเฉลี่ย percentile ข้าม resample **ดึงค่า quantile เข้าด้านใน** ขอบจึงแคบกว่าเล็กน้อย ซึ่งที่ระดับตื้นทำให้ใกล้เป้ากว่า และทำให้ detection สูงกว่า (ขอบแคบ → เตือนบ่อยกว่า) ส่วนที่ระดับลึกการดึงเข้าด้านในกลายเป็นความเอนเอียงที่ทำให้สั้นเกิน

> เพิ่มเติม: `2,050,000 = 50,000` (ประวัติ) `+ 200 × 10,000` (เมทริกซ์ resample ที่ต้องมีอยู่พร้อมกัน) ตัวหลังคือต้นทุนที่ percentile ไม่มีเลย

### ข้อสรุป

**คู่เทียบเดิมไม่ได้อ่อนเกินไป — มันแข็งกว่า bootstrap ด้วยซ้ำ** การที่ Tier 2 เทียบกับ percentile มาตลอด (โดยเรียกผิดชื่อ) จึงเป็นการเทียบที่**ยากกว่า**สำหรับ RBULT ไม่ใช่ง่ายกว่า ข้อนี้ควรเขียนลง paper ตรง ๆ พร้อมตัวเลขข้างบน แทนที่จะเลี่ยง

### ความเป็นไปได้บนชุดข้อมูลที่ใหญ่กว่า

ต้นทุนของ bootstrap คือ $B \times n \times D$ ต่อ chunk ประมาณจากอัตราที่วัดได้บน AI4I (~$6\times10^7$ ค่า/วินาที):

| ชุดข้อมูล | $n$ สูงสุด | หน่วยความจำชั่วคราวที่ peak | เวลาโดยประมาณ | ทำได้ไหม |
|---|---:|---:|---:|---|
| AI4I 2020 | 10,000 | 15.6 MB | **8.5 วิ (วัดจริง)** | ✅ ทำแล้ว |
| Industrial Pump | 20,000 | 31 MB | ~17 วิ | ✅ |
| TEP (W=2000) | 2,000 | 3.2 MB | ~11 นาที/โหมด | ✅ |
| Water Pump | 220,320 | 352 MB | ~27 นาที | ⚠️ ช้า |
| **MetroPT-3** | **1,516,948** | **2.4 GB ต่อมิติ** | **~7.5 ชม.** | ❌ **ทำไม่ได้** |

**การที่ conventional bootstrap รันไม่ได้เลยบน MetroPT-3 คือหลักฐานสนับสนุนแรงจูงใจของ paper โดยตรง** — ไม่ใช่แค่ "แพงกว่า" แต่ "ใช้ไม่ได้" ที่สเกลนี้ ควรรายงานเป็นผล ไม่ใช่ข้อจำกัด

> ตัวเลขเวลาและหน่วยความจำของ 4 แถวล่างเป็น **การประมาณจากสูตร ยังไม่ได้วัดจริง**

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

## 6. 🟡 ไม่ seed RNG — ผลขยับทุกครั้งที่รัน — **แก้แล้ว**

`exp_spc_benchmark.py` ไม่ได้ seed การ resample ของ bootstrap หลักฐานอยู่ใน commit `1b5fa3e` เอง ซึ่งแก้ไฟล์ผลจากการรันซ้ำ **โดยไม่ได้แก้โค้ดใด ๆ**

| เมตริก | ก่อนรันซ้ำ | หลังรันซ้ำ | เปลี่ยน |
|---|---:|---:|---:|
| Coverage | 99.76% | 99.84% | +0.08 |
| **ARL₁** | **14.25** | **19.00** | **+33%** |

ARL₁ ขยับ 33% จากการรันซ้ำเปล่า ๆ — มากพอจะเปลี่ยนข้อสรุปได้ และตลอดการตรวจสอบครั้งนี้ ARL₁ ของ AI4I ถูกบันทึกได้ **3 ค่า: 11.40 / 14.25 / 19.00** บนโค้ดและข้อมูลชุดเดียวกัน

### การแก้ (18 ก.ย. 2026)

เพิ่มพารามิเตอร์ `seed` บน `RBULTControlChart` และตั้ง `RBULT_SEED = 99` ใน **8 สคริปต์** ที่ยังไม่มี:

`exp_spc_benchmark` · `exp_metropt3_benchmark` · `exp_pump_benchmark` · `exp_waterpump_benchmark` · `exp_tep_benchmark` · `exp_tep_sensitivity` · `exp_tep_differencing_ablation` · `profile_latency`

(`exp_alpha_filter_ablation`, `exp_contraction_ablation`, `exp_ai4i_failure_modes`, `exp_1d_noise_benchmark`, `exp_chunk_extreme_prediction`, `exp_range_prediction` seed อยู่แล้ว)

> **ข้อจำกัดที่ต้องรู้:** ทุกจุดสุ่มบนเส้นทาง bootstrap เรียก `np.random.choice` ซึ่งเป็น **global legacy API** ของ numpy การ seed จึงเป็น `np.random.seed()` ที่กระทบทั้ง process ไม่ใช่ stream เฉพาะ instance — ถ้ามีโค้ดอื่นดึงเลขสุ่มจาก global ระหว่างที่ chart กำลังสตรีม determinism จะหลุด การ refactor ไปใช้ `Generator` ต้องแก้ call site 6 จุดใน legacy code ซึ่งเสี่ยงเกินความจำเป็นตอนนี้
>
> baseline bootstrap ที่เพิ่มใน §2 ใช้ `np.random.default_rng(99)` แบบ local จึงไม่ถูกรบกวน

**ตรวจ:** รัน `exp_spc_benchmark.py` สองครั้งติดกัน แล้วเทียบทุกคอลัมน์ที่ไม่ใช่เวลา

| method | ผล |
|---|---|
| Shewhart / EWMA / Percentile / Bootstrap / **RBULT-SPC** | **IDENTICAL ทั้งหมด** |

latency ยังต่างกันตามปกติ (87.3 → 98.0 ms) ซึ่งถูกต้อง — เป็นการวัดเวลาจริง ไม่ใช่ผลของอัลกอริทึม

**ค่าที่ตรึงได้ของ AI4I ตอนนี้:** coverage 99.82%, sample FAR 0.18%, **ARL₁ = 11.40**, state 433 ค่า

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

| # | งาน | ความพยายาม | ต้องรันใหม่ไหม | สถานะ |
|---|---|---|---|---|
| 1 | เปลี่ยนชื่อ baseline เป็น "Percentile" ทั้ง 6 สคริปต์ (§2) | นาที | ❌ | ✅ **เสร็จ** |
| 2 | เพิ่ม bootstrap จริงเป็น baseline ที่ 5 (§2) | ชั่วโมง | ✅ | ✅ **เสร็จเฉพาะ AI4I** |
| 3 | ขยาย baseline ที่ 5 ไปอีก 4 สคริปต์ — MetroPT-3 รันไม่ได้ ต้องตัดสินใจว่าจะรายงานยังไง | ครึ่งวัน | ✅ | ⬜ |
| 4 | แก้ `avg`/`std`/`nlearn` ให้เก็บแค่ค่าล่าสุด เป็น default (§1.1) | ชั่วโมง | ✅ | ✅ **เสร็จ** |
| 5 | เปลี่ยนไปวัด state cardinality (แกน A) + byte ที่อนุมาน (แกน B) แทน `getsizeof` (§1.2) | ชั่วโมง | ✅ | ✅ **เสร็จเฉพาะ AI4I** |
| 5b | ขยาย 2 แกนไป benchmark อีก 4 ตัว แล้วปรับตัวเลข 180×/130,000× ที่อ้างอยู่ | ครึ่งวัน | ✅ | ⬜ |
| 6 | seed RNG ของ Tier 2 (§6) | นาที | ✅ ทั้งหมด | ✅ **เสร็จ (8 สคริปต์)** |
| 7 | แยกรายงาน coverage เป็น in-sample กับ prequential ให้ชัด และตัด EWMA ออกจากคอลัมน์ coverage (§3) | ชั่วโมง | ❌ มีข้อมูลอยู่แล้ว | ⬜ *(ใส่ caveat ในตารางแล้ว)* |
| 8 | Phase I ที่กรอง in-control และตัด warm-up ออกจากการวัดผล (§5) | ครึ่งวัน | ✅ ทั้งหมด | ⬜ |
| 9 | จับคู่ $\text{ARL}_0$ ก่อนเทียบ $\text{ARL}_1$ (§4) | ตาม `DESIGN_1d_spc_benchmark.md` | ✅ | ⬜ |

---

**เอกสารที่เกี่ยวข้อง:** `results/DATASET_AI4I2020.md` (ลักษณะของชุดข้อมูล), `PROJECT_STATUS.md` §4 (ข้อบกพร่องที่ทราบแล้ว), `experiments/DESIGN_1d_spc_benchmark.md` (การจับคู่ $\text{ARL}_0$)
