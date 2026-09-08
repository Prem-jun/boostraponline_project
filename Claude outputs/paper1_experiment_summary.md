# สรุปการทดลองทั้งหมดของ Paper 1: RBULT-SPC

> สรุปจากไฟล์ผลการทดลองทั้งหมดในโปรเจกต์ — 3 กันยายน 2569

---

## ภาพรวมโครงสร้างการทดลอง

การทดลองแบ่งออกเป็น **2 Tier** ตามลักษณะข้อมูล:

| Tier | ชื่อ | วัตถุประสงค์ |
|---|---|---|
| **Tier 1** | 1D Synthetic Gold Standard Suite | ตรวจสอบ correctness ทางทฤษฎี ควบคุม ground-truth ได้ |
| **Tier 2** | Multivariate Industrial Benchmarks | พิสูจน์ว่าใช้งานได้จริงในข้อมูล real-world |

---

## Tier 1: 1D Synthetic Benchmark — "7-Scenario Gold Standard Suite"

### การออกแบบการทดลอง

**5 การแจกแจง (Distributions):**
- Gaussian, Laplace, Gamma, Beta, Mixture

**7 Scenarios ของ Noise/Contamination:**

| Scenario | คำอธิบาย |
|---|---|
| **A** | Clean data (ไม่มี noise) |
| **B1** | GAWN noise ระดับ 0.1σ |
| **B2** | GAWN noise ระดับ 0.2σ |
| **B3** | GAWN noise ระดับ 0.3σ |
| **C1** | Impulse Spikes 1% ของข้อมูล |
| **C2** | Impulse Spikes 5% ของข้อมูล |
| **C3** | Impulse Spikes 10% ของข้อมูล |

**Experimental Grid:**
- Chunk sizes: 3 ระดับ
- Alpha levels: 2 ระดับ (α_sys ต่างกัน)
- Protocols: 2 แบบ — In-Sample Adaptation + One-Step-Ahead Pre-Sequential Predictive

**Methods ที่เปรียบเทียบ:**
- Traditional Offline Bootstrap (baseline)
- **RBULT Online Bootstrap** (proposed)

### ผลลัพธ์หลัก Tier 1

- RBULT Online Bootstrap รักษา **Coverage Rate** ใกล้เคียง target α ได้ในทุก distribution และทุก scenario
- ทำงานได้ดีทั้ง Clean (A) และสภาวะ contaminated (B1–B3, C1–C3)
- ภายใต้ Protocol แบบ Pre-Sequential Predictive (ยาก/realistic กว่า) RBULT ยังคงให้ผลใกล้เคียง Offline Bootstrap ทั้งที่ใช้ข้อมูลน้อยกว่ามาก
- Impulse Spike 10% (C3) เป็นสภาวะที่ท้าทายที่สุด แต่ RBULT ยังคง robust ผ่าน Z-score pre-filtering (Algorithm 4)

---

## Tier 2: Multivariate Industrial Benchmarks

### 2.1 รายละเอียดชุดข้อมูล

| Dataset | D (มิติ) | N (สังเกต) | ลักษณะข้อมูล |
|---|:---:|---:|---|
| **AI4I 2020** | 5 | 10,000 | Predictive maintenance, industrial sensors |
| **MetroPT-3** | 7 | 1,516,948 | Metro compressor, large-scale streaming |
| **Industrial Pump** | 5 | 20,000 | Pump sensor data |
| **Water Pump** | 10 | 220,320 | SCADA water pump, high-dim |
| **TEP Mode 1** | 34 | 1,740,000 | Tennessee Eastman Process, very high-dim |
| **TEP Mode 3** | 34 | 1,739,400 | TEP operating mode 3 |
| **TEP Mode 4** | 34 | 1,719,000 | TEP operating mode 4 |
| **TEP Mode 5** | 34 | 1,729,800 | TEP operating mode 5 |

### 2.2 ผลลัพธ์ Coverage Rate และ False Alarm Rate (FAR)

| Dataset | Coverage Rate | Sample FAR | ความคิดเห็น |
|---|:---:|:---:|---|
| AI4I 2020 | **98.40%** | 1.60% | ดีมาก, ใกล้ target α = 2% |
| MetroPT-3 | **98.90%** | 1.10% | ดีมาก แม้ข้อมูลกว่า 1.5 ล้านสังเกต |
| Industrial Pump | **99.40%** | 0.60% | ดีเยี่ยม, conservative เล็กน้อย |
| Water Pump | **99.95%** | 0.05% | Conservative มาก (10 มิติ, data เรียบ) |
| TEP Mode 1 | **96.74%** | 3.27% | ดีสำหรับ 34 มิติ |
| TEP Mode 3 | **93.71%** | 6.29% | Mode ที่ท้าทายที่สุด |
| TEP Mode 4 | **96.67%** | 3.33% | ดี |
| TEP Mode 5 | **97.79%** | 2.21% | ใกล้ target มากที่สุด |

> **หมายเหตุ:** C_thresh = 7 (Bonferroni-corrected threshold สำหรับ 34 มิติ TEP)

### 2.3 ผลลัพธ์ Memory Usage — จุดเด่นที่สำคัญที่สุด

| Dataset | D | **RBULT RAM** | **Baseline (Full History) RAM** | Memory Savings |
|---|:---:|---:|---:|---:|
| AI4I 2020 | 5 | **0.52 KB** | 413.78 KB | **~796×** |
| MetroPT-3 | 7 | **0.70 KB** | 90,932.70 KB | **~129,900×** |
| Industrial Pump | 5 | **0.52 KB** | 826.91 KB | **~1,590×** |
| Water Pump | 10 | **0.98 KB** | 17,667.15 KB | **~18,000×** |
| TEP Mode 1–5 | 34 | **3.23 KB** | 504,425.95 KB (Mode 1) | **~156,000×** |

**ข้อสังเกต:** RBULT ใช้ memory คงที่ตาม O(D) — ไม่เพิ่มตาม N เลย ในขณะที่ baseline scale ตาม dataset size

### 2.4 ผลลัพธ์ Latency (Processing Time)

| Dataset | D | RBULT Latency | ความคิดเห็น |
|---|:---:|---:|---|
| AI4I 2020 | 5 | 35.99 ms | Fast |
| MetroPT-3 | 7 | **5.31 ms** | เร็วที่สุด (chunk size ใหญ่กว่า) |
| Industrial Pump | 5 | 17.19 ms | Fast |
| Water Pump | 10 | 44.27 ms | ช้าขึ้นเล็กน้อยตาม D |
| TEP Mode 1 | 34 | 15.38 ms | ดีมากสำหรับ 34 มิติ |
| TEP Mode 3 | 34 | 33.55 ms | |
| TEP Mode 4 | 34 | 44.44 ms | |
| TEP Mode 5 | 34 | 37.61 ms | |

### 2.5 Benchmark Baselines ที่เปรียบเทียบ

| Baseline | คำอธิบาย |
|---|---|
| **Shewhart (3-sigma)** | Classic control chart, assumes Gaussian |
| **EWMA** | Exponential weighted moving average |
| **Full-History Bootstrap** | Bootstrap บน data ทั้งหมด (O(N) memory) |
| **Sliding-Window Bootstrap** | Bootstrap บน window W = 2,000 ล่าสุด |

---

## Tier 2 (Extra): TEP Threshold Sensitivity Study

### วัตถุประสงค์
ทดสอบว่า RBULT robust ต่อการเลือก C_thresh (Bonferroni threshold) มากน้อยเพียงใด

### การออกแบบ
- Dataset: TEP Mode 1 (34 มิติ)
- C_thresh ∈ {5, 10, 15}
- เปรียบเทียบ RBULT vs Shewhart, EWMA, Full-History Bootstrap, Sliding-Window Bootstrap

### ผลลัพธ์

| C_thresh | RBULT Chunk FAR | RBULT ARL0 | Baselines Chunk FAR |
|:---:|:---:|:---:|:---:|
| 5 | **0.00%** | 38.0 | 92–100% |
| 10 | **0.00%** | 38.0 | 92–100% |
| 15 | **0.00%** | 38.0 | 92–100% |

**ข้อสรุปสำคัญ:**
- RBULT บรรลุ Chunk FAR = 0.00% ที่ทุก threshold — หมายความว่าไม่มี false alarm ในระดับ chunk เลย
- ARL0 = 38.0 คงที่ทุก threshold → RBULT ไม่ sensitive ต่อการเลือก C_thresh
- Baselines ทุกตัวมี Chunk FAR 92–100% → เกิด false alarm แทบทุก chunk (ปัญหาร้ายแรงมากสำหรับ streaming)

---

## สรุปภาพรวม: จุดแข็งของ RBULT จากผลการทดลอง

### 1. Coverage Rate ดี
ในทุก dataset RBULT รักษา coverage ≥ 93.7% (ส่วนใหญ่ > 96%) ซึ่งใกล้เคียง target α

### 2. Memory Savings ดราม่าติก
- Memory ลดลง **ตั้งแต่ 800× ถึง 156,000×** เทียบกับ Full-History baseline
- คงที่ที่ O(D) ไม่ขยายตาม N แม้จะมีข้อมูลกว่า 1.7 ล้านสังเกต

### 3. Latency ต่ำ
ทุก dataset ประมวลผลได้ภายใน < 50 ms ต่อ chunk ซึ่งรองรับ real-time streaming ได้

### 4. Robust ต่อ Parameter Selection
Threshold sensitivity study แสดงว่า RBULT ทำงานได้สม่ำเสมอโดยไม่ต้องปรับ C_thresh อย่างละเอียด

### 5. Scales ไปกับ Dimensionality
จาก D=5 ถึง D=34 RBULT ยังทำงานได้ดีและ memory ยังคง O(D) ตลอด

### 6. False Alarm Control ดีกว่า Baselines
Baselines มี Chunk FAR 92–100% บน TEP ในขณะที่ RBULT = 0.00% — ความแตกต่างนี้สำคัญมากในบริบท industrial IoT ที่ false alarm มีต้นทุนสูง

---

## Metrics ที่ใช้ประเมิน (7 ตัว)

| Metric | คำอธิบาย |
|---|---|
| **Coverage Rate** | สัดส่วนข้อมูลปกติที่อยู่ในขอบเขต (target ≈ 1-α) |
| **Sample FAR** | False Alarm Rate ระดับ individual sample |
| **Chunk FAR** | False Alarm Rate ระดับ data chunk |
| **ARL0** | Average Run Length under in-control (ยิ่งสูงยิ่งดี) |
| **ARL1** | Average Run Length under out-of-control (ยิ่งต่ำยิ่งดี) |
| **Peak RAM** | ปริมาณ memory สูงสุดที่ใช้ (KB) |
| **Latency** | เวลาประมวลผลต่อ chunk (ms) |

---

*สรุปโดย Claude (Cowork) จากไฟล์ผลการทดลองของ Prem Junsawang — RBULT Project*
