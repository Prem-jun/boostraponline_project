# Archive — Tier 2 runs from 8 Sep 2026, superseded

ผลการรัน Tier 2 ชุดเดิม (8 ก.ย. 2026 17:22–17:25) **ห้ามนำตัวเลขในโฟลเดอร์นี้ไปใช้**
เก็บไว้เพื่อการตรวจสอบย้อนหลังเท่านั้น

## ทำไมถึงใช้ไม่ได้

รันก่อนแก้ข้อบกพร่อง 5 อย่างที่กระทบตัวเลขทุกตัว:

| # | ข้อบกพร่อง | ผล |
|---|---|---|
| 1 | baseline ชื่อ "Full-History Bootstrap" **ไม่มี bootstrap อยู่เลย** | คู่เทียบไม่จริง |
| 2 | วัดหน่วยความจำด้วย `sys.getsizeof` | คนละวิธีกันในแต่ละ method เทียบกันไม่ได้ |
| 3 | state leak แบบ `O(M)` ใน `bootstrap_online` | ตัวเลขหน่วยความจำผิด |
| 4 | RNG ไม่ได้ seed | ทำซ้ำไม่ได้ |
| 5 | มีเฉพาะ protocol in-sample | **ลงโทษ chart ที่ขยายอย่างเดียว** — AI4I detection 5.32% กลายเป็น 25.81% เมื่อวัดแบบ one-step-ahead |

## ใช้ไฟล์ไหนแทน

| ชุด | ไฟล์ปัจจุบัน |
|---|---|
| Water Pump | `results/spc_waterpump_v2_*` |
| Industrial Pump | `results/spc_pump_v2_*` |
| MetroPT-3 | `results/spc_metropt3_v2_*` |
| TEP Mode 1 / 3 / 5 | `results/spc_tep_mode{1,3,5}_v2_*` |
| AI4I | `results/spc_ai4i_benchmark_*` (ชื่อเดิม แต่รันใหม่ 21 ต.ค.) |

## ⚠️ TEP Mode 4 ไม่มีผลที่ใช้ได้

`spc_tep_mode4_*` ในโฟลเดอร์นี้เป็นข้อมูลชุดเดียวของ Mode 4 และใช้ไม่ได้
**Mode 4 ยังไม่ได้รันใหม่** — ถ้าจะใช้ใน paper ต้องรันผ่าน `experiments/exp_tep_v2.py`

## เอกสารที่ยังชี้มาที่ไฟล์เหล่านี้

`PROJECT_STATUS.md` · `paper1_experiment_summary.md` · `research_plan.md` ·
`section_experimental_results.md` · `results/TIER2_RERUN_SUMMARY.md` — ทั้งหมดอ้างตัวเลขก่อนการตรวจสอบ
และยังไม่ได้ปรับ
