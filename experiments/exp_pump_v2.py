"""Industrial Pump on the shared six-arm SPC benchmark.

Replaces the four-arm path in exp_pump_benchmark.py, which predates the metric and protocol
work of 18 Sep 2026. Same core as AI4I and Water Pump, so the three are comparable line by
line.

READ THE FALSE-ALARM ROWS AS UNDEFINED, NOT AS ZERO
---------------------------------------------------
This dataset has ZERO in-control chunks out of 100. Maintenance_Flag flips 10,038 times
across 20,000 rows -- fault stretches average two rows -- so every chunk of 200 picks up a
flag, even though 10,032 rows are individually in control.

Chunk FAR and ARL0 therefore have an empty denominator and are NOT measurable here. The
code returns NaN rather than a flattering 0.00, and this run doubles as the check that it
still does. Detection is computed against 100 fault chunks with nothing to compare it to,
so it says how often the chart alarms, not how well it discriminates.

What this dataset can still answer: coverage, joint coverage, width ratio and state
cardinality, which are interval-estimation questions and need no in-control chunks.

NOT A TIME SERIES
-----------------
Lag-1 autocorrelation is within +/-0.012 on all five channels, and the rows interleave five
pumps (Pump_ID takes 5 values, not in contiguous blocks), so consecutive rows usually come
from different machines. Operational_Hours looks like a clock but does not increase along
the file (autocorr +0.0005), so it is a per-row attribute rather than a counter. There is no
timestamp column.

Consequences: no arrival period, so utilization U = C/T is undefined as it is on AI4I; ARL1
counts chunks that are not time-ordered, so its meaning is weak; and "one step ahead" means
"data not yet seen" rather than "the future".

No differencing, and here the reason is the opposite of the usual one: the channels are
already i.i.d., so differencing would turn white noise into noise with autocorrelation -0.5
and gain nothing. See results/STATIONARITY_CHECK.md.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from experiments.exp_spc_benchmark import run_spc_benchmark
from experiments.exp_pump_benchmark import load_and_preprocess_pump_data

PUMP_FEATURES = ['Temperature', 'Vibration', 'Pressure', 'Flow_Rate', 'RPM']


def run_pump(csv_path: str = 'Large_Industrial_Pump_Maintenance_Dataset.csv') -> dict:
    df = load_and_preprocess_pump_data(csv_path)
    return run_spc_benchmark(
        df=df, features=PUMP_FEATURES, label_col='Maintenance_Flag',
        dataset_label='Industrial Pump Maintenance Dataset',
        csv_output='results/spc_pump_v2_results.csv',
        md_output='results/spc_pump_v2_comparison.md',
        chunk_size=200)


if __name__ == '__main__':
    run_pump()
