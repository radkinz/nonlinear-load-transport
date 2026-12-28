"""Report planar RMS error and peak absolute longitudinal payload shift in metres."""
from pathlib import Path
import csv
from statistics import mean

for name in ("baseline_pd", "payload_aware_pd", "adaptive_pd", "sliding_mode", "tuned_pd"):
    with (Path("logs/controller_comparison") / (name + ".csv")).open() as stream:
        rows = list(csv.DictReader(stream))
    rms = mean(float(r["tracking_error"]) ** 2 for r in rows) ** 0.5
    peak = max(abs(float(r["payload_disp_base_x"])) for r in rows)
    print(f"{name:20} {rms:.5f} {peak:.5f}")
