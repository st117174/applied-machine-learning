"""Evaluate the fixed case and write SI quantities to JSON and CSV."""

import argparse
import csv
import json
from math import log2
from pathlib import Path

from .model import Pipe


def run(config_path, output):
    parameters = json.loads(config_path.read_text())
    levels = parameters.pop("radial_intervals")
    pipe = Pipe(**parameters)
    if pipe.mean_speed_m_s == 0:
        raise ValueError("The convergence experiment requires a nonzero reference discharge.")
    if not levels or any(b != 2 * a for a, b in zip(levels, levels[1:])):
        raise ValueError("Use successive factor-two refinements.")
    output.mkdir(parents=True, exist_ok=True)
    reference = {
        "reynolds": pipe.reynolds_number,
        "max_speed_m_s": pipe.axial_velocity(0),
        "discharge_m3_s": pipe.exact_discharge,
        "kinematic_drop_m_s2": pipe.kinematic_pressure_drop_per_m,
        "pressure_drop_pa_m": pipe.pressure_drop_pa_per_m,
    }
    (output / "reference.json").write_text(json.dumps(reference, indent=2) + "\n")
    # The area under the normalised radial integrand is one.
    with (output / "profile.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["x", "speed_ratio", "flow_weight"])
        for j in range(101):
            x = j / 100
            ratio = pipe.axial_velocity(x * pipe.radius_m) / pipe.mean_speed_m_s
            writer.writerow([x, ratio, 2 * x * ratio])
    with (output / "convergence.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["intervals", "discharge_m3_s", "relative_error", "observed_order"])
        previous_error = None
        for intervals in levels:
            estimate = pipe.integrated_discharge(intervals)
            error = abs(estimate / pipe.exact_discharge - 1)
            order = "" if previous_error is None else log2(previous_error / error)
            writer.writerow([intervals, estimate, error, order])
            previous_error = error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pipe.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.config, args.output)
