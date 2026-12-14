"""Reproduce the density sensitivity check on a verified upstream notebook."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

URL = "https://github.com/barbagroup/pipe_verification.git"
REVISION = "6195ce82ef12ab13d80d3d094b533f4a4c8100ef"
NOTEBOOK = "post_processing/Ansys_Analysis -16k_32k_64k.ipynb"
SHA256 = "29f4cc223204bb0655024e2dac88ad4f0ee3e9ec27cd040048db84fb65270999"


def get_cells(repository):
    raw = subprocess.check_output(["git", "-C", str(repository), "show", f"{REVISION}:{NOTEBOOK}"])
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Upstream notebook checksum mismatch.")
    return json.loads(raw)["cells"]


def measure(cells, density):
    # Execute only the reviewed arithmetic and one scalar function of the pinned notebook.
    namespace = {"__builtins__": {}}
    parameters = ast.parse("".join(cells[4]["source"]))
    for assignment in parameters.body:
        block = ast.Module(body=[assignment], type_ignores=[])
        exec(compile(block, NOTEBOOK, "exec"), namespace)
        if assignment.targets[0].id == "rho":
            namespace["rho"] = density
    functions = ast.parse("".join(cells[2]["source"]))
    profile = next(node for node in functions.body if node.name == "analytic_Sol")
    exec(compile(ast.Module(body=[profile], type_ignores=[]), NOTEBOOK, "exec"), namespace)
    axis = namespace["analytic_Sol"](0, namespace["R"], namespace["pressureGrad"])
    return {
        "density_kg_m3": density,
        "mean_speed_m_s": namespace["v"],
        "radius_m": namespace["R"],
        "notebook_re": namespace["Re"],
        "notebook_axis_m_s": axis,
        "expected_axis_m_s": 2 * namespace["v"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local Git clone containing the pinned revision")
    parser.add_argument("--output", type=Path, default=Path("results/audit.json"))
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        repo = args.source
        if repo is None:
            repo = Path(temp) / "pipe_verification"
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "fetch", "-q", "--depth=1", URL, REVISION], check=True)
        cells = get_cells(repo)
        rows = [measure(cells, density) for density in (1.0, 2.0)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = {"source_revision": REVISION, "notebook_sha256": SHA256, "density_check": rows}
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
