"""Execute notebook using the interpreter that invoked this script."""

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from src.utils.config import PROJECT_ROOT

root = PROJECT_ROOT
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--in-process", action="store_true", help="Validate without a Jupyter kernel/socket"
)
parser.add_argument(
    "--smoke", action="store_true", help="Two GastroNet images with ROI"
)
parser.add_argument(
    "--notebook", default="notebooks/gastronet_dinov2_exploration.ipynb"
)
parser.add_argument("--output", help="Optional output notebook relative to SRC2")
parser.add_argument(
    "--syntax-only",
    action="store_true",
    help="Validate notebook structure and Python cells without executing them",
)
args = parser.parse_args()
if args.syntax_only:
    from src.exploration.notebooks import validate_cells

    validate_cells(nbformat.read(root / args.notebook, as_version=4))
    print("Notebook structure and all code cells passed.")
    sys.exit(0)
kernel_root = root / ".cache/jupyter"
spec = kernel_root / "kernels/src2-validation"
spec.mkdir(parents=True, exist_ok=True)
(spec / "kernel.json").write_text(
    json.dumps(
        {
            "argv": [
                sys.executable,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ],
            "display_name": "SRC2 validation",
            "language": "python",
            "env": {
                "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
                "IPYTHONDIR": str(root / ".cache/ipython"),
                "JUPYTER_RUNTIME_DIR": str(root / ".cache/jupyter/runtime"),
            },
        }
    ),
    encoding="utf-8",
)
os.environ["JUPYTER_PATH"] = (
    str(kernel_root) + os.pathsep + os.environ.get("JUPYTER_PATH", "")
)
source = root / args.notebook
notebook = nbformat.read(source, as_version=4)
if args.smoke:
    notebook.cells[
        3
    ].source += "\nLABELS = {'CE': ['Polyp'], 'ENDO': ['polyps']}\nPER_CLASS = 1\nSIZE = 336 if globals().get('PATCH_SIZE', 16) == 14 else 512\nBATCH_SIZE = 1"
    for cell in notebook.cells:
        if cell.cell_type == "code" and cell.source.startswith("RUN_ROI ="):
            cell.source = cell.source.replace("RUN_ROI = False", "RUN_ROI = True", 1)
if args.in_process:
    import matplotlib

    matplotlib.use("Agg")
    previous_dir = Path.cwd()
    scope = {}
    try:
        os.chdir(source.parent)
        for i, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                exec(compile(cell.source, f"notebook cell {i}", "exec"), scope)
            cell.outputs = [
                nbformat.v4.new_output(
                    "stream", name="stdout", text=captured.getvalue()
                )
            ]
            cell.execution_count = i + 1
            print(f"Cell {i} passed", flush=True)
        if scope["features"] is None:
            raise RuntimeError("No pretrained model evaluated")
        print("Figures:", scope["OUTPUT"] / "figures", flush=True)
    finally:
        os.chdir(previous_dir)
else:
    NotebookClient(
        notebook,
        timeout=180,
        kernel_name="src2-validation",
        resources={"metadata": {"path": str(source.parent)}},
    ).execute()
nbformat.validate(notebook)
destination = (
    root / args.output
    if args.output
    else root / "outputs/smoke/gastronet/notebook.ipynb"
    if args.smoke
    else source
)
destination.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(notebook, destination)
print("Executed all cells with real weights:", destination)
