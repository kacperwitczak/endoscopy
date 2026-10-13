"""Build and statically validate GastroNet notebooks without loading model weights."""

from pathlib import Path

import nbformat

from src.utils.config import PROJECT_ROOT


def validate_cells(notebook):
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"notebook cell {index}", "exec")
    return notebook


def build_notebook(output, overwrite=False):
    output = Path(output).resolve()
    if not output.is_relative_to(PROJECT_ROOT.resolve()):
        raise ValueError("Notebook output must stay inside SRC2")
    if output.exists() and not overwrite:
        raise FileExistsError(
            "Notebook already exists. Use --output for a new file or --overwrite explicitly."
        )
    notebook = validate_cells(
        nbformat.read(Path(__file__).parent / "templates/gastronet.ipynb", as_version=4)
    )
    notebook.metadata.update(
        kernelspec={
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        language_info={"name": "python", "version": "3.12"},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output)
    return output
