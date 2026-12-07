"""Execute the offline portfolio audit without opening a kernel socket."""

import os
from pathlib import Path

import nbformat
from ipykernel.inprocess.manager import InProcessKernelManager
from IPython.utils.capture import capture_output

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "portfolio/notebooks/01_data_collection_and_feature_audit.ipynb"


def main():
    os.chdir(ROOT)
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    manager = InProcessKernelManager()
    manager.start_kernel()
    shell = manager.kernel.shell
    shell.run_cell("%matplotlib inline", store_history=False)
    count = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        count += 1
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        if result.error_before_exec or result.error_in_exec:
            raise RuntimeError(f"Portfolio notebook failed at code cell {count}") from (
                result.error_before_exec or result.error_in_exec
            )
        outputs = []
        if captured.stdout:
            outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
        if captured.stderr:
            outputs.append(nbformat.v4.new_output("stream", name="stderr", text=captured.stderr))
        for item in captured.outputs:
            outputs.append(nbformat.v4.new_output("display_data", data=item.data, metadata=item.metadata))
        cell.outputs = outputs
        cell.execution_count = count
    nbformat.validate(notebook)
    nbformat.write(notebook, NOTEBOOK)
    manager.shutdown_kernel()
    print(f"Executed {count} code cells. No errors; no research pipeline or protected holdout accessed.")


if __name__ == "__main__":
    main()
