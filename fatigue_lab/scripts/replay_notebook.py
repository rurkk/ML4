"""Execute the report in place with this Python environment."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
path = root / 'RGB_Fatigue_Lab.ipynb'
notebook = nbformat.read(path, as_version=4)
NotebookClient(
    notebook, kernel_name='python3', timeout=1800,
    resources={'metadata': {'path': str(root)}},
).execute()
nbformat.write(notebook, path)
