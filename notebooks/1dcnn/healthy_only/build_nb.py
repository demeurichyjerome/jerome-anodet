"""Builds the 1D-CNN Colab notebook step by step. Step files cells_step*.py are appended in order."""
import os
import sys

import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

HERE = os.path.dirname(os.path.abspath(__file__))
for _f in sorted(f for f in os.listdir(HERE) if f.startswith("cells_step") and f.endswith(".py")):
    exec(open(os.path.join(HERE, _f)).read())

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "colab": {"provenance": []},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1], len(cells), "cells")
