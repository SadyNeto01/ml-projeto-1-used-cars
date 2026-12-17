"""Converte um .py com celulas '# %%' em .ipynb (sem dependencias). Uso: python py2nb.py Proj1_1_GX"""
import json, re, sys

def convert(name):
    src = open(f"{name}.py", encoding="utf-8").read()
    src = re.sub(r'^""".*?"""\n', "", src, count=1, flags=re.S)   # docstring inicial
    cells = []
    for block in re.split(r"(?m)^(?=# %%)", src):
        if not block.strip():
            continue
        head, _, body = block.partition("\n")
        if head.startswith("# %% [markdown]"):
            text = "\n".join(re.sub(r"^# ?", "", l) for l in body.strip("\n").split("\n"))
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text})
        else:
            title = head[4:].strip()
            code = (f"# {title}\n" if title else "") + body.strip("\n")
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": code})
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}
    json.dump(nb, open(f"{name}.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(name, len(cells), "celulas")

for n in sys.argv[1:]:
    convert(n)
