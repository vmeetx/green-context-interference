"""Shared look of the figures."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
plt.style.use(HERE / "paper.mplstyle")

COLOR = [("#0072B2", "o"), ("#D55E00", "s"), ("#009E73", "^"), ("#CC79A7", "D")]   # colour and marker of each session


def save(fig, name):
    folder = HERE / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / (name + ".pdf"), metadata={"CreationDate": None})
    print("wrote", folder / (name + ".pdf"))
