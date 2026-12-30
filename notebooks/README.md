# Notebooks

[`benchmark.ipynb`](benchmark.ipynb) times NAT-HTR and TrOCR on Colab.

The other two are the original Colab notebooks that trained the models and produced the reported numbers, with their outputs removed. The recorded numbers are in [`results/reported.json`](../results/reported.json).

`src/nathtr` is a cleaned-up version of the same code. It leaves out the span selector from `nat_htr_v3_1.ipynb`, which changed test CER by less than 0.01 points.
