# NAT-HTR

A handwriting recognition model for single text lines. It keeps the image encoder from [TrOCR](https://huggingface.co/microsoft/trocr-base-handwritten) and replaces the decoder, which writes one token at a time, with CTC heads that read the whole line in one pass.

I built it for a deep learning course to find out what this trade costs in accuracy and saves in time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/comparison-dark.png">
  <img src="results/comparison-light.png" alt="NAT-HTR: 6.44% character error rate, 16.4 ms per image. TrOCR with its decoder cache off: 4.72%, 63.0 ms.">
</picture>

## Results

IAM test set, 2,915 lines, greedy decoding:

| Model | Character error rate | Word error rate | Time per image |
| --- | ---: | ---: | ---: |
| TrOCR base, handwritten (cache off) | 4.72% | 11.63% | 63.0 ms |
| **NAT-HTR V3.1** | **6.44%** | **22.06%** | **16.4 ms** |
| ViT + one CTC head | 13.73% | 42.49% | not measured the same way |

NAT-HTR makes more mistakes than TrOCR, especially at word level.

**The two times are not a fair speed comparison yet.** They were measured on an NVIDIA L4 over 200 images in batches of 4, with TrOCR's published settings. Those settings turn its decoder cache off, so it repeats work for every token. With the cache on, the gap will be smaller. `python -m nathtr.benchmark` times both settings; it has not been run on a GPU yet. You can [run it on Colab](https://colab.research.google.com/github/amirbeigi-dev/NAT-HTR/blob/main/notebooks/benchmark.ipynb).

The numbers come from the [original notebooks](notebooks/); all of them are in [`results/reported.json`](results/reported.json).

## How it works

```mermaid
flowchart LR
    I[Line image] --> E[TrOCR encoder]
    I --> L[Small CNN for stroke detail]
    E --> G[Gated sum]
    L --> G
    G --> R[Three row bands per column]
    R --> W[3 width blocks]
    W --> T[2 transformer layers]
    W -.-> Q[q1, q2, q3 exits]
    T --> F[Final CTC exit]
```

- **Row bands.** CTC needs a left-to-right sequence, but the encoder returns a grid. Averaging each column would lose the difference between, say, a dot and a descender. The model pools each column into a top, middle and bottom band instead.
- **Several exits.** CTC heads sit at different depths. They guide training and show how accuracy grows with depth: q1 15.2%, q2 7.1%, q3 6.5%, final 6.4% character error rate on the test set.
- **Six training stages.** Two of them train only side heads while the rest of the model is frozen. A stage's checkpoint is kept only if validation accuracy does not drop.

## Run it

Python 3.10 or newer. Training needs a GPU.

```bash
pip install -e ".[dev]"
pytest

python -m nathtr.train --output runs/nat_htr
python -m nathtr.evaluate runs/nat_htr/highres.pt --split test
python -m nathtr.benchmark                 # speed only, works without a trained checkpoint
python -m nathtr.predict runs/nat_htr/highres.pt line.png
```

Training downloads the [IAM line dataset](https://huggingface.co/datasets/Teklia/IAM-line) and the TrOCR weights from Hugging Face. Trained NAT-HTR weights are not included yet.

## Limitations

- The TrOCR encoder had already been fine-tuned on IAM before this project, so the results do not show how the model would do on other handwriting.
- Character error rate was 4.4% on validation and 6.4% on test. The test figure is the one to use.
- The one-head baseline reads the image patches row by row, which suits CTC poorly. It is a low bar, not a strong competitor.
- The confidence-based correction branch did not help. The best correction strength on validation was zero.
- Even choosing the best exit for each line with the correct answer in hand gives 6.09% on test, so a better way to choose between exits could gain little.
- The tests check the code on tiny models. The training run has not been repeated with the cleaned-up package.

## Data

The IAM Handwriting Database is by U.-V. Marti and H. Bunke (*The IAM-database: an English sentence database for offline handwriting recognition*, IJDAR, 2002). It is not included here. Check its [terms of use](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database) before you use it.

## License

The code is under the [MIT License](LICENSE). The IAM data and the TrOCR weights have their own terms.
