# NAT-HTR

A handwriting recognition model for single text lines. It keeps the image encoder from [TrOCR](https://huggingface.co/microsoft/trocr-base-handwritten) and replaces the decoder, which writes one token at a time, with CTC heads that read the whole line in one pass.

I built it for a deep learning course to find out what this trade costs in accuracy and saves in time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/comparison-dark.png">
  <img src="results/comparison-light.png" alt="Character error rate: NAT-HTR 6.44%, TrOCR 4.72%. Time per image on a T4: NAT-HTR 61.0 ms, TrOCR 90.8 ms with its decoder cache on and 175.3 ms with it off.">
</picture>

## Results

### Accuracy

IAM test set, 2,915 lines, greedy decoding:

| Model | Character error rate | Word error rate |
| --- | ---: | ---: |
| TrOCR base, handwritten | 4.72% | 11.63% |
| **NAT-HTR V3.1** | **6.44%** | **22.06%** |
| ViT + one CTC head | 13.73% | 42.49% |

NAT-HTR makes more mistakes than TrOCR, especially at word level.

### Speed

Tesla T4, 200 test images in batches of 4:

| Model | Time per image | Compared with NAT-HTR |
| --- | ---: | ---: |
| **NAT-HTR V3.1** | **61.0 ms** | |
| TrOCR, decoder cache on | 90.8 ms | about 1.5 times slower |
| TrOCR, decoder cache off | 175.3 ms | about 2.9 times slower |

The cache lets TrOCR reuse its work on earlier tokens instead of repeating it. It does not change the text. TrOCR's published settings leave it off, so **1.5 times is the fair comparison**.

This was one run, with untrained NAT-HTR weights, which need the same computation as trained ones. The ratio will differ on other GPUs. You can [repeat it on Colab](https://colab.research.google.com/github/amirbeigi-dev/NAT-HTR/blob/main/notebooks/benchmark.ipynb).

The accuracy figures come from the [original notebooks](notebooks/) and are in [`results/reported.json`](results/reported.json). The speed run is in [`results/speed_t4.json`](results/speed_t4.json). The original notebooks also timed both models on an NVIDIA L4, with TrOCR's cache off: 16.4 and 63.0 ms.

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

Training downloads the [IAM line dataset](https://huggingface.co/datasets/Teklia/IAM-line) and the TrOCR weights from Hugging Face. The trained weights, `nat-htr-v3.1.pt` (185 MB), are on the [releases page](https://github.com/amirbeigi-dev/NAT-HTR/releases).

## App

![The app reading a sample line. NAT-HTR misreads "leaves" as "leavers" and marks the extra letter as uncertain; TrOCR reads the line correctly.](docs/app.webp)

Download `nat-htr-v3.1.pt` from the [releases page](https://github.com/amirbeigi-dev/NAT-HTR/releases), then:

```bash
pip install -e ".[app]"
python -m nathtr.app nat-htr-v3.1.pt --compare
```

This opens a page on your own computer. Open an image, paste one, or write a line by hand. The page shows each letter below the ink, how sure the model is, and what else it considered. With `--compare` it also runs TrOCR, times both, and replays them in slow motion. Images stay in memory and are not saved.

The model was trained on tightly cut lines, so the app first cuts the empty margins and stretches the contrast. On 80 validation lines with margins added, this brought character errors from 6.1% down to 4.3%. On lines that were already cut, errors were 4.6% with this step and 4.3% without it.

These weights are the checkpoint with the lowest validation error, stored in half precision. They get 6.41% of characters and 21.9% of words wrong on the IAM test set ([`results/release_weights.json`](results/release_weights.json)). The table above comes from another checkpoint of the same run (6.44%).

The sample lines on the page are set in handwriting fonts, not written by hand. Letter positions come from the CTC output, so they are close to the ink but not exact.

### Examples

These are screenshots of the app running with the released weights and TrOCR on a CPU. They show four of the six colour themes. The writing is set in handwriting fonts.

| Read correctly | Two mistakes |
| --- | --- |
| ![The app reads "Results from the second trial were better." correctly.](docs/app-notes.webp) | ![The app reads "I found your letter" as "A found yourletter" and marks the A as uncertain.](docs/app-letter.webp) |
| Both models read the line correctly. | NAT-HTR reads "I" as "A", with 62% certainty and "I" as its second choice. It also misses the space in "your letter". TrOCR gets both right. |

| One mistake | One line chosen from a page |
| --- | --- |
| ![The app reads the comma after "twice" as the letter n.](docs/app-garden.webp) | ![The app reads the time 18:45 as 18,45 in a line cut from a letter.](docs/app-page.webp) |
| NAT-HTR reads the comma as "n" with 90% certainty, so a high figure does not always mean a correct letter. TrOCR reads the comma but misses the full stop. | The line was marked with a box on a picture of a whole letter. Both models misread the colon in "18:45". |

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

The code is under the [MIT License](LICENSE). The trained weights are not: they build on TrOCR (MIT, Microsoft) and were trained on IAM, which is for non-commercial research only. See [THIRD_PARTY.md](THIRD_PARTY.md).
