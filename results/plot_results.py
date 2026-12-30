"""Draw the test error and speed comparison from the JSON files here, in a light and a dark version."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
THEMES = {
    "light": ("#ffffff", "#191919", "#c2c2c2", "#257de0"),
    "dark": ("#191919", "#efefef", "#6b6b6b", "#338ced"),
}


def main():
    data = json.loads((HERE / "reported.json").read_text())
    speed = json.loads((HERE / "speed_t4.json").read_text())["ms_per_image"]
    cer = {"NAT-HTR": data["nat_htr_v3_1"]["test"]["final"]["cer"], "TrOCR": data["trocr_base_handwritten"]["test"]["cer"]}
    panels = [
        ("Character error rate (%)", {name: value * 100 for name, value in cer.items()}, "{:.2f}"),
        (
            "Time per image on a T4 (ms)",
            {
                "NAT-HTR": speed["nat_htr"],
                "TrOCR, cache on": speed["trocr_cache_on"],
                "TrOCR, cache off": speed["trocr_cache_off"],
            },
            "{:.1f}",
        ),
    ]
    for theme, (surface, ink, quiet, accent) in THEMES.items():
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), facecolor=surface)
        for ax, (title, bars, form) in zip(axes, panels):
            rows, values = range(len(bars)), list(bars.values())
            ax.set_facecolor(surface)
            ax.barh(rows, values, height=0.55, color=[accent] + [quiet] * (len(bars) - 1))
            for y, value in zip(rows, values):
                ax.text(value + max(values) * 0.02, y, form.format(value), va="center", color=ink, fontsize=12)
            ax.set_yticks(rows, bars, color=ink, fontsize=12)
            ax.set_ylim(2.5, -0.5)  # same bar thickness in both panels, first bar on top
            ax.set_title(title, loc="left", color=ink, fontsize=13)
            ax.set_xlim(0, max(values) * 1.15)
            ax.set_xticks([])
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
        fig.tight_layout(w_pad=4)
        fig.savefig(HERE / f"comparison-{theme}.png", dpi=160, facecolor=surface)


if __name__ == "__main__":
    main()
