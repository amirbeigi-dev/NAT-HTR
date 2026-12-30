"""Draw the test error and speed comparison from reported.json, in a light and a dark version."""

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
    ours, trocr = data["nat_htr_v3_1"], data["trocr_base_handwritten"]
    panels = [
        ("Character error rate (%)", [ours["test"]["final"]["cer"] * 100, trocr["test"]["cer"] * 100], "{:.2f}"),
        ("Time per image (ms)", [ours["speed"]["ms_per_image"], trocr["speed"]["ms_per_image"]], "{:.1f}"),
    ]
    for theme, (surface, ink, quiet, accent) in THEMES.items():
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.3), facecolor=surface)
        for ax, (title, values, form) in zip(axes, panels):
            ax.set_facecolor(surface)
            ax.barh([1, 0], values, height=0.5, color=[accent, quiet])
            for y, value in zip([1, 0], values):
                ax.text(value + max(values) * 0.02, y, form.format(value), va="center", color=ink, fontsize=12)
            ax.set_yticks([1, 0], ["NAT-HTR", "TrOCR" if "error" in title else "TrOCR, cache off"], color=ink, fontsize=12)
            ax.set_title(title, loc="left", color=ink, fontsize=13)
            ax.set_xlim(0, max(values) * 1.15)
            ax.set_xticks([])
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
        fig.tight_layout(w_pad=4)
        fig.savefig(HERE / f"comparison-{theme}.png", dpi=160, facecolor=surface)


if __name__ == "__main__":
    main()
