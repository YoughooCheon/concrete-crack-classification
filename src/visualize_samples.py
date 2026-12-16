import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src.config import DATA_DIR, RESULTS_DIR, SEED


def main(n=6):
    rng = random.Random(SEED)
    fig, axes = plt.subplots(2, n, figsize=(2.5 * n, 5.5))
    for row, cls in enumerate(["Positive", "Negative"]):
        files = sorted((DATA_DIR / cls).glob("*.jpg"))
        for ax, f in zip(axes[row], rng.sample(files, n)):
            ax.imshow(Image.open(f).convert("RGB"))
            ax.set_title(f"{cls}\n{f.name}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    out = RESULTS_DIR / "samples.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()