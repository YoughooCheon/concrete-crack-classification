import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import RESULTS_DIR
from src.data import get_dls
from src.model import get_learner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    learn = get_learner(get_dls(limit=args.limit))
    lrs = learn.lr_find()
    out = RESULTS_DIR / "lr_find.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print("suggested lr (valley):", lrs.valley)
    print("saved", out)


if __name__ == "__main__":
    main()