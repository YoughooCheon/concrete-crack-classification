import random

from src.config import EXTERNAL_DIR, SEED

IMG_EXT = {".jpg", ".jpeg", ".png"}

POS_NAMES = {"positive", "cracked"}
NEG_NAMES = {"negative", "non-cracked", "noncracked", "uncracked"}


def ext_label(path):
    folder = path.parent.name.lower()
    if folder in POS_NAMES or (len(folder) == 2 and folder[0] == "c"):
        return "Positive"
    if folder in NEG_NAMES or (len(folder) == 2 and folder[0] == "u"):
        return "Negative"
    return None


def get_external_files(max_per_class=500, seed=SEED):
    """Pick a class-balanced sample of at most max_per_class images per class."""
    files = [p for p in EXTERNAL_DIR.rglob("*") if p.suffix.lower() in IMG_EXT]
    by_cls = {"Positive": [], "Negative": []}
    for p in sorted(files):
        lab = ext_label(p)
        if lab:
            by_cls[lab].append(p)

    n = min(len(by_cls["Positive"]), len(by_cls["Negative"]), max_per_class)
    if n == 0:
        raise SystemExit(
            f"No usable images in {EXTERNAL_DIR} "
            "(need Positive/Negative or Cracked/Non-cracked folders)"
        )

    rng = random.Random(seed)
    chosen = rng.sample(by_cls["Positive"], n) + rng.sample(by_cls["Negative"], n)
    found = {k: len(v) for k, v in by_cls.items()}
    return chosen, n, found


if __name__ == "__main__":
    files, n, found = get_external_files()
    print("found:", found, "-> using", n, "per class")