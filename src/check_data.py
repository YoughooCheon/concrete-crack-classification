from PIL import Image
from src.config import DATA_DIR


def main():
    for cls in ["Positive", "Negative"]:
        files = sorted((DATA_DIR / cls).glob("*.jpg"))
        if not files:
            print(f"{cls}: no images found in {DATA_DIR / cls}")
            continue
        sizes, bad = set(), []
        for f in files:
            try:
                with Image.open(f) as im:
                    sizes.add(im.size)
                    im.verify()
            except Exception:
                bad.append(f.name)
        print(f"{cls}: {len(files)} images, sizes={sizes}, corrupted={len(bad)}")


if __name__ == "__main__":
    main()