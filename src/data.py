import random

from fastai.vision.all import (
    CategoryBlock, DataBlock, ImageBlock, RandomSplitter, Resize,
    get_image_files, parent_label,
)

from src.config import (
    BATCH_SIZE, DATA_DIR, IMG_SIZE, NUM_WORKERS, SEED, VALID_PCT,
)


def get_dls(limit=None, bs=BATCH_SIZE):
    """limit: 개발용으로 이미지 N장만 쓸 때. 같은 limit이면 항상 같은 장들이 뽑혀요."""
    files = sorted(get_image_files(DATA_DIR))
    if limit:
        files = random.Random(SEED).sample(files, limit)
    dblock = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_y=parent_label,                       # 폴더 이름이 라벨
        splitter=RandomSplitter(VALID_PCT, seed=SEED),
        item_tfms=Resize(IMG_SIZE),
    )
    return dblock.dataloaders(files, bs=bs, num_workers=NUM_WORKERS)


if __name__ == "__main__":
    dls = get_dls(limit=500)
    print("classes:", dls.vocab)
    print("train:", len(dls.train_ds), "valid:", len(dls.valid_ds))
    xb, yb = dls.one_batch()
    print("batch:", xb.shape, yb[:8])