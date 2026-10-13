import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from .preprocessing import PreprocessConfig, load_rgb, preprocess


def representatives(records, seed=42):
    classes = defaultdict(list)
    for record in records:
        if not record.get("error"):
            classes[(record["domain"], record["label"])].append(record)
    rng = random.Random(seed)
    return [
        rng.choice(sorted(rows, key=lambda r: r["path"]))
        for _, rows in sorted(classes.items())
    ]


def generate_grids(records, output, config, seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selected = representatives(records, seed)
    provenance = []
    display = PreprocessConfig(size=192)
    for domain in sorted({r["domain"] for r in selected}):
        rows = [r for r in selected if r["domain"] == domain]
        grid = Image.new("RGB", (4 * 220, ((len(rows) + 3) // 4) * 240), "white")
        draw = ImageDraw.Draw(grid)
        for i, record in enumerate(rows):
            original = load_rgb(record["path"])
            tile, _ = preprocess(original, display)
            x, y = (i % 4) * 220, (i // 4) * 240
            grid.paste(tile, (x + 10, y + 32))
            draw.text((x + 5, y + 5), record["label"][:32], fill="black")
            provenance.append(
                {"grid": f"{domain}_classes.jpg", "index": i, "path": record["path"]}
            )
        grid.save(output / f"{domain}_classes.jpg", quality=95)
        # Separate pages avoid unmanageably tall image previews.
        for start in range(0, len(rows), 6):
            page = rows[start : start + 6]
            side = config.size
            grid = Image.new("RGB", (side * 3, (side + 35) * len(page)), "white")
            draw = ImageDraw.Draw(grid)
            for i, record in enumerate(page):
                original = load_rgb(record["path"])
                views = [
                    preprocess(original, PreprocessConfig(size=side))[0],
                    preprocess(original, config)[0],
                    preprocess(
                        original,
                        config,
                        training=True,
                        rng=random.Random(seed + start + i),
                    )[0],
                ]
                for col, (label, view) in enumerate(
                    zip(("original (fit)", "processed", "augmented"), views)
                ):
                    x, y = side * col, (side + 35) * i
                    draw.text(
                        (x + 3, y + 3),
                        f"{domain} {label} / {record['label']}"[:45],
                        fill="black",
                    )
                    grid.paste(view, (x, y + 35))
            grid.save(output / f"{domain}_pipeline_{start // 6:02d}.jpg", quality=95)
    return provenance
