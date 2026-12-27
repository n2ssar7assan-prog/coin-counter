"""Generate the test photographs used to test and evaluate the system.

The images are synthesised, not scraped from the internet: every coin is a
shaded disc with a rim, an embossed inner ring and a cast shadow, drawn on a
procedural surface (paper, wood, fabric, desk mat) under one of several
lighting conditions.  That makes the ground truth exact - the generator knows
how many coins it drew and where - while the images are still real PNG files
with real shading, noise and occlusion.

Run:
    python generate_test_images.py
It writes test_images/*.png, test_images/test_images_ground_truth.txt,
test_images/test_images_ground_truth.json and four demo photos in
input_images/.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 720, 540

SILVER = (148, 152, 156)
GOLD = (90, 136, 178)
BRONZE = (78, 112, 158)
COIN_COLOURS = [SILVER, GOLD, BRONZE]


# --------------------------------------------------------------------------
# background surfaces
# --------------------------------------------------------------------------

def make_background(kind, rng):
    """Return a float32 BGR surface."""
    if kind == "paper":
        base = np.full((HEIGHT, WIDTH, 3), 224.0, dtype=np.float32)
        texture = rng.normal(0, 3.0, (HEIGHT, WIDTH, 1))
        base += texture
        for _ in range(220):  # paper fibres
            x, y = rng.integers(0, WIDTH), rng.integers(0, HEIGHT)
            cv2.line(base, (x, y), (x + int(rng.integers(-14, 14)), y + int(rng.integers(-3, 3))),
                     (float(rng.normal(200, 8)),) * 3, 1)
    elif kind == "wood":
        base = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
        base[:] = (44, 66, 96)
        grain = np.sin(np.linspace(0, 22, HEIGHT))[:, None] * 6
        base += grain[:, :, None]
        for _ in range(70):
            y = int(rng.integers(0, HEIGHT))
            cv2.line(base, (0, y), (WIDTH, y + int(rng.integers(-6, 6))),
                     (float(34 + rng.normal(0, 5)), float(52 + rng.normal(0, 5)),
                      float(76 + rng.normal(0, 6))), int(rng.integers(1, 3)))
    elif kind == "fabric":
        base = np.full((HEIGHT, WIDTH, 3), 56.0, dtype=np.float32)
        weave = (np.sin(np.arange(WIDTH) * 1.6)[None, :] * 7
                 + np.sin(np.arange(HEIGHT) * 1.6)[:, None] * 7)
        base += weave[:, :, None]
        base += rng.normal(0, 5.0, (HEIGHT, WIDTH, 3))
    elif kind == "mat":
        base = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
        base[:] = (42, 44, 48)
        base += rng.normal(0, 2.5, (HEIGHT, WIDTH, 3))
    elif kind == "oak":
        base = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
        base[:] = (104, 122, 146)
        grain = np.sin(np.linspace(0, 17, HEIGHT))[:, None] * 5
        base += grain[:, :, None]
        for _ in range(90):
            y = int(rng.integers(0, HEIGHT))
            cv2.line(base, (0, y), (WIDTH, y + int(rng.integers(-4, 4))),
                     (float(94 + rng.normal(0, 4)), float(112 + rng.normal(0, 4)),
                      float(136 + rng.normal(0, 5))), int(rng.integers(1, 3)))
    elif kind == "tile":
        base = np.full((HEIGHT, WIDTH, 3), 72.0, dtype=np.float32)
        for x in range(0, WIDTH, 60):
            cv2.line(base, (x, 0), (x, HEIGHT), (62, 62, 62), 1)
        for y in range(0, HEIGHT, 60):
            cv2.line(base, (0, y), (WIDTH, y), (62, 62, 62), 1)
        base += rng.normal(0, 3.0, (HEIGHT, WIDTH, 3))
    else:
        raise ValueError(f"Unknown background {kind}")
    return base


def apply_lighting(image, kind, rng, noise_sigma=3.2):
    """Multiply the surface by a lighting field and add camera noise."""
    height, width = image.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn, yn = xx / width, yy / height

    if kind == "uniform":
        field = np.full((height, width), 1.02, dtype=np.float32)
        direction = (-0.45, -0.55)
    elif kind == "gradient":
        field = (1.32 - 0.62 * xn).astype(np.float32)
        direction = (-0.75, -0.35)
    elif kind == "spot":
        distance = np.sqrt((xn - 0.45) ** 2 + (yn - 0.42) ** 2)
        field = np.clip(1.45 - 1.55 * distance, 0.25, 1.45).astype(np.float32)
        direction = (-0.35, -0.65)
    elif kind == "dim":
        field = np.full((height, width), 0.48, dtype=np.float32)
        field *= (0.85 + 0.35 * (1.0 - yn)).astype(np.float32)
        direction = (0.25, -0.6)
    elif kind == "harsh":
        field = (1.55 - 1.05 * np.clip(xn * 0.7 + yn * 0.5, 0, 1)).astype(np.float32)
        direction = (-0.85, -0.3)
    else:
        raise ValueError(f"Unknown lighting {kind}")

    image = image * field[:, :, None]
    noise = rng.normal(0, noise_sigma, image.shape).astype(np.float32)
    image = image + noise
    return image, direction


# --------------------------------------------------------------------------
# coin rendering
# --------------------------------------------------------------------------

def draw_coin(image, centre, radius, colour, light_direction, rng, specular_strength=0.14):
    """Render one shaded coin with a rim, an inner ring and a cast shadow."""
    cx, cy = int(centre[0]), int(centre[1])
    radius = int(radius)
    pad = int(radius * 1.35) + 12
    y0, y1 = max(0, cy - pad), min(image.shape[0], cy + pad)
    x0, x1 = max(0, cx - pad), min(image.shape[1], cx + pad)
    if y1 <= y0 or x1 <= x0:
        return image

    patch = image[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    distance = np.sqrt(dx ** 2 + dy ** 2) + 1e-6

    # cast shadow, offset away from the light
    shadow_dx = int(-light_direction[0] * radius * 0.28) + 3
    shadow_dy = int(-light_direction[1] * radius * 0.28) + 5
    shadow_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    cv2.circle(shadow_mask, (cx - x0 + shadow_dx, cy - y0 + shadow_dy),
               int(radius * 1.04), 1.0, -1)
    shadow_mask = cv2.GaussianBlur(shadow_mask, (0, 0), radius * 0.22)
    patch *= (1.0 - 0.42 * shadow_mask[:, :, None])

    # sphere shading
    inside = distance <= radius
    nz = np.sqrt(np.clip(1.0 - (distance / radius) ** 2, 0.0, 1.0))
    light = np.array([light_direction[0], light_direction[1], 0.85], dtype=np.float32)
    light /= np.linalg.norm(light)
    lambert = (dx / radius) * light[0] + (dy / radius) * light[1] + nz * light[2]
    lambert = np.clip(lambert, 0.0, 1.0)

    shade = 0.50 + 0.58 * lambert
    # dark rim, bright specular arc on the lit side
    rim = (distance > radius * 0.86) & (distance <= radius)
    shade = np.where(rim, shade * 0.80, shade)
    specular = np.exp(-(((dx / radius) + light[0] * 0.55) ** 2
                        + ((dy / radius) + light[1] * 0.55) ** 2) / 0.045)
    shade = shade + specular_strength * specular

    coin = np.stack([colour[0] * shade, colour[1] * shade, colour[2] * shade], axis=-1)

    # engraved details: an inner ring and a few radial marks
    engraved = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    cv2.circle(engraved, (cx - x0, cy - y0), int(radius * 0.66), 1.0, 2)
    for angle in range(0, 360, 45):
        theta = np.radians(angle)
        start = (int(cx - x0 + np.cos(theta) * radius * 0.24),
                 int(cy - y0 + np.sin(theta) * radius * 0.24))
        end = (int(cx - x0 + np.cos(theta) * radius * 0.55),
               int(cy - y0 + np.sin(theta) * radius * 0.55))
        cv2.line(engraved, start, end, 1.0, 2)
    coin *= (1.0 - 0.16 * engraved)[:, :, None]

    # anti-aliased edge
    alpha = np.clip((radius + 1.0 - distance) / 1.6, 0.0, 1.0)
    alpha = np.where(inside | (alpha > 0), alpha, 0.0)
    patch[:] = patch * (1.0 - alpha[:, :, None]) + coin * alpha[:, :, None]
    return image


def compose(spec, seed):
    """Render one photograph from a spec dictionary."""
    rng = np.random.default_rng(seed)
    image = make_background(spec["background"], rng)
    image, direction = apply_lighting(image, spec["lighting"], rng, spec.get("noise", 3.2))

    coins = []
    for item in spec["coins"]:
        radius = item.get("radius") or int(rng.integers(spec["radius"][0], spec["radius"][1] + 1))
        colour = item.get("colour") or COIN_COLOURS[int(rng.integers(0, len(COIN_COLOURS)))]
        coins.append({"x": item["x"], "y": item["y"], "r": int(radius), "colour": colour})

    # painter's order: coins lower in the frame sit on top of higher ones
    for coin in sorted(coins, key=lambda c: c["y"]):
        image = draw_coin(image, (coin["x"], coin["y"]), coin["r"], coin["colour"],
                          direction, rng, spec.get("specular", 0.14))

    image = cv2.GaussianBlur(image, (0, 0), spec.get("blur", 0.7))
    image = np.clip(image, 0, 255).astype(np.uint8)

    # Optional mild perspective warp: a hand-held photo is rarely perfectly
    # overhead, so the coins become slightly elliptical.
    if spec.get("perspective"):
        strength = float(spec["perspective"]) * min(WIDTH, HEIGHT)
        source = np.float32([[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]])
        destination = np.float32([
            [rng.normal(0, strength * 0.35), rng.normal(0, strength * 0.35)],
            [WIDTH + rng.normal(0, strength * 0.35), rng.normal(0, strength * 0.35)],
            [WIDTH + rng.normal(0, strength * 0.35), HEIGHT + rng.normal(0, strength * 0.35)],
            [rng.normal(0, strength * 0.35), HEIGHT + rng.normal(0, strength * 0.35)],
        ])
        matrix = cv2.getPerspectiveTransform(source, destination)
        image = cv2.warpPerspective(image, matrix, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
        points = np.float32([[[c["x"], c["y"]] for c in coins]])
        moved = cv2.perspectiveTransform(points, matrix)[0]
        for coin, (x, y) in zip(coins, moved):
            coin["x"], coin["y"] = float(x), float(y)

    return image, coins


# --------------------------------------------------------------------------
# the fifteen test photographs
# --------------------------------------------------------------------------

def grid_positions(columns, rows, x0, y0, dx, dy):
    return [{"x": x0 + column * dx, "y": y0 + row * dy}
            for row in range(rows) for column in range(columns)]


def ring_positions(count, cx, cy, radius):
    return [{"x": cx + radius * np.cos(2 * np.pi * i / count),
             "y": cy + radius * np.sin(2 * np.pi * i / count)} for i in range(count)]


TEST_SPECS = [
    dict(name="test_01_single_coin", background="paper", lighting="uniform",
         radius=(40, 40), coins=[{"x": 360, "y": 270, "radius": 40}],
         note="One coin, even lighting, plain paper: the simplest case."),
    dict(name="test_02_two_separated", background="paper", lighting="gradient",
         radius=(34, 38), coins=[{"x": 250, "y": 250, "radius": 36},
                                 {"x": 480, "y": 300, "radius": 34}],
         note="Two separated coins on a left-to-right lighting gradient."),
    dict(name="test_03_grid_nine", background="mat", lighting="uniform",
         radius=(30, 30), coins=grid_positions(3, 3, 180, 150, 180, 130),
         note="Nine coins in a 3x3 grid on a dark desk mat: many well-separated objects."),
    dict(name="test_04_row_five", background="wood", lighting="gradient", perspective=0.05,
         radius=(28, 32), coins=grid_positions(5, 1, 110, 270, 125, 0),
         note="Five coins in a straight row on wood, uneven lighting, shot at a slight camera angle."),
    dict(name="test_05_scatter_seven", background="fabric", lighting="spot",
         radius=(26, 34), coins=[{"x": 180, "y": 160}, {"x": 330, "y": 210},
                                 {"x": 500, "y": 150}, {"x": 230, "y": 330},
                                 {"x": 420, "y": 340}, {"x": 590, "y": 300},
                                 {"x": 130, "y": 430}],
         note="Seven randomly scattered coins on fabric under a spotlight."),
    dict(name="test_06_touching_pair", background="paper", lighting="uniform",
         radius=(38, 38), coins=[{"x": 300, "y": 270, "radius": 38},
                                 {"x": 377, "y": 272, "radius": 38}],
         note="Two coins almost touching (about 1 px gap): the mask merges them into one blob."),
    dict(name="test_07_touching_row_six", background="tile", lighting="gradient",
         radius=(30, 30), coins=grid_positions(6, 1, 105, 260, 61, 0),
         note="Six coins in a tight row, each 1-3 px from its neighbour: one long merged blob."),
    dict(name="test_08_overlapping_pair", background="wood", lighting="harsh", specular=0.34,
         radius=(40, 40), coins=[{"x": 300, "y": 260, "radius": 40},
                                 {"x": 355, "y": 285, "radius": 40}],
         note="Two coins genuinely overlapping (about 20 px of a 40 px radius), polished metal under harsh side light."),
    dict(name="test_09_overlapping_chain", background="mat", lighting="dim",
         radius=(32, 34), coins=[{"x": 240, "y": 270, "radius": 34},
                                 {"x": 290, "y": 288, "radius": 33},
                                 {"x": 340, "y": 270, "radius": 32}],
         note="Three heavily overlapping coins in a chain on a dark mat, low light."),
    dict(name="test_10_cluster_twelve", background="fabric", lighting="spot",
         radius=(26, 30), coins=[{"x": 200, "y": 180}, {"x": 262, "y": 196},
                                 {"x": 324, "y": 182}, {"x": 196, "y": 246},
                                 {"x": 258, "y": 262}, {"x": 322, "y": 248},
                                 {"x": 388, "y": 232}, {"x": 452, "y": 210},
                                 {"x": 240, "y": 330}, {"x": 306, "y": 348},
                                 {"x": 420, "y": 320}, {"x": 520, "y": 280}],
         note="Twelve coins in a loose cluster on fabric, several pairs almost touching."),
    dict(name="test_11_grid_fifteen", background="paper", lighting="uniform",
         radius=(26, 26), coins=grid_positions(5, 3, 130, 130, 115, 140),
         note="Fifteen coins in a 5x3 grid: the largest count in the set."),
    dict(name="test_12_four_large", background="tile", lighting="gradient", perspective=0.06,
         radius=(46, 50), coins=grid_positions(2, 2, 220, 180, 280, 190),
         note="Four large coins on a tiled surface, strong brightness gradient, slight camera angle."),
    dict(name="test_13_six_dim", background="mat", lighting="dim", blur=1.9, noise=7.0,
         radius=(30, 34), coins=[{"x": 190, "y": 200}, {"x": 340, "y": 190},
                                 {"x": 490, "y": 210}, {"x": 250, "y": 350},
                                 {"x": 400, "y": 360}, {"x": 550, "y": 340}],
         note="Six coins in dim light on a dark mat: low contrast, soft focus, heavy sensor noise."),
    dict(name="test_14_spotlight_eight", background="wood", lighting="spot", perspective=0.05,
         radius=(28, 32), coins=ring_positions(8, 360, 280, 150),
         note="Eight coins in a ring under a narrow spotlight on wood, slight camera angle."),
    dict(name="test_15_mixed_ten", background="fabric", lighting="harsh",
         radius=(24, 40), coins=[{"x": 170, "y": 170}, {"x": 300, "y": 160},
                                 {"x": 430, "y": 175}, {"x": 560, "y": 165},
                                 {"x": 220, "y": 300}, {"x": 350, "y": 310},
                                 {"x": 470, "y": 295}, {"x": 590, "y": 320},
                                 {"x": 280, "y": 430}, {"x": 338, "y": 448}],
         note="Ten mixed-size coins, one overlapping pair, on fabric under harsh side light."),
]


STRESS_SPECS = [
    dict(name="stress_01_low_contrast", background="oak", lighting="uniform",
         radius=(32, 34), coins=[{"x": 240, "y": 240, "radius": 33, "colour": (78, 112, 158)},
                                 {"x": 420, "y": 250, "radius": 34, "colour": (78, 112, 158)},
                                 {"x": 330, "y": 370, "radius": 32, "colour": (78, 112, 158)}],
         note="Three bronze coins on light oak: the coin tone and the table tone nearly match."),
    dict(name="stress_02_frame_edge", background="paper", lighting="uniform",
         radius=(38, 38), coins=[{"x": 30, "y": 120, "radius": 38},
                                 {"x": 690, "y": 300, "radius": 38},
                                 {"x": 360, "y": 270, "radius": 38},
                                 {"x": 360, "y": 10, "radius": 38},
                                 {"x": 200, "y": 420, "radius": 38}],
         note="Five coins, three of them cut by the frame edge."),
    dict(name="stress_03_polished", background="mat", lighting="harsh", specular=0.46,
         radius=(36, 38), coins=[{"x": 220, "y": 260, "radius": 37},
                                 {"x": 380, "y": 250, "radius": 36},
                                 {"x": 540, "y": 270, "radius": 38}],
         note="Three polished coins under harsh side light: the specular highlight is brighter than the surface."),
    dict(name="stress_04_heavy_overlap", background="fabric", lighting="spot",
         radius=(40, 40), coins=[{"x": 260, "y": 280, "radius": 40},
                                 {"x": 300, "y": 300, "radius": 40},
                                 {"x": 340, "y": 320, "radius": 40},
                                 {"x": 380, "y": 340, "radius": 40}],
         note="Four coins in a 55 percent overlap chain: only slivers of three coins are visible."),
]

SAMPLE_SPECS = [
    dict(name="sample_01_five", background="paper", lighting="uniform",
         radius=(30, 34), coins=grid_positions(3, 2, 190, 190, 170, 170)[:5],
         note="Demo input: five coins on paper."),
    dict(name="sample_02_eight", background="wood", lighting="gradient",
         radius=(28, 32), coins=ring_positions(8, 360, 270, 140),
         note="Demo input: eight coins in a ring on wood."),
    dict(name="sample_03_touching", background="mat", lighting="dim",
         radius=(32, 32), coins=[{"x": 280, "y": 270, "radius": 32},
                                 {"x": 340, "y": 272, "radius": 32},
                                 {"x": 400, "y": 270, "radius": 32}],
         note="Demo input: three touching coins on a dark mat."),
    dict(name="sample_04_overlap", background="fabric", lighting="spot",
         radius=(38, 38), coins=[{"x": 320, "y": 260, "radius": 38},
                                 {"x": 380, "y": 290, "radius": 38}],
         note="Demo input: two overlapping coins on fabric."),
]


def main():
    root = Path(__file__).resolve().parent
    test_dir = root / "test_images"
    input_dir = root / "data" / "input_images"
    test_dir.mkdir(exist_ok=True)
    input_dir.mkdir(exist_ok=True)

    truth_lines = [
        "Coin Detection and Counting System - test set ground truth",
        "Each line: <file> | true number of coins | what the image tests",
        "",
    ]
    truth_json = {}
    for index, spec in enumerate(TEST_SPECS):
        image, coins = compose(spec, seed=1000 + index)
        path = test_dir / f"{spec['name']}.png"
        cv2.imwrite(str(path), image)
        count = len(coins)
        truth_lines.append(f"{path.name} | {count} | {spec['note']}")
        truth_json[path.name] = {
            "count": count,
            "coins": [{"x": float(c["x"]), "y": float(c["y"]), "radius": float(c["r"])}
                      for c in coins],
            "note": spec["note"],
        }

    (test_dir / "test_images_ground_truth.txt").write_text("\n".join(truth_lines) + "\n",
                                                           encoding="utf-8")
    (test_dir / "test_images_ground_truth.json").write_text(
        json.dumps(truth_json, indent=2), encoding="utf-8"
    )

    for index, spec in enumerate(SAMPLE_SPECS):
        image, _coins = compose(spec, seed=5000 + index)
        cv2.imwrite(str(input_dir / f"{spec['name']}.png"), image)

    stress_dir = root / "data" / "stress_images"
    stress_dir.mkdir(exist_ok=True)
    stress_lines = [
        "Stress set - deliberately hard cases, outside the graded 15-image set",
        "Each line: <file> | true number of coins | what makes it hard",
        "",
    ]
    stress_json = {}
    for index, spec in enumerate(STRESS_SPECS):
        image, coins = compose(spec, seed=9000 + index)
        path = stress_dir / f"{spec['name']}.png"
        cv2.imwrite(str(path), image)
        stress_lines.append(f"{path.name} | {len(coins)} | {spec['note']}")
        stress_json[path.name] = {
            "count": len(coins),
            "coins": [{"x": float(c["x"]), "y": float(c["y"]), "radius": float(c["r"])} for c in coins],
            "note": spec["note"],
        }
    (stress_dir / "stress_ground_truth.txt").write_text("\n".join(stress_lines) + "\n", encoding="utf-8")
    (stress_dir / "stress_ground_truth.json").write_text(json.dumps(stress_json, indent=2), encoding="utf-8")

    real_dir = root / "data" / "real_photo"
    real_dir.mkdir(exist_ok=True)
    try:
        from skimage import data as skimage_data

        real_image = skimage_data.coins()
        cv2.imwrite(str(real_dir / "coins_skimage.png"), real_image)
        (real_dir / "real_photo_ground_truth.json").write_text(json.dumps({
            "coins_skimage.png": {
                "count": 24,
                "coins": [],
                "note": ("The real coin photograph shipped with scikit-image and used in the "
                         "course notebooks (data.coins()). 24 coins, several of them touching. "
                         "No per-coin centre list is published with the image, so only the "
                         "count is scored."),
            }
        }, indent=2), encoding="utf-8")
        real_written = True
    except Exception as error:  # scikit-image missing at generation time
        print(f"Could not write the real-photo validation image: {error}")
        real_written = False

    total = sum(len(spec["coins"]) for spec in TEST_SPECS)
    print(f"Wrote {len(TEST_SPECS)} test images ({total} coins) to {test_dir}")
    print(f"Wrote {len(SAMPLE_SPECS)} demo images to {input_dir}")
    print(f"Wrote {len(STRESS_SPECS)} stress images to {stress_dir}")
    if real_written:
        print(f"Wrote the real coin photograph to {real_dir}")


if __name__ == "__main__":
    main()
