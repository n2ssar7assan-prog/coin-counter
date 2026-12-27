"""Drawing detections and building the before/after panels - Member 5.

Member 5 owns the result visualisation: numbered circles on every detected
coin, the side-by-side original/detected panel used by the GUI and the report,
the preprocessing stage panel, and the contact sheets.

Everything here is drawing only: it never changes a count.
"""

from __future__ import annotations

import cv2
import numpy as np

GREEN = (60, 200, 60)
RED = (60, 60, 230)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def draw_detections(image, detections, count=None, method_label=None):
    """Draw every detected coin as a numbered circle on a copy of the image."""
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    for index, detection in enumerate(detections, start=1):
        center = (int(round(detection.x)), int(round(detection.y)))
        radius = max(3, int(round(detection.radius)))
        cv2.circle(canvas, center, radius, GREEN, 2)
        cv2.circle(canvas, center, 2, RED, -1)
        cv2.putText(
            canvas, str(index), (center[0] - 6, center[1] - radius - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 3, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, str(index), (center[0] - 6, center[1] - radius - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, BLACK, 1, cv2.LINE_AA,
        )

    total = len(detections) if count is None else count
    label = f"Count: {total}"
    if method_label:
        label = f"{method_label}  |  {label}"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), BLACK, -1)
    cv2.putText(canvas, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    return canvas


def side_by_side(left, right, left_title="Original", right_title="Detected"):
    """Two images of the same height, separated by a thin gap, with titles."""
    left = _as_bgr(left)
    right = _as_bgr(right)
    height = max(left.shape[0], right.shape[0])
    left = _pad_to_height(left, height)
    right = _pad_to_height(right, height)
    gap = 8
    canvas = np.full((height + 34, left.shape[1] + right.shape[1] + gap, 3), 30, dtype=np.uint8)
    canvas[34:, :left.shape[1]] = left
    canvas[34:, left.shape[1] + gap:] = right
    cv2.putText(canvas, left_title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, right_title, (left.shape[1] + gap + 8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    return canvas


def stage_panel(stages, titles=None):
    """A labelled grid of the preprocessing stages, for the report."""
    order = ["gray", "flattened", "smoothed", "mask", "cleaned_mask"]
    order = [name for name in order if name in stages]
    default_titles = {
        "gray": "1. Grayscale",
        "flattened": "2. Illumination flattened",
        "smoothed": "3. Gaussian blur",
        "mask": "4. Otsu mask",
        "cleaned_mask": "5. Morphology + fill",
    }
    titles = titles or [default_titles.get(name, name) for name in order]
    tiles = []
    for name, title in zip(order, titles):
        image = _as_bgr(stages[name])
        image = _resize_width(image, 300)
        cv2.rectangle(image, (0, 0), (image.shape[1], 24), BLACK, -1)
        cv2.putText(image, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
        tiles.append(image)
    return _grid(tiles, columns=len(tiles), pad=6, background=20)


def comparison_grid(entries, columns=5, tile_width=260):
    """A grid of (image, caption) pairs - the contact sheet in the README."""
    tiles = []
    for image, caption in entries:
        tile = _resize_width(_as_bgr(image), tile_width)
        cv2.rectangle(tile, (0, tile.shape[0] - 26), (tile.shape[1], tile.shape[0]), BLACK, -1)
        cv2.putText(tile, caption, (6, tile.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
        tiles.append(tile)
    return _grid(tiles, columns=columns, pad=6, background=20)


def _grid(tiles, columns, pad=6, background=20):
    if not tiles:
        return np.full((10, 10, 3), background, dtype=np.uint8)
    rows = int(np.ceil(len(tiles) / columns))
    tile_height = max(tile.shape[0] for tile in tiles)
    tile_width = max(tile.shape[1] for tile in tiles)
    canvas = np.full(
        (rows * (tile_height + pad) + pad, columns * (tile_width + pad) + pad, 3),
        background, dtype=np.uint8,
    )
    for index, tile in enumerate(tiles):
        row, column = divmod(index, columns)
        y = pad + row * (tile_height + pad)
        x = pad + column * (tile_width + pad)
        canvas[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
    return canvas


def _as_bgr(image):
    if image is None:
        return np.zeros((10, 10, 3), dtype=np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _pad_to_height(image, height):
    if image.shape[0] == height:
        return image
    pad = height - image.shape[0]
    return cv2.copyMakeBorder(image, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))


def _resize_width(image, width):
    if image.shape[1] == width:
        return image
    scale = width / image.shape[1]
    return cv2.resize(image, (width, max(1, int(round(image.shape[0] * scale)))),
                      interpolation=cv2.INTER_AREA)


def save(path, image):
    """Write an image to disk and return the path."""
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise IOError(f"Could not write image to {path}")
    return str(path)
