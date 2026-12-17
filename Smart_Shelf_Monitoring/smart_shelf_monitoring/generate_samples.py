"""Generate synthetic shelf images (full / partially empty) so the project
runs without needing a real dataset."""
import os
import random
import cv2
import numpy as np

ROWS, COLS = 3, 6
W, H = 900, 600
COLORS = [(40, 40, 220), (40, 180, 40), (220, 120, 20), (30, 200, 230),
          (200, 40, 160), (230, 200, 40), (20, 120, 240)]  # BGR, saturated


def make_shelf(empty_prob, seed, path):
    rnd = random.Random(seed)
    img = np.full((H, W, 3), 215, np.uint8)            # light grey wall
    row_h = H // ROWS
    col_w = W // COLS
    for r in range(ROWS):
        y_board = (r + 1) * row_h - 12
        cv2.rectangle(img, (0, y_board), (W, y_board + 12), (90, 90, 90), -1)  # shelf board
        for c in range(COLS):
            if rnd.random() < empty_prob:
                continue                                 # empty slot
            color = rnd.choice(COLORS)
            pw = int(col_w * 0.7)
            ph = int(row_h * rnd.uniform(0.55, 0.75))
            x = c * col_w + (col_w - pw) // 2
            y = y_board - ph
            cv2.rectangle(img, (x, y), (x + pw, y + ph), color, -1)
            cv2.rectangle(img, (x + 8, y + ph // 3), (x + pw - 8, y + ph // 3 + 18),
                          (255, 255, 255), -1)           # label strip
    noise = np.random.default_rng(seed).normal(0, 4, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(path, img)


if __name__ == "__main__":
    os.makedirs("samples", exist_ok=True)
    make_shelf(0.0, 1, "samples/shelf_full.jpg")
    make_shelf(0.30, 2, "samples/shelf_medium.jpg")
    make_shelf(0.65, 3, "samples/shelf_low.jpg")
    print("Sample images written to samples/")
