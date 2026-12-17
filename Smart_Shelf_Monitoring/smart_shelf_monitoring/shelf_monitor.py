"""Core logic: detect products on a shelf and flag empty slots."""
from dataclasses import dataclass, field
import cv2
import numpy as np


@dataclass
class SlotResult:
    row: int
    col: int
    box: tuple          # x1, y1, x2, y2
    occupancy: float    # 0..1 fraction of slot covered by product pixels
    empty: bool


@dataclass
class ShelfReport:
    slots: list = field(default_factory=list)
    product_count: int = 0

    @property
    def total(self):
        return len(self.slots)

    @property
    def empty_count(self):
        return sum(s.empty for s in self.slots)

    @property
    def stock_percent(self):
        return 100.0 * (self.total - self.empty_count) / max(self.total, 1)

    def status(self, low_threshold=50.0):
        if self.empty_count == 0:
            return "FULLY STOCKED"
        return "LOW STOCK - RESTOCK NEEDED" if self.stock_percent < low_threshold else "PARTIALLY STOCKED"


class ShelfMonitor:
    def __init__(self, rows=3, cols=6, sat_thresh=70, empty_thresh=0.12, min_area=400):
        self.rows, self.cols = rows, cols
        self.sat_thresh = sat_thresh      # saturation above this = product pixel
        self.empty_thresh = empty_thresh  # slot occupancy below this = empty
        self.min_area = min_area

    def product_mask(self, img):
        """Products are colourful; shelf/wall are low-saturation grey."""
        hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
        mask = (hsv[:, :, 1] > self.sat_thresh).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        return mask

    def analyze(self, img):
        mask = self.product_mask(img)
        h, w = mask.shape
        report = ShelfReport()

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        report.product_count = sum(cv2.contourArea(c) >= self.min_area for c in contours)
        self._contours = [c for c in contours if cv2.contourArea(c) >= self.min_area]

        rh, cw = h // self.rows, w // self.cols
        for r in range(self.rows):
            for c in range(self.cols):
                x1, y1, x2, y2 = c * cw, r * rh, (c + 1) * cw, (r + 1) * rh
                occ = float(np.count_nonzero(mask[y1:y2, x1:x2])) / ((x2 - x1) * (y2 - y1))
                report.slots.append(SlotResult(r, c, (x1, y1, x2, y2), occ, occ < self.empty_thresh))
        return report

    def annotate(self, img, report):
        out = img.copy()
        cv2.drawContours(out, self._contours, -1, (255, 0, 0), 2)
        for s in report.slots:
            x1, y1, x2, y2 = s.box
            if s.empty:
                ov = out.copy()
                cv2.rectangle(ov, (x1, y1), (x2, y2), (0, 0, 255), -1)
                out = cv2.addWeighted(ov, 0.30, out, 0.70, 0)
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(out, "EMPTY", (x1 + 8, y1 + 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 160, 0), 1)
        banner = f"Stock: {report.stock_percent:.0f}% | Empty: {report.empty_count}/{report.total} | {report.status()}"
        cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(out, banner, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return out
