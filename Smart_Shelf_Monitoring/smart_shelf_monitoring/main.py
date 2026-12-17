"""Smart Shelf Monitoring using Computer Vision - command line entry point.

Examples:
  python main.py                              # run on all images in samples/
  python main.py --image my_shelf.jpg --rows 4 --cols 8
  python main.py --webcam --show              # live monitoring (press q to quit)
"""
import argparse
import csv
import glob
import os
import cv2
from shelf_monitor import ShelfMonitor


def process(monitor, img, name, out_dir, show=False):
    report = monitor.analyze(img)
    out = monitor.annotate(img, report)
    path = os.path.join(out_dir, f"result_{name}.png")
    cv2.imwrite(path, out)
    print(f"{name:20s} stock={report.stock_percent:5.1f}%  empty={report.empty_count}/{report.total}"
          f"  products={report.product_count}  -> {report.status()}")
    for s in report.slots:
        if s.empty:
            print(f"    ALERT: row {s.row + 1}, column {s.col + 1} is empty")
    if show:
        cv2.imshow("Smart Shelf Monitor", out)
        cv2.waitKey(0)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--image", help="path to one shelf image (default: all in samples/)")
    ap.add_argument("--webcam", action="store_true", help="use webcam for live monitoring")
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--sat", type=int, default=70, help="saturation threshold for product pixels")
    ap.add_argument("--empty", type=float, default=0.12, help="occupancy below this = empty slot")
    ap.add_argument("--out", default="output")
    ap.add_argument("--show", action="store_true", help="display result windows")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    mon = ShelfMonitor(a.rows, a.cols, a.sat, a.empty)

    if a.webcam:
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Smart Shelf Monitor", mon.annotate(frame, mon.analyze(frame)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    files = [a.image] if a.image else sorted(glob.glob("samples/*.jpg"))
    if not files:
        print("No images found. Run: python generate_samples.py")
        return
    rows = []
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"Could not read {f}")
            continue
        name = os.path.splitext(os.path.basename(f))[0]
        r = process(mon, img, name, a.out, a.show)
        rows.append([name, f"{r.stock_percent:.1f}", r.empty_count, r.total, r.product_count, r.status()])
    with open(os.path.join(a.out, "report.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "stock_percent", "empty_slots", "total_slots", "products", "status"])
        w.writerows(rows)
    print(f"\nAnnotated images and report.csv saved in '{a.out}/'")


if __name__ == "__main__":
    main()
