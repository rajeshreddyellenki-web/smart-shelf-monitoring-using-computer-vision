# Smart Shelf Monitoring Using Computer Vision (Simple Base Version)

Detects products on a retail shelf with OpenCV, finds empty shelf slots,
and reports stock level with restock alerts.

## How it works
1. Blur the image and convert to HSV.
2. Products are colourful (high saturation); shelf and wall are grey -> threshold saturation to get a product mask.
3. Clean the mask with morphology and count product contours.
4. Split the shelf into a rows x cols grid of slots; a slot whose product coverage is below a threshold is **empty**.
5. Output an annotated image, console alerts, and `output/report.csv`.

## Setup & run
```
pip install -r requirements.txt
python generate_samples.py      # creates demo shelf images
python main.py                  # analyse all images in samples/
python main.py --image your.jpg --rows 4 --cols 8 --sat 60 --empty 0.10
python main.py --webcam         # live mode, press q to quit
```

## Files
- `shelf_monitor.py` - detection and annotation logic
- `main.py` - command line interface
- `generate_samples.py` - synthetic demo images

## Limitations / next steps
Colour segmentation suits the demo and brightly packaged goods. For real stores
replace `product_mask` with a trained detector (YOLOv8 on SKU-110K), add shelf-row
detection instead of a fixed grid, planogram comparison, and email/SMS alerts.
