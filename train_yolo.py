"""
Fine-tuning YOLOv8 on a custom dataset
----------------------------------------
Expected folder structure (relative to this script):

dataset/
    train/
        images/   <- your training .jpg/.png files
        labels/   <- matching .txt files, same filename as each image
    val/
        images/   <- your validation images
        labels/   <- matching .txt files

Each label .txt file has one line per object in that image:
    class_id  x_center  y_center  width  height
All 5 values are normalized to 0-1 (fractions of image width/height,
not pixels). Example, for an image with a "bottle" (class 1) roughly
centered and taking up 30% of the image width/height:
    1 0.50 0.48 0.30 0.32

You don't have to write these by hand — annotation tools like
LabelImg, CVAT, or Roboflow let you draw boxes on images and export
directly in this YOLO format.

Install dependencies first:
    pip install ultralytics
"""

from ultralytics import YOLO


def main():
    # -------------------------------------------------
    # STEP 1: Load a pretrained model as the starting point
    # -------------------------------------------------
    # We start from COCO-pretrained weights rather than random weights.
    # The network already knows general visual features (edges, textures,
    # shapes) — fine-tuning just adapts the final layers to your classes,
    # which needs far less data and time than training from scratch.
    model = YOLO("yolov8n.pt")

    # -------------------------------------------------
    # STEP 2: Fine-tune on your custom dataset
    # -------------------------------------------------
    results = model.train(
        data="dataset/data.yaml",   # path to the dataset config file
        epochs=50,          # number of passes over the full dataset
        imgsz=640,          # input image size (pixels, square)
        batch=16,           # images per training step (lower if you run out of memory)
        patience=10,        # stop early if no improvement for 10 epochs
        project="runs",     # where to save results
        name="custom_train" # subfolder name for this run
    )

    # -------------------------------------------------
    # STEP 3: Validate the fine-tuned model
    # -------------------------------------------------
    # Runs the model on the validation set and reports metrics like
    # mAP (mean Average Precision) - the standard accuracy measure
    # for object detection.
    metrics = model.val()
    print(metrics)

    # -------------------------------------------------
    # STEP 4: Where to find your fine-tuned weights
    # -------------------------------------------------
    # After training, the best-performing checkpoint is saved at:
    #   runs/custom_train/weights/best.pt
    # Load it later for inference like this:
    #
    #   from ultralytics import YOLO
    #   model = YOLO("runs/custom_train/weights/best.pt")
    #   results = model("some_image.jpg")
    #   results[0].show()
    print("\nTraining complete. Fine-tuned weights saved at:")
    print("runs/custom_train/weights/best.pt")


if __name__ == "__main__":
    main()
