from ultralytics import YOLO


def main():
    # Small pretrained classification model
    model = YOLO("yolov8n-cls.pt")

    model.train(
        data=r"D:\Projects\Sign Lang\yolo_data",
        epochs=20,
        imgsz=224,
        batch=16,
        workers=2,
        project=r"D:\Projects\Sign Lang\runs",
        name="alphabets",
        # Augmentation to help with live camera conditions
        hsv_h=0.02,
        hsv_s=0.6,
        hsv_v=0.5,
        degrees=15,
        scale=0.3,
        fliplr=0.0,  # no flipping, it can change the meaning of a sign
    )


if __name__ == "__main__":
    main()