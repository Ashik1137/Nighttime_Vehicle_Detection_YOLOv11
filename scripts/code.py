import os
import json

# Keep only these classes
CLASS_MAP = {
    "car": 0,
    "bus": 1,
    "truck": 2,
    "motor": 3,   # motorcycle
    "bike": 4     # bicycle
}

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720

json_files = {
    "train": "../dataset/labels/train.json",
    "val": "../dataset/labels/val.json",
    "test_day": "../dataset/labels/test_day.json",
    "test_night": "../dataset/labels/test_night.json"
}
for split, json_path in json_files.items():

    output_dir = f"dataset/labels/{split}"
    os.makedirs(output_dir, exist_ok=True)

    with open(json_path, "r") as f:
        data = json.load(f)

    count = 0

    for item in data:

        image_name = item["name"]
        label_file = os.path.join(
            output_dir,
            os.path.splitext(image_name)[0] + ".txt"
        )

        yolo_lines = []

        for label in item.get("labels", []):

            category = label.get("category")

            if category not in CLASS_MAP:
                continue

            if "box2d" not in label:
                continue

            box = label["box2d"]

            x1 = box["x1"]
            y1 = box["y1"]
            x2 = box["x2"]
            y2 = box["y2"]

            x_center = ((x1 + x2) / 2) / IMAGE_WIDTH
            y_center = ((y1 + y2) / 2) / IMAGE_HEIGHT
            width = (x2 - x1) / IMAGE_WIDTH
            height = (y2 - y1) / IMAGE_HEIGHT

            class_id = CLASS_MAP[category]

            yolo_lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            )

        with open(label_file, "w") as f:
            f.write("\n".join(yolo_lines))

        count += 1

    print(f"{split}: {count} label files created")

print("\nDone!")
print("Classes:")
print("0 = car")
print("1 = bus")
print("2 = truck")
print("3 = motorcycle")
print("4 = bicycle")