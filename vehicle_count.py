from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import os

yaml_path = ""

for root, dirs, files in os.walk("dataset"):
    for file in files:
        if file == "data.yaml":
            yaml_path = os.path.join(root, file)

print("YAML FILE :", yaml_path)



with open(yaml_path, 'r') as file:
    data = file.read()

data = data.replace("Mobil", "Car")
data = data.replace("Motor", "Motorcycle")
data = data.replace("Truk", "Truck")

with open(yaml_path, 'w') as file:
    file.write(data)

print("Class Names Updated")


model = YOLO("yolov8s.pt")


model.train(
    data=yaml_path,
    epochs=50,
    imgsz=640,
    batch=16
)


best_model = YOLO("runs/detect/train/weights/best.pt")
image_path = "input1.png"

results = best_model(image_path, conf=0.5)

image = cv2.imread(image_path)

vehicle_count = 0

for result in results:

    boxes = result.boxes

    vehicle_count = len(boxes)

    for box in boxes:

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        confidence = float(box.conf[0])

        class_id = int(box.cls[0])

        class_name = best_model.names[class_id]

        
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        
        label = f"{class_name} {confidence:.2f}"

        cv2.putText(
            image,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )


cv2.putText(
    image,
    f"Total Vehicles : {vehicle_count}",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 0, 255),
    3
)

print("Total Vehicles :", vehicle_count)



output_path = "output.jpg"

cv2.imwrite(output_path, image)

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(15,10))
plt.imshow(image_rgb)
plt.axis("off")
plt.show()