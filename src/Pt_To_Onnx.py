from ultralytics import YOLO

model = YOLO("/home/bsa/Mynteye/runs/weights/carton.pt")
model.export(format="onnx",dynamic=False,simplify=True,opset=17)

model = YOLO("/home/bsa/Mynteye/runs/weights/black_rect.pt")
model.export(format="onnx",dynamic=False,simplify=True,opset=17)

