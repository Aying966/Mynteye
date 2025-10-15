import onnx

from onnx import version_converter

# 加载原始模型

model = onnx.load('/home/bsa/Mynteye/runs/weights/carton_18.onnx')

# 打印当前opset版本

print(f"Original opset version: {model.opset_import[0].version}")

# 将模型转换为opset 17

converted_model = version_converter.convert_version(model, 17)

# 保存转换后的模型

onnx.save(converted_model, '/home/bsa/Mynteye/runs/weights/carton.onnx')

print("Model converted to opset 18")
