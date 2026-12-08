import os, json, numpy as np
from PIL import Image
from rknn.api import RKNN

rknn = RKNN(verbose=False)
rknn.config(mean_values=[[123.675, 116.28, 103.53]], std_values=[[58.395, 57.12, 57.375]], target_platform="rk3566")
assert rknn.load_onnx(model="rk3566_model/nutrition_mbv2_v2.onnx") == 0
assert rknn.build(do_quantization=True, dataset="rk3566_model/calib.txt") == 0
out = "rk3566_model/nutrition_rk3566_v2.rknn"
assert rknn.export_rknn(out) == 0
assert rknn.init_runtime() == 0

im = np.array(Image.open("edge_pack/test_dish.jpg").convert("RGB").resize((224, 224)), dtype=np.uint8)
raw = rknn.inference(inputs=[np.expand_dims(im, 0)], data_format=["nhwc"])[0].reshape(-1)
p = np.maximum(raw, 0.0) * np.array([500.0, 500.0, 50.0, 100.0, 100.0])
gt = json.load(open("edge_pack/test_dish_gt.json"))
print(f"\n✅ v2 INT8 量化完成: {out} ({os.path.getsize(out)/1048576:.2f} MB)")
print(f"[v2 INT8 预测] 重:{p[0]:.1f}g | 热:{p[1]:.1f}kcal | 脂:{p[2]:.1f}g | 碳:{p[3]:.1f}g | 蛋:{p[4]:.1f}g")
print(f"[v1 INT8 预测] 重:429.9g | 热:600.6kcal | 脂:21.8g | 碳:25.3g | 蛋:74.0g")
print(f"[电子秤真实值] 重:{gt['mass_g']}g | 热:{gt['kcal']}kcal | 脂:{gt['fat_g']}g | 碳:{gt['carb_g']}g | 蛋:{gt['prot_g']}g")
rknn.release()
