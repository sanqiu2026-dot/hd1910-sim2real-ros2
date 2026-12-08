import os, json, time, inspect, numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from datasets import load_dataset

SCALES = torch.tensor([500.0, 500.0, 50.0, 100.0, 100.0])
os.makedirs("rk3566_model", exist_ok=True)
print("[1/4] 离线加载 Nutrition5k-FoodSeg103 (含食材多标签)...", flush=True)
ds_dict = load_dataset("arunapb/nutrition5k-foodseg103")
raw_tr, raw_te = [], []
for sp, ds in ds_dict.items():
    for r in ds:
        im, m = r.get("image"), float(r.get("total_mass") or 0)
        if im is None or m <= 5.0: continue
        y = [m, float(r.get("total_calories") or 0), float(r.get("total_fat") or 0),
             float(r.get("total_carb") or 0), float(r.get("total_protein") or 0)]
        fc = r.get("fs103_classes") or []
        if isinstance(fc, str):
            try: fc = json.loads(fc)
            except Exception: fc = [fc]
        tags = {str(c).lower().strip() for c in fc if c}
        rec = (im.convert("RGB").resize((224, 224)), y, tags, str(r.get("id", "")))
        (raw_te if "test" in str(r.get("split", sp)).lower() else raw_tr).append(rec)
if not raw_te: c = int(len(raw_tr) * 0.85); raw_te, raw_tr = raw_tr[c:], raw_tr[:c]
vocab = sorted({t for _, _, ts, _ in raw_tr for t in ts})
v2i = {t: i for i, t in enumerate(vocab)}
print(f"      训练集:{len(raw_tr)} | 测试集:{len(raw_te)} | 有效食材类别:{len(vocab)}", flush=True)
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_tr = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(12), transforms.ColorJitter(0.2, 0.2, 0.15), transforms.ToTensor(), norm])
tf_te = transforms.Compose([transforms.ToTensor(), norm])

class MTLDS(Dataset):
    def __init__(self, items, tf): self.items, self.tf = items, tf
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        im, y, tags, did = self.items[i]
        mv = torch.zeros(max(1, len(vocab)), dtype=torch.float32)
        for t in tags:
            if t in v2i: mv[v2i[t]] = 1.0
        return self.tf(im), torch.tensor(y, dtype=torch.float32) / SCALES, mv, did

class NutriMTL(nn.Module):
    def __init__(self, n_ing):
        super().__init__()
        b = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        for p in b.features[:8].parameters(): p.requires_grad = False
        self.features, self.pool, self.drop = b.features, nn.AdaptiveAvgPool2d(1), nn.Dropout(0.25)
        self.reg_head = nn.Linear(1280, 5)
        self.ing_head = nn.Linear(1280, max(1, n_ing))
    def forward(self, x):
        f = self.drop(self.pool(self.features(x)).flatten(1))
        return self.reg_head(f), self.ing_head(f)

class NutriExport(nn.Module):
    def __init__(self, m): super().__init__(); self.features, self.pool, self.reg_head = m.features, m.pool, m.reg_head
    def forward(self, x): return self.reg_head(self.pool(self.features(x)).flatten(1))

tr_ld = DataLoader(MTLDS(raw_tr, tf_tr), batch_size=32, shuffle=True)
te_ld = DataLoader(MTLDS(raw_te, tf_te), batch_size=32, shuffle=False)
net = NutriMTL(len(vocab))
opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, net.parameters()), lr=1.2e-3, weight_decay=2e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
l_reg, l_ing = nn.SmoothL1Loss(beta=0.1), nn.BCEWithLogitsLoss()
best_k, best_st = 1e9, None
print("[2/4] 开始 v2.0 多任务 + 能量守恒训练 (25轮)...", flush=True)
for ep in range(1, 26):
    t0 = time.time(); net.train()
    for x, y, mv, _ in tr_ld:
        opt.zero_grad(); pr, il = net(x)
        pr_real = pr.clamp(min=0) * SCALES
        e_macro = (9.0 * pr_real[:, 2] + 4.0 * pr_real[:, 3] + 4.0 * pr_real[:, 4]) / 500.0
        loss = l_reg(pr, y) + 0.25 * l_reg(pr[:, 1], e_macro) + (0.25 * l_ing(il, mv) if vocab else 0.0)
        loss.backward(); opt.step()
    sch.step(); net.eval(); P, G = [], []
    with torch.no_grad():
        for x, y, _, _ in te_ld:
            P.append((net(x)[0] * SCALES).clamp(min=0).numpy()); G.append((y * SCALES).numpy())
    P, G = np.concatenate(P), np.concatenate(G)
    mae = np.mean(np.abs(P - G), axis=0); pmae = mae / (np.mean(G, axis=0) + 1e-6) * 100
    if mae[1] < best_k: best_k, best_st = mae[1], {k: v.clone() for k, v in net.state_dict().items()}
    if ep in (1, 5, 10, 15, 20, 25):
        print(f"Ep {ep:02d}/25 ({time.time()-t0:.1f}s) | MAE 重{mae[0]:.1f}g({pmae[0]:.1f}%) 热{mae[1]:.1f}kcal({pmae[1]:.1f}%) 脂{mae[2]:.1f}g 碳{mae[3]:.1f}g 蛋{mae[4]:.1f}g", flush=True)

net.load_state_dict(best_st); net.eval()
exp = NutriExport(net).eval()
onnx_p = "rk3566_model/nutrition_mbv2_v2.onnx"
kw = {"opset_version": 12, "input_names": ["input"], "output_names": ["nutrition_scaled"]}
if "dynamo" in inspect.signature(torch.onnx.export).parameters: kw["dynamo"] = False
torch.onnx.export(exp, torch.randn(1, 3, 224, 224), onnx_p, **kw)
print(f"[4/4] 导出完成: {onnx_p} ({os.path.getsize(onnx_p)/1048576:.2f} MB) | v2 最佳热量MAE: {best_k:.1f} kcal (对比 v1: 30.7 kcal)")
