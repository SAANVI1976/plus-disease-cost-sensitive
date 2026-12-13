"""ResNet-50 features (2,048 values per image) for FARFUM-RoP (work/emb_rop.npy).

Weights: timm resnet50.a1_in1k, file model.safetensors from
https://huggingface.co/timm/resnet50.a1_in1k, saved as data/resnet50_a1.safetensors.
"""
import os, sys
import numpy as np, pandas as pd, torch, timm
from safetensors.torch import load_file
from PIL import Image
from config import WORK_DIR, RESNET_WEIGHTS

torch.set_num_threads(2); torch.manual_seed(0)
model = timm.create_model("resnet50", pretrained=False, num_classes=0)
sd = {k: v for k, v in load_file(RESNET_WEIGHTS).items() if not k.startswith("fc.")}
model.load_state_dict(sd, strict=False); model.eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def embed(paths, bs=16):
    out = []
    for i in range(0, len(paths), bs):
        ims = [np.asarray(Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.
               for p in paths[i:i + bs]]
        x = (torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2) - MEAN) / STD
        with torch.no_grad():
            out.append(model(x).numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    meta = pd.read_csv(os.path.join(WORK_DIR, "meta.csv"))
    E = embed(meta.path.tolist())
    np.save(os.path.join(WORK_DIR, "emb_rop.npy"), E)
    print(E.shape)
