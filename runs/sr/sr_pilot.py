"""Super-resolution pilot on the training images, B/16 features for two input variants.

(ii)  sr64:  Swin2SR real-world x4, then back down to 64x64 -> artifacts removed, invented detail
             averaged away; tests 'remove the compression' on its own.
(iii) sr256: Swin2SR real-world x4 kept at 256x256 -> artifacts removed plus invented detail.
Both then go through the usual CLIP preprocessing (bicubic to 224)."""
import json, os, shutil, sys
import numpy as np, torch, open_clip
from PIL import Image
from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor
sys.path.insert(0, os.getcwd())
import phase1_starter as ps

D = "Released_Data_NNDL_2025"
train = ps.read_csv(f"{D}/train_data.csv")
dev = "mps"
name = "caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr"
proc = Swin2SRImageProcessor.from_pretrained(name)
sr = Swin2SRForImageSuperResolution.from_pretrained(name).to(dev).eval()
clip, _, pre = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai", device=dev)
clip.eval()
feats = {"sr64": [], "sr256": []}
names = train["image"].tolist()
with torch.no_grad():
    for b in range(0, len(names), 32):
        ims = [Image.open(f"{D}/train_images/{n}").convert("RGB") for n in names[b:b + 32]]
        y = sr(pixel_values=proc(ims, return_tensors="pt").pixel_values.to(dev)).reconstruction[:, :, :256, :256]
        big = [Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)) for t in y]
        small = [im.resize((64, 64), Image.LANCZOS) for im in big]
        for key, batch in (("sr256", big), ("sr64", small)):
            x = torch.stack([pre(im) for im in batch]).to(dev)
            f = clip.encode_image(x).float()
            feats[key].append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
        if b % 640 == 0:
            print(f"  {b}/{len(names)}", flush=True)
for key, chunks in feats.items():
    out = f"feats_b16_{key}"
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/train_feats.npy", np.concatenate(chunks)[:, None, :].astype(np.float16))
    for fname in ("text_sub.npy", "text_sup.npy", "meta.json", "imagenet_text.npy",
                  "imagenet_sub_index.npy", "test_names.txt"):
        shutil.copy(f"feats_b16/{fname}", f"{out}/{fname}")
    print("saved", out, flush=True)
