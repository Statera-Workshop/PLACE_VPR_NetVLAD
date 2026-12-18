"""place.py - visual place recognition on KITTI-MOTS frames with OXTS positions, first-pass check (S).

    python p1/place.py --model netvlad     # netvlad | anyloc
Frames: KITTI-MOTS training/image_02 (sequences 0000-0020, every 2nd frame), positions from KITTI tracking OXTS.
Train sequences 0000-0012, test 0013-0020. Test: database = even frames, queries = odd frames with a strong
photometric change + random crop (viewpoint proxy); a retrieval is right if the top-1 database frame is within 5 m.
  netvlad  NetVLAD head (Arandjelovic et al. 2016, K = 32) on frozen ImageNet ResNet-18 layer-3 features, trained with
           a triplet loss (positive < 3 m, negative > 25 m). Reference: the same head randomly initialised.
  anyloc   AnyLoc (Keetha et al. 2023): DINOv2-S patch features + hard-assignment VLAD (K = 32, k-means on train
           database), no training. Reference: global average of the same DINOv2 features.
Pass: recall@1 above the reference (netvlad also needs a decreasing loss).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, device, loss_decreased, seed_all  # noqa: E402
from infer import KM  # noqa: E402
from slam import oxts_poses  # noqa: E402

TRAIN = [f"{i:04d}" for i in range(13)]
TEST = [f"{i:04d}" for i in range(13, 21)]
H, W = 160, 480


def load(seqs):
    ims, pos, sid = [], [], []
    for s in seqs:
        fs = sorted((KM / "training" / "image_02" / s).glob("*.png"))
        p = oxts_poses(s)[0]
        n = min(len(fs), len(p))
        for i in range(0, n, 2):
            ims.append(np.asarray(Image.open(fs[i]).convert("RGB").resize((W, H))))
            pos.append(p[i][:3, 3])
            sid.append(int(s))
    return np.stack(ims), np.array(pos), np.array(sid)


def augment(x, gen):
    """x: (B,3,H,W) in 0..1 -> photometric change + random crop resized back (viewpoint proxy)."""
    b = len(x)
    g = 0.6 + 0.8 * torch.rand(b, 1, 1, 1, generator=gen, device="cpu").to(x.device)
    c = 0.15 * (torch.rand(b, 3, 1, 1, generator=gen, device="cpu").to(x.device) - 0.5)
    x = (x * g + c).clamp(0, 1)
    out = []
    for i in range(b):
        dx, dy = (torch.randint(0, 48, (1,), generator=gen).item(), torch.randint(0, 16, (1,), generator=gen).item())
        out.append(F.interpolate(x[i:i + 1, :, dy:dy + H - 16, dx:dx + W - 48], size=(H, W), mode="bilinear",
                                 align_corners=False))
    return torch.cat(out)


class NetVLAD(nn.Module):
    def __init__(self, c=256, k=32):
        super().__init__()
        self.conv = nn.Conv2d(c, k, 1)
        self.cent = nn.Parameter(torch.randn(k, c) * 0.1)

    def forward(self, f):
        a = F.softmax(self.conv(f), 1).flatten(2)                     # B K N
        x = F.normalize(f, dim=1).flatten(2)                          # B C N
        v = torch.einsum("bkn,bcn->bkc", a, x) - a.sum(2, keepdim=True) * self.cent[None]
        return F.normalize(F.normalize(v, dim=2).flatten(1), dim=1)


def recall1(dq, dd, pq, pd, sq, sd):
    sim = dq @ dd.T
    sim[torch.from_numpy(sq[:, None] != sd[None]).to(sim.device)] = -9                 # same sequence only
    top = sim.argmax(1).cpu().numpy()
    return float((np.linalg.norm(pq - pd[top], axis=1) < 5).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["netvlad", "anyloc"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    seed_all()
    dev = device()
    run = Run(f"place_{a.model}", "PLACE", "S-train" if a.model == "netvlad" else "S-infer", a.max_min)
    gen = torch.Generator().manual_seed(777)
    xtr, ptr, s_tr = load(TRAIN)
    xte, pte, s_te = load(TEST)
    to_t = lambda x: torch.from_numpy(x).permute(0, 3, 1, 2).float().div(255)
    db, qu = np.arange(0, len(xte), 2), np.arange(1, len(xte), 2)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    if a.model == "netvlad":
        import torchvision
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        bb = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3).to(dev).eval()

        @torch.no_grad()
        def fmap(x, aug=False):
            out = []
            for i in range(0, len(x), 64):
                b = to_t(x[i:i + 64]).to(dev)
                b = augment(b, gen) if aug else b
                out.append(bb((b - mean) / std).half())
            return torch.cat(out)

        def describe(head, f):
            with torch.no_grad():
                return torch.cat([head(f[i:i + 256].float()) for i in range(0, len(f), 256)])

        fte_d, fte_q = fmap(xte[db]), fmap(xte[qu], aug=True)
        args = (pte[qu], pte[db], s_te[qu], s_te[db])
        head = NetVLAD().to(dev)
        ref = recall1(describe(head, fte_q), describe(head, fte_d), *args)
        ftr, ftr_a = fmap(xtr), fmap(xtr, aug=True)
        d = np.linalg.norm(ptr[:, None] - ptr[None], axis=2)
        same = s_tr[:, None] == s_tr[None]
        pos = [np.nonzero(same[i] & (d[i] < 3) & (np.arange(len(d)) != i))[0] for i in range(len(d))]
        neg = [np.nonzero(~same[i] | (d[i] > 25))[0] for i in range(len(d))]
        ok_i = np.array([i for i in range(len(d)) if len(pos[i])])
        opt = torch.optim.Adam(head.parameters(), 1e-3)
        rng = np.random.default_rng(777)
        for step in range(1, a.steps + 1):
            i = rng.choice(ok_i, 32)
            p = np.array([rng.choice(pos[k]) for k in i])
            n = np.array([rng.choice(neg[k], 8) for k in i])
            q = head(ftr_a[i].float())
            dp = (q - head(ftr[p].float())).pow(2).sum(1)
            dn = (q[:, None] - head(ftr[n.reshape(-1)].float()).view(32, 8, -1)).pow(2).sum(2)
            loss = F.relu(dp[:, None] - dn + 0.3).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        rec = recall1(describe(head, fte_q), describe(head, fte_d), *args)
        conv = loss_decreased(run)
        ok = conv and rec > ref
        return run.finish("pass" if ok else "fail", "converged, above the untrained head" if ok else
                          "no convergence / not above the untrained head", "recall@1 (5 m)", rec, ref,
                          f"{len(xtr)} train / {len(qu)} query / {len(db)} database frames; steps {step}")

    from transformers import AutoModel
    m = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()

    @torch.no_grad()
    def patches(x, aug=False):
        out = []
        for i in range(0, len(x), 64):
            b = to_t(x[i:i + 64]).to(dev)
            b = augment(b, gen) if aug else b
            b = F.interpolate((b - mean) / std, size=(154, 476), mode="bilinear", align_corners=False)
            out.append(F.normalize(m(pixel_values=b).last_hidden_state[:, 1:], dim=2).half())
        return torch.cat(out)

    ptr_f = patches(xtr[::4])
    sample = ptr_f.flatten(0, 1)[torch.randperm(ptr_f.shape[0] * ptr_f.shape[1], generator=gen)[:60000]].float()
    cent = sample[torch.randperm(len(sample), generator=gen)[:32]].clone()
    for _ in range(30):                                                       # k-means
        lab = (sample @ cent.T).argmax(1)
        for k in range(32):
            if (lab == k).any():
                cent[k] = F.normalize(sample[lab == k].mean(0), dim=0)

    def vlad(pf):
        out = []
        for i in range(0, len(pf), 64):
            f = pf[i:i + 64].float()
            a_ = F.one_hot((f @ cent.T).argmax(2), 32).float()                # B N K
            v = torch.einsum("bnk,bnc->bkc", a_, f) - a_.sum(1)[..., None] * cent[None]
            out.append(F.normalize(F.normalize(v, dim=2).flatten(1), dim=1))
        return torch.cat(out)

    pd, pq = patches(xte[db]), patches(xte[qu], aug=True)
    args = (pte[qu], pte[db], s_te[qu], s_te[db])
    rec = recall1(vlad(pq), vlad(pd), *args)
    ref = recall1(F.normalize(pq.float().mean(1), dim=1), F.normalize(pd.float().mean(1), dim=1), *args)
    ok = rec > ref
    run.finish("pass" if ok else "fail", "above the global-average descriptor" if ok else
               "not above the global-average descriptor", "recall@1 (5 m)", rec, ref,
               f"DINOv2-S, VLAD K = 32 (k-means on {len(ptr_f)} train frames); {len(qu)} query / {len(db)} database")


if __name__ == "__main__":
    main()
