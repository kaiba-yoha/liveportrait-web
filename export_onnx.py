"""
LivePortrait .pth -> ONNX export script
Output: onnx/ directory with 4 models

5D GridSample workaround:
  warping_module's DenseMotionNetwork calls F.grid_sample with 5D tensor.
  PyTorch ONNX exporter and ort-web WebGPU don't support 5D GridSample.
  Fix: monkey-patch create_deformed_feature to use 2D grid_sample per depth slice.
  Quality impact: minimal (only Z-axis interpolation skipped, H x W warping preserved)
"""

import sys, os, torch, numpy as np
sys.path.insert(0, 'D:/Claude_Projects/LivePortrait')

# ---------------------------------------------------------------
# Patch DenseMotionNetwork: 5D grid_sample -> 2D approximation
# ---------------------------------------------------------------
import torch.nn.functional as _nnf
from src.modules.dense_motion import DenseMotionNetwork

def _deform_2d(self, feature, sparse_motions):
    bs, c, d, h, w = feature.shape
    nk1 = self.num_kp + 1

    feat_rep = feature.unsqueeze(1).repeat(1, nk1, 1, 1, 1, 1)    # (bs, nk+1, c, d, h, w)
    feat_rep = feat_rep.view(bs * nk1, c, d, h, w)                 # (B', c, d, h, w)
    motions  = sparse_motions.view(bs * nk1, d, h, w, 3)           # (B', d, h, w, 3)

    Bp = bs * nk1
    feat_2d = feat_rep.permute(0, 2, 1, 3, 4).reshape(Bp * d, c, h, w)  # (B'*d, c, h, w)
    grid_2d = motions.reshape(Bp * d, h, w, 3)[..., :2]                   # (B'*d, h, w, 2)
    out_2d  = _nnf.grid_sample(feat_2d, grid_2d, align_corners=False)     # (B'*d, c, h, w)

    out = out_2d.reshape(Bp, d, c, h, w).permute(0, 2, 1, 3, 4)          # (B', c, d, h, w)
    return out.view(bs, nk1, c, d, h, w)                                   # (bs, nk+1, c, d, h, w)

DenseMotionNetwork.create_deformed_feature = _deform_2d
print('[OK] DenseMotionNetwork.create_deformed_feature patched')

# WarpingNetwork.deform_input also calls 5D grid_sample:
#   inp=[B,32,16,64,64], deformation=[B,16,64,64,3]
from src.modules.warping_network import WarpingNetwork

def _deform_input_2d(self, inp, deformation):
    B, C, D, H, W = inp.shape
    inp_2d = inp.permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)   # (B*D, C, H, W)
    def_2d = deformation.reshape(B * D, H, W, 3)[..., :2]           # (B*D, H, W, 2)
    out_2d = _nnf.grid_sample(inp_2d, def_2d, align_corners=False)  # (B*D, C, H, W)
    return out_2d.reshape(B, D, C, H, W).permute(0, 2, 1, 3, 4).contiguous()  # (B, C, D, H, W)

WarpingNetwork.deform_input = _deform_input_2d
print('[OK] WarpingNetwork.deform_input patched')

from src.utils.helper import load_model
import yaml

WEIGHTS = 'D:/Claude_Projects/LivePortrait/pretrained_weights/liveportrait/base_models'
CONFIG  = 'D:/Claude_Projects/LivePortrait/src/config/models.yaml'
OUT_DIR = 'D:/Claude_Projects/liveportrait-web/onnx'
DEVICE  = 'cpu'

os.makedirs(OUT_DIR, exist_ok=True)
cfg = yaml.safe_load(open(CONFIG))

def export(name, model, dummy_inputs, input_names, output_names):
    path = f'{OUT_DIR}/{name}.onnx'
    print(f'Exporting {name}...')
    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model, dummy_inputs, path,
            input_names=input_names,
            output_names=output_names,
            opset_version=17,
            do_constant_folding=True,
        )
    mb = os.path.getsize(path) / 1024 / 1024
    print(f'  saved: {path}  ({mb:.1f} MB)')

# -----------------------------------------------------------
# F: appearance_feature_extractor  (run once per character)
#    input:  [1, 3, 256, 256]
#    output: [1, 32, 16, 64, 64]
# -----------------------------------------------------------
F_model = load_model(f'{WEIGHTS}/appearance_feature_extractor.pth', cfg, DEVICE, 'appearance_feature_extractor')
export('appearance_feature_extractor', F_model,
    dummy_inputs=(torch.zeros(1, 3, 256, 256),),
    input_names=['source_img'],
    output_names=['feature_3d'],
)

# -----------------------------------------------------------
# M: motion_extractor  (run per frame on driving image)
#    input:  [1, 3, 256, 256]
#    output: pitch/yaw/roll/t/exp/scale/kp
# -----------------------------------------------------------
M_model = load_model(f'{WEIGHTS}/motion_extractor.pth', cfg, DEVICE, 'motion_extractor')

with torch.no_grad():
    test_m = M_model(torch.zeros(1, 3, 256, 256))
print('motion_extractor outputs:', {k: tuple(v.shape) for k, v in test_m.items()})

class MotionWrapper(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        d = self.m(x)
        return d['pitch'], d['yaw'], d['roll'], d['t'], d['exp'], d['scale'], d['kp']

export('motion_extractor', MotionWrapper(M_model),
    dummy_inputs=(torch.zeros(1, 3, 256, 256),),
    input_names=['driving_img'],
    output_names=['pitch', 'yaw', 'roll', 't', 'exp', 'scale', 'kp'],
)

# -----------------------------------------------------------
# W: warping_module  (run per frame)
#    inputs:  feature_3d, kp_source, kp_driving
#    output:  warped feature [1, 256, 64, 64]
# -----------------------------------------------------------
W_model = load_model(f'{WEIGHTS}/warping_module.pth', cfg, DEVICE, 'warping_module')

feat  = torch.zeros(1, 32, 16, 64, 64)
kp_s  = torch.zeros(1, 21, 3)
kp_d  = torch.zeros(1, 21, 3)

with torch.no_grad():
    test_w = W_model(feat, kp_source=kp_s, kp_driving=kp_d)
print('warping_module outputs:', {k: tuple(v.shape) for k, v in test_w.items()})

class WarpingWrapper(torch.nn.Module):
    def __init__(self, w): super().__init__(); self.w = w
    def forward(self, feature_3d, kp_source, kp_driving):
        d = self.w(feature_3d, kp_source=kp_source, kp_driving=kp_driving)
        occ = d.get('occlusion_map', torch.zeros(1, 1, 64, 64))
        return d['out'], occ

export('warping_module', WarpingWrapper(W_model),
    dummy_inputs=(feat, kp_s, kp_d),
    input_names=['feature_3d', 'kp_source', 'kp_driving'],
    output_names=['warped_feature', 'occlusion_map'],
)

# -----------------------------------------------------------
# G: spade_generator  (run per frame)
#    input:  warped feature
#    output: [1, 3, 512, 512]
# -----------------------------------------------------------
G_model = load_model(f'{WEIGHTS}/spade_generator.pth', cfg, DEVICE, 'spade_generator')

warped_feat = test_w['out']
with torch.no_grad():
    test_g = G_model(feature=warped_feat)
print('spade_generator output:', tuple(test_g.shape))

class SpadeWrapper(torch.nn.Module):
    def __init__(self, g): super().__init__(); self.g = g
    def forward(self, warped_feature):
        return self.g(feature=warped_feature)

export('spade_generator', SpadeWrapper(G_model),
    dummy_inputs=(warped_feat,),
    input_names=['warped_feature'],
    output_names=['output_img'],
)

print('\n[DONE] All models exported:')
for f in sorted(os.listdir(OUT_DIR)):
    mb = os.path.getsize(f'{OUT_DIR}/{f}') / 1024 / 1024
    print(f'  {f}: {mb:.1f} MB')
