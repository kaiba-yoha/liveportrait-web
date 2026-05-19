"""
Quick validation: run the 4 ONNX models in sequence with onnxruntime (CPU)
to confirm shapes and values are sane before testing in browser.
"""
import numpy as np
import onnxruntime as ort
import os, time

ONNX = 'D:/Claude_Projects/liveportrait-web/onnx'

def load(name):
    path = f'{ONNX}/{name}.onnx'
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    mb = os.path.getsize(path) / 1024 / 1024
    print(f'Loaded {name} ({mb:.1f} MB)')
    print(f'  inputs:  {[i.name + str(i.shape) for i in sess.get_inputs()]}')
    print(f'  outputs: {[o.name + str(o.shape) for o in sess.get_outputs()]}')
    return sess

print('=== Loading models ===')
F = load('appearance_feature_extractor')
M = load('motion_extractor')
W = load('warping_module')
G = load('spade_generator')

print('\n=== Running pipeline ===')
dummy_img = (np.random.rand(1, 3, 256, 256) * 0.5 + 0.25).astype(np.float32)

# F
t0 = time.time()
f_out = F.run(None, {'source_img': dummy_img})
print(f'F: feature_3d {f_out[0].shape}  ({time.time()-t0:.2f}s)')

# M on source
t0 = time.time()
m_src = M.run(None, {'driving_img': dummy_img})
pitch, yaw, roll, t, exp, scale, kp = m_src
print(f'M(src): pitch{pitch.shape} yaw{yaw.shape} roll{roll.shape} t{t.shape} exp{exp.shape} scale{scale.shape} kp{kp.shape}  ({time.time()-t0:.2f}s)')

# M on driving (same dummy)
m_drv = M.run(None, {'driving_img': dummy_img})
d_pitch, d_yaw, d_roll, d_t, d_exp, d_scale, d_kp = m_drv

# --- JS keypoint math replicated in numpy ---
def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def headpose_to_degree(pred):
    if pred.shape[-1] == 66:
        sm = softmax(pred)
        return (sm * np.arange(66)).sum(axis=-1) * 3 - 97.5
    return pred.squeeze(-1)

def rotation_matrix(p, y, r):
    PI = np.pi
    px, py_, pz = p/180*PI, y/180*PI, r/180*PI
    Rx = np.array([[1,0,0],[0,np.cos(px),-np.sin(px)],[0,np.sin(px),np.cos(px)]])
    Ry = np.array([[np.cos(py_),0,np.sin(py_)],[0,1,0],[-np.sin(py_),0,np.cos(py_)]])
    Rz = np.array([[np.cos(pz),-np.sin(pz),0],[np.sin(pz),np.cos(pz),0],[0,0,1]])
    return (Rz @ Ry @ Rx).T

p_deg = float(headpose_to_degree(pitch)[0])
y_deg = float(headpose_to_degree(yaw)[0])
r_deg = float(headpose_to_degree(roll)[0])
R_s = rotation_matrix(p_deg, y_deg, r_deg)

# x_s = scale * (kp @ R_s + exp) + t  (tz=0)
kp_3d  = kp[0].reshape(21, 3)
exp_3d = exp[0].reshape(21, 3)
x_s = kp_3d @ R_s + exp_3d
x_s *= scale[0, 0]
x_s[:, 0] += t[0, 0]
x_s[:, 1] += t[0, 1]
print(f'x_s (source kp transformed): shape={x_s.shape} min={x_s.min():.3f} max={x_s.max():.3f}')

# Driving kp
d_p_deg = float(headpose_to_degree(d_pitch)[0])
d_y_deg = float(headpose_to_degree(d_yaw)[0])
d_r_deg = float(headpose_to_degree(d_roll)[0])
R_d = rotation_matrix(d_p_deg, d_y_deg, d_r_deg)
d_kp_3d  = d_kp[0].reshape(21, 3)
d_exp_3d = d_exp[0].reshape(21, 3)
x_d = kp_3d @ R_d + d_exp_3d   # use SOURCE canonical kp, DRIVING rotation+exp
x_d *= scale[0, 0]              # SOURCE scale
x_d[:, 0] += d_t[0, 0]
x_d[:, 1] += d_t[0, 1]
print(f'x_d (driving kp):             shape={x_d.shape} min={x_d.min():.3f} max={x_d.max():.3f}')

# W
t0 = time.time()
feature_3d = f_out[0]
w_out = W.run(None, {
    'feature_3d': feature_3d,
    'kp_source':  x_s[np.newaxis].astype(np.float32),
    'kp_driving': x_d[np.newaxis].astype(np.float32),
})
print(f'W: warped_feature {w_out[0].shape}  occ {w_out[1].shape}  ({time.time()-t0:.2f}s)')

# G
t0 = time.time()
g_out = G.run(None, {'warped_feature': w_out[0]})
out = g_out[0]
print(f'G: output_img {out.shape}  min={out.min():.3f} max={out.max():.3f}  ({time.time()-t0:.2f}s)')

# Save output as PNG
try:
    from PIL import Image
    img = (out[0].transpose(1, 2, 0).clip(0, 1) * 255).astype(np.uint8)
    Image.fromarray(img).save('D:/Claude_Projects/liveportrait-web/test_output.png')
    print('Saved test_output.png')
except ImportError:
    print('(PIL not available, skipping PNG save)')

print('\n[PASS] Pipeline validation complete')
