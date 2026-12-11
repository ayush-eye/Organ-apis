import gc, io, json, os, threading
from pathlib import Path

import numpy as np
try:
    from ai_edge_litert.interpreter import Interpreter  # Render
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter  # local Windows
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from organ_config import ORGAN_REGISTRY as CONFIG

ROOT = Path(__file__).parent
# ORGANS=brain (or brain,lung) limits what this service serves
ORGANS = [o.strip() for o in os.getenv("ORGANS", ",".join(CONFIG)).split(",")]

app = FastAPI(title="Multi-organ prediction API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
cache, lock = {}, threading.Lock()


def resize(a, size=224):
    """Same bilinear resize as tf.image.resize (no antialiasing)."""
    for axis in (0, 1):
        n = a.shape[axis]
        pos = np.clip((np.arange(size) + 0.5) * n / size - 0.5, 0, n - 1)
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, n - 1)
        shape = [1, 1, 1]
        shape[axis] = size
        w = (pos - lo).reshape(shape).astype("float32")
        a = a.take(lo, axis) * (1 - w) + a.take(hi, axis) * w
    return a


def preprocess(data, mode):
    img = Image.open(io.BytesIO(data)).convert("L" if mode == "brain" else "RGB")
    a = np.asarray(img, dtype="float32")
    x = resize(a[..., None] if a.ndim == 2 else a)
    if mode == "brain":        # gray -> 3 channels, ImageNet mean/std
        x = (np.repeat(x, 3, axis=2) / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    elif mode == "mobilenet":  # -1..1
        x = x / 127.5 - 1.0
    elif mode == "rescale":    # 0..1
        x = x / 255.0
    elif mode == "caffe":      # keras resnet.preprocess_input
        x = x[..., ::-1] - [103.939, 116.779, 123.68]
    elif mode != "none":       # "none": the model rescales internally
        raise ValueError(f"Unknown preprocess mode: {mode}")
    return x[None].astype("float32")


def gate(state, u, q):
    return np.moveaxis(np.tensordot(u, state, axes=([1], [q])), 0, q)


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]])


def rz(t):
    return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])


def quantum(angles, weights):
    """NumPy version of the PennyLane circuit used in training."""
    n = len(angles)
    s = np.zeros([2] * n, dtype=complex)
    s[(0,) * n] = 1
    for q in range(n):
        s = gate(s, ry(angles[q]), q)
    for layer in weights:
        for q in range(n):
            phi, theta, omega = layer[q]
            s = gate(s, rz(omega) @ ry(theta) @ rz(phi), q)
        for c in range(n):  # CNOT ring
            t = (c + 1) % n
            idx = [slice(None)] * n
            idx[c] = 1
            s[tuple(idx)] = np.flip(s[tuple(idx)], t if t < c else t - 1).copy()
    p = np.abs(s) ** 2
    out = []
    for q in range(n):
        m = p.sum(axis=tuple(i for i in range(n) if i != q))
        out.append(m[0] - m[1])
    return np.array(out)


def infer(organ, x):
    if organ not in cache:
        cache.clear()  # keep only one model in RAM
        gc.collect()
        it = Interpreter(model_path=str(ROOT / "tflite" / f"{organ}.tflite"), num_threads=1)
        it.allocate_tensors()
        cache[organ] = it
    it = cache[organ]
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    y = it.get_tensor(it.get_output_details()[0]["index"])[0]
    if organ == "brain":  # quantum layer + final dense layers
        w = np.load(ROOT / "tflite" / "brain_head.npz")
        h = np.maximum(quantum(y, w["q"]) @ w["w1"] + w["b1"], 0)
        z = h @ w["w2"] + w["b2"]
        y = np.exp(z - z.max())
        y /= y.sum()
    return y


@app.get("/")
def home():
    return {"status": "ok", "models": ORGANS, "docs": "/docs"}


@app.post("/predict/{organ}")
def predict(organ: str, file: UploadFile = File(...)):
    if organ not in ORGANS:
        raise HTTPException(404, f"This service serves: {ORGANS}")
    cfg = CONFIG[organ]
    data = file.file.read(10_000_001)
    if len(data) > 10_000_000:
        raise HTTPException(413, "Image must be under 10 MB")
    mode = cfg["preprocess"]
    if mode == "auto":  # written by convert.py
        mode = json.loads((ROOT / "tflite" / "modes.json").read_text())[organ]
    try:
        x = preprocess(data, mode)
    except OSError:
        raise HTTPException(400, "Not a readable image")
    with lock:
        p = infer(organ, x)
    if len(p) != len(cfg["classes"]):
        raise HTTPException(500, f"Model has {len(p)} outputs, config has {len(cfg['classes'])}")
    i = int(np.argmax(p))
    return {"organ": organ, "display_name": cfg["display_name"],
            "modality": cfg["modality"], "prediction": cfg["classes"][i], "confidence": float(p[i]),
            "probabilities": {c: float(v) for c, v in zip(cfg["classes"], p)},
            "note": "Educational use only, not a medical diagnosis"}
