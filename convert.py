"""Run in Colab from this folder. Converts models/*.keras to tflite/ and checks the outputs."""
import json, tempfile
from pathlib import Path
import numpy as np
import pennylane as qml
import tensorflow as tf
from app import infer
from organ_config import ORGAN_REGISTRY


# Turn off training-only augmentation before models are loaded
for name in ["RandomFlip", "RandomRotation", "RandomZoom", "RandomContrast"]:
    getattr(tf.keras.layers, name).call = lambda self, inputs, *args, **kwargs: inputs

dev = qml.device("default.qubit", wires=6)

@qml.qnode(dev, interface="tf", diff_method="backprop")
def circuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(6), rotation="Y")
    for l in range(3):
        for q in range(6):
            qml.Rot(weights[l, q, 0], weights[l, q, 1], weights[l, q, 2], wires=q)
        for q in range(6):
            qml.CNOT(wires=[q, (q + 1) % 6])
    return [qml.expval(qml.PauliZ(i)) for i in range(6)]

@tf.keras.utils.register_keras_serializable(package="HQ2CL")
class PennyLaneQuantumLayer(tf.keras.layers.Layer):
    def __init__(self, n_qubits=6, n_layers=3, **kwargs):
        super().__init__(**kwargs)
        self.n_qubits, self.n_layers = n_qubits, n_layers

    def build(self, input_shape):
        self.quantum_weights = self.add_weight(name="quantum_weights", shape=(3, 6, 3))

    def call(self, inputs):
        outputs = []
        for s in inputs:  # plain loop, no tf.map_fn
            r = circuit(tf.cast(s, tf.float64), tf.cast(self.quantum_weights, tf.float64))
            outputs.append(tf.stack([tf.cast(v, tf.float32) for v in r]))
        return tf.stack(outputs)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 6)

Path("tflite").mkdir(exist_ok=True)
modes = {}
for organ, cfg in ORGAN_REGISTRY.items():
    try:
        model = tf.keras.models.load_model(Path("models") / organ / cfg["checkpoint"], compile=False)
        js = model.to_json()
        if "mixed_float16" in js:  # trained on GPU: rebuild as float32
            weights = model.get_weights()
            model = tf.keras.models.model_from_json(js.replace("mixed_float16", "float32"))
            model.set_weights(weights)
        mode = cfg["preprocess"]
        if mode == "auto":
            inside = '"Rescaling"' in js or "TrueDivide" in js
            if inside:
                mode = "none"
            elif organ == "liver":
                mode = "mobilenet"
            else:  # skin: 10 outputs = the shared training script, else /255
                mode = "caffe" if model.output_shape[-1] == 10 else "rescale"
            modes[organ] = mode
            Path("tflite/modes.json").write_text(json.dumps(modes))
        part = model
        if organ == "brain":
            part = tf.keras.Model(model.inputs, model.get_layer("scale_angles_pi").output)
            w1, b1 = model.get_layer("classifier_dense_16").get_weights()
            w2, b2 = model.get_layer("class_probabilities").get_weights()
            q = model.get_layer("pennylane_quantum_layer").get_weights()[0]
            np.savez("tflite/brain_head.npz", q=q, w1=w1, b1=b1, w2=w2, b2=b2)
        with tempfile.TemporaryDirectory() as d:
            part.export(d)
            Path(f"tflite/{organ}.tflite").write_bytes(
                tf.lite.TFLiteConverter.from_saved_model(d).convert())
        x = np.random.default_rng(0).uniform(0, 1, (1, 224, 224, 3)).astype("float32")
        if mode == "none":
            x *= 255
        diff = np.abs(model(x, training=False).numpy()[0] - infer(organ, x)).max()
        n = model.output_shape[-1]
        print(f"{organ}: preprocess={mode}, outputs={n}, config classes={len(cfg['classes'])}, "
              f"max difference={diff:.6f}", "OK" if diff < 1e-3 and n == len(cfg["classes"]) else "MISMATCH")
    except Exception as e:
        print(f"{organ}: FAILED -> {e}")
        raise
