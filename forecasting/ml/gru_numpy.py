"""Inférence du modèle GRU (.keras) en NumPy pur, sans TensorFlow.

Le modèle entraîné (GRU(reset_after=True) -> Dropout -> Dense linéaire) est relu
directement depuis l'archive .keras (config.json + model.weights.h5) avec h5py.
Utilisé automatiquement par ml.predict quand TensorFlow ne peut pas être importé
(paquet absent ou DLL bloquée par une politique de sécurité Windows).
"""
import io
import json
import zipfile

import h5py
import numpy as np


class GruDenseNumpy:
    """GRU une couche (tanh, porte sigmoïde, reset_after=True) + Dense linéaire."""

    def __init__(self, kernel, recurrent_kernel, bias, dense_kernel, dense_bias, units):
        self.kernel = np.asarray(kernel, dtype=np.float32)
        self.recurrent_kernel = np.asarray(recurrent_kernel, dtype=np.float32)
        self.bias = np.asarray(bias, dtype=np.float32)
        self.dense_kernel = np.asarray(dense_kernel, dtype=np.float32)
        self.dense_bias = np.asarray(dense_bias, dtype=np.float32)
        self.units = int(units)

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def _forward_one(self, seq):
        u = self.units
        # Projection d'entrée pour tous les pas de temps : (T, 3U), portes [z, r, h].
        x_proj = seq @ self.kernel + self.bias[0]
        rec_b = self.bias[1]
        h = np.zeros(u, dtype=np.float32)
        for t in range(seq.shape[0]):
            rec = h @ self.recurrent_kernel + rec_b
            z = self._sigmoid(x_proj[t, :u] + rec[:u])
            r = self._sigmoid(x_proj[t, u:2 * u] + rec[u:2 * u])
            hh = np.tanh(x_proj[t, 2 * u:] + r * rec[2 * u:])
            h = z * h + (1.0 - z) * hh
        return h @ self.dense_kernel + self.dense_bias

    def predict(self, x, verbose=0):
        """Comme Keras : x de forme (batch, T, features) -> (batch, horizon)."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x[None, ...]
        out = np.empty((x.shape[0], self.dense_bias.shape[0]), dtype=np.float32)
        for i in range(x.shape[0]):
            out[i] = self._forward_one(x[i])
        return out


def load_model_numpy(model_path):
    """Charge une archive .keras (GRU + Dense) et retourne un modèle avec .predict()."""
    with zipfile.ZipFile(model_path) as z:
        cfg = json.loads(z.read("config.json"))
        weights = z.read("model.weights.h5")

    layers = cfg["config"]["layers"]
    gru = next((l for l in layers if l["class_name"] == "GRU"), None)
    dense = [l for l in layers if l["class_name"] == "Dense"]
    if gru is None or not dense:
        raise ValueError("Architecture non gérée : couches GRU + Dense attendues.")
    gc, dc = gru["config"], dense[-1]["config"]
    if not gc.get("reset_after", True):
        raise ValueError("Seul reset_after=True est géré.")
    if gc.get("activation", "tanh") != "tanh" or gc.get("recurrent_activation", "sigmoid") != "sigmoid":
        raise ValueError("Activations du GRU non gérées.")
    if dc.get("activation", "linear") != "linear":
        raise ValueError("Seule une couche Dense linéaire est gérée.")
    units = int(gc["units"])

    with h5py.File(io.BytesIO(weights), "r") as f:
        groups = f["layers"]
        gru_key = next(k for k in groups if "cell" in groups[k])
        cell = groups[gru_key]["cell"]["vars"]
        kernel, recurrent_kernel, bias = cell["0"][:], cell["1"][:], cell["2"][:]
        dense_groups = [groups[k] for k in groups if k != gru_key and "vars" in groups[k]]
        if not dense_groups:
            raise ValueError("Poids de la couche Dense introuvables.")
        dv = dense_groups[0]["vars"]
        dense_kernel, dense_bias = dv["0"][:], dv["1"][:]

    if kernel.shape[1] != 3 * units or recurrent_kernel.shape != (units, 3 * units):
        raise ValueError("Forme des poids GRU inattendue.")
    return GruDenseNumpy(kernel, recurrent_kernel, bias, dense_kernel, dense_bias, units)
