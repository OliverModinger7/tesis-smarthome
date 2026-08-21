"""
API de inferencia: dado un evento de sensores, responde si corresponde o no
accionar un dispositivo, segun lo aprendido de la rutina del hogar.

Sirve varios modelos (ver modelos.py) bajo /predict/<modelo>. Cada modelo se
recarga solo si el archivo .pkl cambio en disco (mtime), asi que cuando
reentrenamiento_semanal.py promueve un modelo nuevo, la API lo empieza a
servir sin necesidad de reiniciarla -- es la parte de "se va reautomatizando
el hogar" sin intervencion manual.
"""
from __future__ import annotations

import os
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from modelos import FEATURES_BASE, MODELOS

app = Flask(__name__)

_modelos_cargados: dict = {}
_mtimes: dict = {}


def _cargar(nombre: str):
    cfg = MODELOS[nombre]
    if not os.path.exists(cfg["archivo"]):
        return None
    mtime = os.path.getmtime(cfg["archivo"])
    if nombre not in _modelos_cargados or _mtimes.get(nombre) != mtime:
        _modelos_cargados[nombre] = joblib.load(cfg["archivo"])
        _mtimes[nombre] = mtime
        print(f"[api] modelo '{nombre}' (re)cargado desde disco")
    return _modelos_cargados[nombre]


@app.route("/health", methods=["GET"])
def health():
    disponibles = {nombre: os.path.exists(cfg["archivo"]) for nombre, cfg in MODELOS.items()}
    return jsonify({"status": "ok", "modelos_disponibles": disponibles})


@app.route("/modelos", methods=["GET"])
def listar_modelos():
    return jsonify(
        {
            nombre: {"descripcion": cfg["descripcion"], "features_requeridas": FEATURES_BASE + cfg["medidas"]}
            for nombre, cfg in MODELOS.items()
        }
    )


@app.route("/predict/<nombre_modelo>", methods=["POST"])
def predict(nombre_modelo):
    if nombre_modelo not in MODELOS:
        return jsonify({"error": f"modelo desconocido: '{nombre_modelo}'", "disponibles": list(MODELOS.keys())}), 404

    modelo = _cargar(nombre_modelo)
    if modelo is None:
        return jsonify({"error": "modelo no entrenado todavia. Corre entrenamiento.py primero."}), 503

    cfg = MODELOS[nombre_modelo]
    data = request.get_json(force=True, silent=True) or {}
    ahora = datetime.now()

    fila = {
        "hora": data.get("hora", ahora.hour),
        "minuto": data.get("minuto", ahora.minute),
        "dia_semana": data.get("dia_semana", ahora.weekday()),
        "es_fin_de_semana": data.get("es_fin_de_semana", int(ahora.weekday() >= 5)),
    }
    faltantes = [m for m in cfg["medidas"] if m not in data]
    if faltantes:
        return (
            jsonify(
                {
                    "error": f"faltan sensores en el body: {faltantes}",
                    "features_requeridas": FEATURES_BASE + cfg["medidas"],
                }
            ),
            400,
        )
    for medida in cfg["medidas"]:
        fila[medida] = data[medida]

    try:
        features = FEATURES_BASE + cfg["medidas"]
        input_df = pd.DataFrame([fila])[features]
        prediccion = modelo.predict(input_df)[0]
        probabilidad = modelo.predict_proba(input_df).max()
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    resultado = int(prediccion)
    return jsonify(
        {
            "modelo": nombre_modelo,
            "dispositivo": cfg["target"],
            "accion": "encender" if resultado == 1 else "apagar",
            "valor_predicho": resultado,
            "probabilidad": round(float(probabilidad), 3),
            "timestamp": ahora.isoformat(),
        }
    )


if __name__ == "__main__":
    # host='0.0.0.0' es VITAL para que Docker exponga el servicio
    app.run(host="0.0.0.0", port=5000)
