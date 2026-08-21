"""
Entrena (o reentrena) los modelos de automatizacion del hogar a partir de los
datos simulados en InfluxDB. Pensado para correr semanalmente (ver
reentrenamiento_semanal.py): cada corrida es un ciclo challenger vs champion
-- se entrena un modelo nuevo (challenger) y solo se promueve a produccion
(sobreescribe el .pkl que sirve la API) si iguala o mejora al modelo que ya
esta desplegado (champion), evaluados ambos sobre el mismo holdout
cronologico. Asi el sistema se va "reautomatizando" con la rutina mas
reciente sin arriesgar una regresion.

Las metricas de cada ciclo se escriben de vuelta a InfluxDB (measurement
"ml_metrics") para poder graficar en Grafana como evoluciona el aprendizaje
semana a semana -- ese es el resultado central de la tesis.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

import joblib
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from config import INFLUXDB_URL, INFLUXDB_TOKEN, INFLUXDB_ORG, INFLUXDB_BUCKET_SIM
from etl import extraer_dataset, split_temporal
from modelos import MODELOS, FEATURES_BASE

DIAS_HISTORICO = 90


def _evaluar(modelo, X, y) -> dict | None:
    if modelo is None or len(X) == 0:
        return None
    pred = modelo.predict(X)
    return {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
    }


def _registrar_metricas(nombre_modelo: str, metricas: dict, n_muestras: int, promovido: bool):
    client = InfluxDBClient(url=INFLUXDB_URL, token=INFLUXDB_TOKEN, org=INFLUXDB_ORG)
    write_api = client.write_api(write_options=SYNCHRONOUS)
    punto = (
        Point("ml_metrics")
        .tag("modelo", nombre_modelo)
        .field("accuracy", float(metricas["accuracy"]))
        .field("f1", float(metricas["f1"]))
        .field("n_muestras", int(n_muestras))
        .field("promovido", int(promovido))
        .time(datetime.now(timezone.utc), WritePrecision.NS)
    )
    write_api.write(bucket=INFLUXDB_BUCKET_SIM, org=INFLUXDB_ORG, record=punto)


def entrenar(nombre_modelo: str) -> dict | None:
    cfg = MODELOS[nombre_modelo]
    print(f"\n=== {nombre_modelo}: {cfg['descripcion']} ===")

    df = extraer_dataset(INFLUXDB_BUCKET_SIM, cfg["medidas"] + [cfg["target"]], dias=DIAS_HISTORICO)
    columnas_necesarias = FEATURES_BASE + cfg["medidas"] + [cfg["target"]]
    faltantes = [c for c in columnas_necesarias if not df.empty and c not in df.columns]
    if df.empty or faltantes:
        print(f"  sin datos suficientes (columnas faltantes: {faltantes or 'todas'}). Se omite.")
        return None

    features = FEATURES_BASE + cfg["medidas"]
    train, test = split_temporal(df, frac_test=0.2)
    X_train, y_train = train[features], train[cfg["target"]]
    X_test, y_test = test[features], test[cfg["target"]]

    if len(X_train) < 50 or len(X_test) < 10:
        print(f"  muy pocos datos (train={len(X_train)}, test={len(X_test)}). Se omite.")
        return None

    challenger = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
    challenger.fit(X_train, y_train)
    metricas_challenger = _evaluar(challenger, X_test, y_test)

    champion = joblib.load(cfg["archivo"]) if os.path.exists(cfg["archivo"]) else None
    metricas_champion = _evaluar(champion, X_test, y_test)

    promovido = metricas_champion is None or metricas_challenger["f1"] >= metricas_champion["f1"]

    print(f"  muestras: train={len(X_train)} test={len(X_test)}")
    print(f"  challenger: accuracy={metricas_challenger['accuracy']:.3f} f1={metricas_challenger['f1']:.3f}")
    if metricas_champion:
        print(f"  champion actual: accuracy={metricas_champion['accuracy']:.3f} f1={metricas_champion['f1']:.3f}")
    else:
        print("  no habia champion previo (primer entrenamiento)")
    print(f"  -> {'PROMOVIDO a produccion' if promovido else 'se mantiene el champion actual'}")

    if promovido:
        joblib.dump(challenger, cfg["archivo"])

    _registrar_metricas(nombre_modelo, metricas_challenger, len(X_test), promovido)
    return metricas_challenger


def entrenar_todos():
    print(f"--- Ciclo de entrenamiento: {datetime.now(timezone.utc).isoformat()} ---")
    for nombre in MODELOS:
        try:
            entrenar(nombre)
        except Exception as e:
            print(f"  ERROR entrenando '{nombre}': {e}")
    print("\n--- Ciclo de entrenamiento finalizado ---")


if __name__ == "__main__":
    entrenar_todos()
