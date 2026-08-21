"""
Registro central de los modelos de automatizacion: una sola fuente de verdad
para el target y las features de cada dispositivo, usada tanto por
entrenamiento.py (para entrenar con las columnas correctas) como por api.py
(para servir con las mismas columnas). Evita que entrenamiento y API queden
desincronizados entre si.
"""
import os

DIR_MODELOS = os.path.join(os.path.dirname(__file__), "modelos_entrenados")
os.makedirs(DIR_MODELOS, exist_ok=True)

# features comunes a todos los modelos, ademas de los sensores especificos
FEATURES_BASE = ["hora", "minuto", "dia_semana", "es_fin_de_semana"]

MODELOS = {
    "luz_dormitorio": {
        "descripcion": "Enciende la luz del dormitorio segun movimiento y luminosidad",
        "medidas": ["binary_sensor.movimiento_dormitorio", "sensor.luminosidad_sala"],
        "target": "light.luz_dormitorio",
        "archivo": os.path.join(DIR_MODELOS, "luz_dormitorio.pkl"),
    },
    "luz_cocina": {
        "descripcion": "Enciende la luz de la cocina segun movimiento y luminosidad",
        "medidas": ["binary_sensor.movimiento_cocina", "sensor.luminosidad_sala"],
        "target": "light.luz_cocina",
        "archivo": os.path.join(DIR_MODELOS, "luz_cocina.pkl"),
    },
    "enchufe_cocina": {
        "descripcion": "Uso de un electrodomestico de cocina en horario de comida",
        "medidas": ["binary_sensor.movimiento_cocina"],
        "target": "switch.enchufe_cocina",
        "archivo": os.path.join(DIR_MODELOS, "enchufe_cocina.pkl"),
    },
    "calefaccion_sala": {
        "descripcion": "Enciende la calefaccion de la sala segun temperatura",
        "medidas": ["sensor.temperatura_sala"],
        "target": "switch.calefaccion_sala",
        "archivo": os.path.join(DIR_MODELOS, "calefaccion_sala.pkl"),
    },
    "calefaccion_dormitorio": {
        "descripcion": "Enciende la calefaccion del dormitorio segun temperatura",
        "medidas": ["sensor.temperatura_dormitorio"],
        "target": "switch.calefaccion_dormitorio",
        "archivo": os.path.join(DIR_MODELOS, "calefaccion_dormitorio.pkl"),
    },
}


def features_de(nombre_modelo: str) -> list:
    return FEATURES_BASE + MODELOS[nombre_modelo]["medidas"]
