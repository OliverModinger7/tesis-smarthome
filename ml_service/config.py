import os

INFLUXDB_URL = os.environ.get("INFLUXDB_URL", "http://influxdb:8086")
INFLUXDB_TOKEN = os.environ["INFLUXDB_TOKEN"]
INFLUXDB_ORG = os.environ.get("INFLUXDB_ORG", "mi_home_assistant")
INFLUXDB_BUCKET_REAL = os.environ.get("INFLUXDB_BUCKET_REAL", "homeassistant_db")
INFLUXDB_BUCKET_SIM = os.environ.get("INFLUXDB_BUCKET_SIM", "simulacion_db")
