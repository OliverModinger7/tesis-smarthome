"""
Genera un historico de datos simulados (rutina de un hogar habitado) y lo
escribe de una sola vez en InfluxDB, bucket de simulacion (separado del
bucket con los datos reales de Home Assistant).

Uso:
    python generar_historico.py [dias_atras] [intervalo_minutos]

Por defecto: 90 dias hacia atras, una lectura cada 10 minutos.
"""
import sys
from datetime import datetime, timedelta

from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

from config import INFLUXDB_URL, INFLUXDB_TOKEN, INFLUXDB_ORG, INFLUXDB_BUCKET_SIM
from simulacion import SimuladorHogar, DOMINIOS

LOTE = 5000  # puntos por escritura a Influx


def generar(dias: int, intervalo_minutos: int):
    print(f"--- Generando {dias} dias de historico simulado (cada {intervalo_minutos} min) ---")

    client = InfluxDBClient(url=INFLUXDB_URL, token=INFLUXDB_TOKEN, org=INFLUXDB_ORG)
    write_api = client.write_api(write_options=SYNCHRONOUS)
    sim = SimuladorHogar()

    fin = datetime.utcnow().replace(second=0, microsecond=0)
    inicio = fin - timedelta(days=dias)

    puntos = []
    total = 0
    t = inicio
    while t <= fin:
        lecturas = sim.leer(t)
        for entity_id, valor in lecturas.items():
            puntos.append(
                Point(entity_id)
                .tag("domain", DOMINIOS[entity_id])
                .tag("origen", "simulado")
                .field("value", float(valor))
                .time(t, WritePrecision.NS)
            )
        if len(puntos) >= LOTE:
            write_api.write(bucket=INFLUXDB_BUCKET_SIM, org=INFLUXDB_ORG, record=puntos)
            total += len(puntos)
            print(f"  escritos {total} puntos... ({t.isoformat()})")
            puntos = []
        t += timedelta(minutes=intervalo_minutos)

    if puntos:
        write_api.write(bucket=INFLUXDB_BUCKET_SIM, org=INFLUXDB_ORG, record=puntos)
        total += len(puntos)

    print(f"Listo: {total} puntos escritos en bucket '{INFLUXDB_BUCKET_SIM}'.")


if __name__ == "__main__":
    dias = int(sys.argv[1]) if len(sys.argv) > 1 else 90
    intervalo = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    generar(dias, intervalo)
