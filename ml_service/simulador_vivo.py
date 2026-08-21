"""
Simulador "en vivo": corre indefinidamente (pensado para su propio
contenedor, ver servicio `simulador` en docker-compose.yml) y va escribiendo
una lectura nueva cada pocos minutos, como si fueran sensores reales
reportando en tiempo real. Usa el mismo modelo de rutina que
generar_historico.py para que el comportamiento sea consistente.
"""
import time
from datetime import datetime

from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

from config import INFLUXDB_URL, INFLUXDB_TOKEN, INFLUXDB_ORG, INFLUXDB_BUCKET_SIM
from simulacion import SimuladorHogar, DOMINIOS

INTERVALO_SEGUNDOS = 300  # cada 5 minutos


def main():
    print(f"--- Simulador en vivo iniciado (intervalo {INTERVALO_SEGUNDOS}s, bucket '{INFLUXDB_BUCKET_SIM}') ---")
    client = InfluxDBClient(url=INFLUXDB_URL, token=INFLUXDB_TOKEN, org=INFLUXDB_ORG)
    write_api = client.write_api(write_options=SYNCHRONOUS)
    sim = SimuladorHogar()

    while True:
        ahora = datetime.utcnow()
        lecturas = sim.leer(ahora)
        puntos = [
            Point(entity_id)
            .tag("domain", DOMINIOS[entity_id])
            .tag("origen", "simulado")
            .field("value", float(valor))
            .time(ahora, WritePrecision.NS)
            for entity_id, valor in lecturas.items()
        ]
        try:
            write_api.write(bucket=INFLUXDB_BUCKET_SIM, org=INFLUXDB_ORG, record=puntos)
            print(f"[{ahora.isoformat()}] escritos {len(puntos)} puntos")
        except Exception as e:
            print(f"[{ahora.isoformat()}] ERROR escribiendo a InfluxDB: {e}")

        time.sleep(INTERVALO_SEGUNDOS)


if __name__ == "__main__":
    main()
