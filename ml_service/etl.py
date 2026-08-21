"""
ETL: extrae mediciones desde InfluxDB, limpia y estructura un DataFrame listo
para entrenar. La logica de pivot (quitar los tags que difieren por medicion
ANTES de pivotear, si no cada measurement queda en su propia tabla y nunca
se unen las columnas por _time) esta centralizada aca para no repetirla, ni
el bug, en cada script que la necesite.
"""
from __future__ import annotations

import pandas as pd
from influxdb_client import InfluxDBClient

from config import INFLUXDB_URL, INFLUXDB_TOKEN, INFLUXDB_ORG


def extraer_dataset(bucket: str, medidas: list, dias: int = 90) -> pd.DataFrame:
    """Devuelve un DataFrame con una fila por timestamp y una columna por
    medicion, mas columnas de tiempo derivadas (hora, minuto, dia_semana,
    es_fin_de_semana). Filas con algun NaN en las mediciones pedidas se
    descartan (evita entrenar con lecturas incompletas)."""
    client = InfluxDBClient(url=INFLUXDB_URL, token=INFLUXDB_TOKEN, org=INFLUXDB_ORG)
    filtro_medidas = " or ".join(f'r["_measurement"] == "{m}"' for m in medidas)
    query = f'''
    from(bucket: "{bucket}")
      |> range(start: -{dias}d)
      |> filter(fn: (r) => {filtro_medidas})
      |> filter(fn: (r) => r["_field"] == "value")
      |> drop(columns: ["_start", "_stop", "host", "domain", "origen"])
      |> pivot(rowKey:["_time"], columnKey: ["_measurement"], valueColumn: "_value")
    '''
    resultado = client.query_api().query_data_frame(org=INFLUXDB_ORG, query=query)
    if isinstance(resultado, list):
        df = pd.concat(resultado, ignore_index=True) if resultado else pd.DataFrame()
    else:
        df = resultado

    if df.empty:
        return df

    df = df.drop(columns=[c for c in ("result", "table", "_field") if c in df.columns])
    presentes = [m for m in medidas if m in df.columns]
    df = df.dropna(subset=presentes)
    df = df.drop_duplicates(subset=["_time"])

    df["_time"] = pd.to_datetime(df["_time"])
    df = df.sort_values("_time").reset_index(drop=True)
    df["hora"] = df["_time"].dt.hour
    df["minuto"] = df["_time"].dt.minute
    df["dia_semana"] = df["_time"].dt.dayofweek
    df["es_fin_de_semana"] = (df["dia_semana"] >= 5).astype(int)
    return df


def split_temporal(df: pd.DataFrame, frac_test: float = 0.2):
    """Split cronologico, NO aleatorio: son series de tiempo, un split
    aleatorio (train_test_split de sklearn con shuffle) filtraria
    informacion del futuro hacia el set de entrenamiento. Se entrena con el
    tramo mas viejo y se evalua con el mas nuevo, como pasaria en produccion."""
    corte = int(len(df) * (1 - frac_test))
    return df.iloc[:corte].copy(), df.iloc[corte:].copy()
