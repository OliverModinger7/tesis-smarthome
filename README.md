# tesis-smarthome

Sistema de automatización de hogar con aprendizaje automático (RandomForest),
desarrollado como proyecto de tesis. Simula el uso cotidiano de un hogar
inteligente (rutina de movimiento, luminosidad, temperatura y uso de
dispositivos), entrena modelos que aprenden esa rutina y sirve una API de
inferencia que decide si corresponde accionar cada dispositivo.

## Estructura

```
tesis-smarthome/
├── docker-compose.yml       # orquestación de todos los servicios
├── .env.example             # variables de entorno esperadas (copiar a .env)
├── grafana/provisioning/    # datasources + dashboard de Grafana (por archivo)
├── homeassistant/config/    # configuración de Home Assistant (ver nota abajo)
└── ml_service/
    ├── simulacion.py        # modelo de rutina humana (picos de actividad por horario)
    ├── generar_historico.py # genera un histórico de datos simulados (batch)
    ├── simulador_vivo.py    # simulador que escribe datos "en vivo" cada 5 min
    ├── etl.py                # extracción + limpieza de InfluxDB -> DataFrame
    ├── modelos.py            # registro central: target/features/archivo por modelo
    ├── entrenamiento.py      # entrena y promueve modelos (champion/challenger)
    ├── api.py                 # API de inferencia (POST /predict/<modelo>)
    ├── Dockerfile
    └── requirements.txt
```

## Servicios (docker-compose.yml)

| Servicio | Rol |
|---|---|
| `homeassistant` | Home Assistant real (integración física con dispositivos) |
| `postgres` | recorder de Home Assistant (historial de estados) |
| `influxdb` | series de tiempo: datos reales de HA + datos simulados (bucket separado) |
| `grafana` | dashboards (provisionados por archivo, ver `grafana/provisioning/`) |
| `mosquitto` | broker MQTT |
| `ml_service` (`core_ia`) | API de inferencia (`api.py`), siempre arriba |
| `simulador` | genera datos simulados en vivo |
| `entrenador` | contenedor donde corre `entrenamiento.py` (disparado por Jenkins, ver abajo) |

> Este repo versiona la configuración (infraestructura como código). Los
> directorios de datos/estado del despliegue real (`pgdata/`, volúmenes de
> InfluxDB/Grafana) **no** están acá: son específicos de la máquina donde
> corre el stack y contienen credenciales/datos personales.

## Configuración de Home Assistant

`homeassistant/config/` incluye `configuration.yaml`, `automations.yaml`,
`scripts.yaml`, `scenes.yaml`, `blueprints/` y `themes/`.

**A propósito NO están versionados** (ver `.gitignore`):
- `secrets.yaml` — credenciales reales (token de InfluxDB, password de
  Postgres). Copiar `secrets.yaml.example` como `secrets.yaml` y completar.
- `.storage/` y `.cloud/` — tokens de autenticación internos de HA / Nabu Casa.
- `home-assistant_v2.db*` y `*.log*` — base de datos y logs, no son config.
- `custom_components/` y `www/` — código de terceros instalado vía HACS
  (~52 MB), se reinstala solo desde HACS, no es código propio del proyecto.

## Uso

```bash
cp .env.example .env   # completar con las credenciales reales
docker compose up -d --build
```

Generar histórico simulado y entrenar el primer modelo:

```bash
docker exec core_ia python generar_historico.py 90 10
docker exec core_ia python entrenamiento.py
```

Probar la API:

```bash
curl -X POST http://localhost:5000/predict/luz_dormitorio \
  -H "Content-Type: application/json" \
  -d '{"binary_sensor.movimiento_dormitorio":1,"sensor.luminosidad_sala":10}'
```

## Reentrenamiento semanal (Jenkins)

El reentrenamiento no corre en un loop interno: lo dispara un job de Jenkins
(`reentrenamiento-semanal-hogar`, cron semanal) que ejecuta
`docker exec entrenador_hogar python entrenamiento.py`. Cada ciclo evalúa el
modelo nuevo (challenger) contra el que está en producción (champion) sobre
el mismo holdout cronológico y solo lo reemplaza si iguala o mejora — las
métricas de cada ciclo quedan en InfluxDB (`ml_metrics`) y se grafican en el
dashboard de Grafana.
