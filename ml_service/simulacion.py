"""
Modelo de simulacion de un hogar habitado.

Rutina modelada como una serie de "picos de actividad" (curvas gaussianas)
centrados en los momentos del dia que describe una rutina humana real:
despertar, salida a trabajar, almuerzo (a veces en casa, a veces no),
vuelta a casa, cena y hora de dormir. Cada dia esos horarios varian un poco
(normal(mu, sigma)) y son distintos entre dia laboral y fin de semana -- no
es una tabla de horarios fija, es una rutina con variabilidad real.

Las decisiones de los dispositivos (targets) tambien son probabilisticas,
no reglas fijas de si/no: una persona no siempre prende la luz al oscurecer
ni siempre apaga la calefaccion a tiempo. Eso es intencional: si el target
fuera 100% determinista, un RandomForest lo aprende trivialmente (accuracy
100%) y no demuestra nada. Con ruido de comportamiento, el modelo tiene que
aprender el patron real, no memorizar una regla.

Catalogo de dispositivos simulados (bucket separado: no colisionan con las
2 luces WiZ reales que viven en homeassistant_db):

  binary_sensor.movimiento_sala
  binary_sensor.movimiento_dormitorio
  binary_sensor.movimiento_cocina
  binary_sensor.movimiento_pasillo
  sensor.luminosidad_exterior
  sensor.luminosidad_sala
  sensor.temperatura_sala
  sensor.temperatura_dormitorio
  light.luz_dormitorio           (target)
  light.luz_cocina               (target)
  switch.enchufe_cocina          (target: uso de un electrodomestico en horario de comida)
  switch.calefaccion_sala        (target)
  switch.calefaccion_dormitorio  (target)
"""
from __future__ import annotations

import math
import random
from datetime import datetime

UMBRAL_LUX_OSCURO = 120.0   # por debajo de esto se considera "oscuro"
UMBRAL_TEMP_FRIO = 19.0     # por debajo de esto se considera "hace frio"

# probabilidad de que el target "correcto" efectivamente ocurra, y de que
# ocurra por error cuando no correspondia (imperfeccion humana)
P_ACCION_SI_CORRESPONDE = 0.92
P_ACCION_SI_NO_CORRESPONDE = 0.04


def es_fin_de_semana(fecha: datetime) -> bool:
    return fecha.weekday() >= 5  # 5=sabado, 6=domingo


def _bump(hora: float, centro: float, ancho: float, amplitud: float) -> float:
    """Curva gaussiana de actividad centrada en 'centro' horas. Evalua tambien
    corrida +/-24h para que los picos cerca de medianoche no se corten."""
    mejor = 0.0
    for offset in (-24.0, 0.0, 24.0):
        x = (hora - (centro + offset)) / ancho
        mejor = max(mejor, amplitud * math.exp(-0.5 * x * x))
    return mejor


def _hora_decimal(fecha: datetime) -> float:
    return fecha.hour + fecha.minute / 60.0 + fecha.second / 3600.0


class RutinaDiaria:
    """Horarios de la rutina para un dia concreto, con variacion aleatoria
    dia a dia (cada instancia se crea una sola vez por fecha, ver
    SimuladorHogar._rutina)."""

    def __init__(self, fecha: datetime):
        self.fin_de_semana = es_fin_de_semana(fecha)

        if self.fin_de_semana:
            self.hora_despertar = max(5.5, random.gauss(8.5, 0.8))
            self.hora_dormir = min(26.5, random.gauss(24.0, 0.7))
            self.trabaja_fuera = False
            # salida corta opcional (paseo/compras) por la tarde
            self.hay_salida_corta = random.random() < 0.5
            self.salida_corta_inicio = random.gauss(15.5, 1.2)
            self.salida_corta_fin = self.salida_corta_inicio + random.uniform(1.5, 3.5)
            self.almuerza_en_casa = random.random() < 0.9
        else:
            self.hora_despertar = max(5.0, random.gauss(6.7, 0.4))
            self.hora_dormir = min(25.0, random.gauss(22.8, 0.5))
            self.trabaja_fuera = True
            self.hora_salida = self.hora_despertar + random.uniform(0.7, 1.4)
            self.almuerza_en_casa = random.random() < 0.25  # la mayoria almuerza fuera
            self.hora_vuelta = max(self.hora_salida + 5, random.gauss(18.4, 0.6))

        self.hora_almuerzo = random.gauss(13.0, 0.5)
        self.duracion_almuerzo = random.uniform(0.7, 1.3)
        self.hora_cena = random.gauss(20.1, 0.5)

    def en_casa(self, hora: float) -> bool:
        if hora < self.hora_despertar or hora > self.hora_dormir:
            return True  # durmiendo
        if self.fin_de_semana:
            if self.hay_salida_corta and self.salida_corta_inicio <= hora <= self.salida_corta_fin:
                return False
            return True
        # dia laboral: fuera entre hora_salida y hora_vuelta, salvo almuerzo en casa
        if hora < self.hora_salida or hora > self.hora_vuelta:
            return True
        if self.almuerza_en_casa and self.hora_almuerzo <= hora <= self.hora_almuerzo + self.duracion_almuerzo:
            return True
        return False

    def despierto(self, hora: float) -> bool:
        return self.hora_despertar <= hora <= self.hora_dormir


def luminosidad_exterior(fecha: datetime) -> float:
    """Curva solar suave: oscuro de noche, pico al mediodia, con nubes aleatorias."""
    h = _hora_decimal(fecha)
    amanecer, atardecer = 6.0, 18.3
    if h < amanecer - 0.5 or h > atardecer + 0.5:
        base = random.uniform(0.0, 3.0)
    else:
        centro = (amanecer + atardecer) / 2
        ancho = (atardecer - amanecer) / 2
        x = max(-1.0, min(1.0, (h - centro) / ancho))
        base = 20000.0 * math.cos(x * math.pi / 2) ** 1.5
    nublado = random.random() < 0.25
    factor_nube = random.uniform(0.15, 0.5) if nublado else 1.0
    ruido = random.uniform(0.92, 1.08)
    return max(0.0, base * factor_nube * ruido)


def temperatura_ambiente(fecha: datetime, base_dia: float) -> float:
    h = _hora_decimal(fecha)
    variacion = 5.0 * math.sin((h - 9.0) / 24.0 * 2 * math.pi)
    return base_dia + variacion + random.uniform(-0.4, 0.4)


def _bernoulli_con_ruido(corresponde: bool) -> int:
    p = P_ACCION_SI_CORRESPONDE if corresponde else P_ACCION_SI_NO_CORRESPONDE
    return int(random.random() < p)


class SimuladorHogar:
    def __init__(self, seed: int | None = None):
        if seed is not None:
            random.seed(seed)
        self._rutina_cache: dict[str, RutinaDiaria] = {}
        self._temp_base_dia: dict[str, float] = {}

    def _clave(self, fecha: datetime) -> str:
        return fecha.strftime("%Y-%m-%d")

    def _rutina(self, fecha: datetime) -> RutinaDiaria:
        clave = self._clave(fecha)
        if clave not in self._rutina_cache:
            self._rutina_cache[clave] = RutinaDiaria(fecha)
            self._temp_base_dia[clave] = random.uniform(19.0, 23.0)
        return self._rutina_cache[clave]

    def _picos_por_habitacion(self, hora: float, rutina: RutinaDiaria) -> dict:
        """Intensidad de actividad (0-1 aprox) por habitacion, sumando los
        picos de cada momento de la rutina que involucra esa habitacion."""
        picos = {"dormitorio": 0.0, "pasillo": 0.0, "cocina": 0.0, "sala": 0.0}

        # despertar: dormitorio + pasillo (transito) + cocina (desayuno)
        picos["dormitorio"] += _bump(hora, rutina.hora_despertar, 0.35, 0.85)
        picos["pasillo"] += _bump(hora, rutina.hora_despertar, 0.3, 0.5)
        picos["cocina"] += _bump(hora, rutina.hora_despertar + 0.3, 0.35, 0.55)

        if rutina.fin_de_semana:
            if rutina.hay_salida_corta:
                picos["pasillo"] += _bump(hora, rutina.salida_corta_inicio, 0.2, 0.55)
                picos["pasillo"] += _bump(hora, rutina.salida_corta_fin, 0.2, 0.55)
            # fin de semana: mas presencia relajada en sala durante el dia
            picos["sala"] += _bump(hora, 16.0, 4.0, 0.35)
        else:
            picos["pasillo"] += _bump(hora, rutina.hora_salida, 0.2, 0.6)
            picos["pasillo"] += _bump(hora, rutina.hora_vuelta, 0.25, 0.7)
            picos["sala"] += _bump(hora, (rutina.hora_vuelta + rutina.hora_dormir) / 2, 2.2, 0.45)

        # almuerzo: pico fuerte en cocina si almuerza en casa
        if rutina.almuerza_en_casa:
            picos["cocina"] += _bump(hora, rutina.hora_almuerzo, 0.4, 0.85)
            picos["sala"] += _bump(hora, rutina.hora_almuerzo + 0.6, 0.4, 0.3)

        # cena: pico en cocina + sala
        picos["cocina"] += _bump(hora, rutina.hora_cena, 0.4, 0.8)
        picos["sala"] += _bump(hora, rutina.hora_cena + 0.7, 0.6, 0.4)

        # previo a dormir: dormitorio + pasillo
        picos["dormitorio"] += _bump(hora, rutina.hora_dormir, 0.4, 0.8)
        picos["pasillo"] += _bump(hora, rutina.hora_dormir, 0.3, 0.35)

        return picos

    def leer(self, fecha: datetime) -> dict:
        rutina = self._rutina(fecha)
        h = _hora_decimal(fecha)
        en_casa = rutina.en_casa(h)
        despierto = rutina.despierto(h)

        picos = self._picos_por_habitacion(h, rutina)
        base = 0.03  # ruido de fondo: movimiento espurio / mascotas / etc.

        def mover(habitacion: str) -> int:
            if not en_casa:
                return 0
            if not despierto:
                return int(random.random() < 0.01)  # eventos nocturnos ocasionales
            prob = min(0.97, base + picos[habitacion])
            return int(random.random() < prob)

        mov_dormitorio = mover("dormitorio")
        mov_pasillo = mover("pasillo")
        mov_cocina = mover("cocina")
        mov_sala = mover("sala")

        lux_ext = luminosidad_exterior(fecha)
        lux_sala = lux_ext * random.uniform(0.35, 0.55) + random.uniform(0, 5)

        temp_base = self._temp_base_dia[self._clave(fecha)]
        temp_sala = temperatura_ambiente(fecha, temp_base)
        temp_dormitorio = temperatura_ambiente(fecha, temp_base - 0.7)

        # --- targets: reglas "correctas" + ruido de comportamiento humano ---
        cerca_de_comida = (
            abs(h - rutina.hora_almuerzo) < 0.6 if rutina.almuerza_en_casa else False
        ) or abs(h - rutina.hora_cena) < 0.6

        luz_dormitorio = _bernoulli_con_ruido(en_casa and mov_dormitorio and lux_sala < UMBRAL_LUX_OSCURO)
        luz_cocina = _bernoulli_con_ruido(en_casa and mov_cocina and lux_sala < UMBRAL_LUX_OSCURO)
        enchufe_cocina = _bernoulli_con_ruido(en_casa and mov_cocina and cerca_de_comida)
        calefaccion_sala = _bernoulli_con_ruido(en_casa and temp_sala < UMBRAL_TEMP_FRIO)
        calefaccion_dormitorio = _bernoulli_con_ruido(en_casa and temp_dormitorio < UMBRAL_TEMP_FRIO)

        return {
            "binary_sensor.movimiento_sala": mov_sala,
            "binary_sensor.movimiento_dormitorio": mov_dormitorio,
            "binary_sensor.movimiento_cocina": mov_cocina,
            "binary_sensor.movimiento_pasillo": mov_pasillo,
            "sensor.luminosidad_exterior": round(lux_ext, 1),
            "sensor.luminosidad_sala": round(lux_sala, 1),
            "sensor.temperatura_sala": round(temp_sala, 2),
            "sensor.temperatura_dormitorio": round(temp_dormitorio, 2),
            "light.luz_dormitorio": luz_dormitorio,
            "light.luz_cocina": luz_cocina,
            "switch.enchufe_cocina": enchufe_cocina,
            "switch.calefaccion_sala": calefaccion_sala,
            "switch.calefaccion_dormitorio": calefaccion_dormitorio,
        }


DOMINIOS = {
    "binary_sensor.movimiento_sala": "binary_sensor",
    "binary_sensor.movimiento_dormitorio": "binary_sensor",
    "binary_sensor.movimiento_cocina": "binary_sensor",
    "binary_sensor.movimiento_pasillo": "binary_sensor",
    "sensor.luminosidad_exterior": "sensor",
    "sensor.luminosidad_sala": "sensor",
    "sensor.temperatura_sala": "sensor",
    "sensor.temperatura_dormitorio": "sensor",
    "light.luz_dormitorio": "light",
    "light.luz_cocina": "light",
    "switch.enchufe_cocina": "switch",
    "switch.calefaccion_sala": "switch",
    "switch.calefaccion_dormitorio": "switch",
}
