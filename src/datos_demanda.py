"""Datos del visualizador de demanda (historia #4, tareas #39, #40 y #41).

Aquí está todo lo que el visualizador hace con los datos, sin nada de la
interfaz, para poder probarlo sin abrir ventanas:

- #39 Obtención de datos: leer el CSV con la demanda real y la programada,
  crear la ventana temporal a partir de sus pasos y generar para esa ventana
  la curva prevista con el modelo que elija el usuario.
- #40 Gráfico de demanda: agregar cada curva a la granularidad elegida para
  su gráfica.
- #41 Valores de demanda: resumen de cada curva en la ventana (media, máxima
  y mínima), desvíos de la prevista y la programada respecto a la real, y
  valores de las tres curvas en un instante.
- #42 Ausencia de datos: tramos sin dato de cada curva y el aviso que se
  muestra al usuario. Si el CSV no trae la columna Programada, se carga
  igual y se avisa.

La columna `Prevista` del CSV es la previsión de REE y no se usa: la curva
prevista la genera el modelo predictivo, como piden los requisitos.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import cargar_csv
from src.prediccion import calcular_metricas, generar_curva_prevista, paso_de
from src.purificacion import contar_inexistentes, purificar_serie

COLUMNAS_NECESARIAS = ("Hora", "Real")
COLUMNA_PROGRAMADA = "Programada"
DIAS_VENTANA_POR_DEFECTO = 7
HISTORIA_POR_DEFECTO = pd.Timedelta(days=7)
FORMATO_FECHA = "%Y-%m-%d %H:%M"
NOMBRES_CURVAS = {"real": "Real", "programada": "Programada", "prevista": "Prevista"}
COLUMNAS_VALORES = ("Curva", "Media (MW)", "Máxima (MW)", "Hora de la máxima", "Mínima (MW)", "Hora de la mínima")


def numero(valor: float, decimales: int = 0) -> str:
    """Número con coma decimal y espacio de miles, como en el resto de la interfaz."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", " ").replace(".", ",")


# --------------------------------------------------------------------------
# Tarea #39: obtención de datos
# --------------------------------------------------------------------------

@dataclass
class DatosDemanda:
    """Demanda real y programada leída de un CSV.

    `real` y `programada` son las series tal y como vienen, sobre una rejilla
    regular: los huecos y los valores imposibles (<= 0 MW, como la programada
    a 0 en el cambio de hora) quedan como NaN y se ven como cortes en la
    gráfica. `historia` es la demanda real ya limpia (atípicos e inexistentes
    interpolados), que es lo que recibe el modelo para predecir.
    `tiene_programada` es False si el CSV no trae la columna Programada; en
    ese caso `programada` está entera sin dato.
    """

    nombre: str
    real: pd.Series
    programada: pd.Series
    historia: pd.Series
    tiene_programada: bool = True

    @property
    def paso(self) -> pd.Timedelta:
        return paso_de(self.real)

    @property
    def desde(self) -> pd.Timestamp:
        return self.real.index.min()

    @property
    def hasta(self) -> pd.Timestamp:
        return self.real.index.max()

    def resumen(self) -> str:
        return (
            f"{self.nombre}\n{len(self.real)} pasos de {_texto_paso(self.paso)}, "
            f"del {self.desde:%d/%m/%Y %H:%M} al {self.hasta:%d/%m/%Y %H:%M}"
        )

    def texto_sin_dato(self) -> str:
        """Aviso de los pasos sin dato válido, o cadena vacía si no hay ninguno."""
        sin_real = contar_inexistentes(self.real)
        if not self.tiene_programada:
            texto = "El CSV no tiene la columna Programada: solo se compararán la real y la prevista."
            if sin_real:
                texto += f" La real tiene {sin_real} pasos sin dato válido (se ven sombreados)."
            return texto
        sin_prog = contar_inexistentes(self.programada)
        if not sin_real and not sin_prog:
            return ""
        return f"Pasos sin dato válido: {sin_real} de la real y {sin_prog} de la programada (se ven sombreados)."


def cargar_demanda(ruta: str | Path) -> DatosDemanda:
    """Lee un CSV con las columnas Hora, Real y, si la tiene, Programada.

    Usa el mismo cargador que la pestaña Datos, así que los errores de
    formato son los mismos ("Formato de archivo inválido", "Archivo
    corrupto"...). Si faltan Hora o Real, lo dice. Si falta Programada, el
    CSV se carga igual y la curva programada queda sin datos (#42).
    """
    datos = cargar_csv(ruta)
    faltan = [columna for columna in COLUMNAS_NECESARIAS if columna not in datos.columns]
    if faltan:
        raise ValueError(
            f"Al CSV le faltan las columnas {', '.join(faltan)}. "
            f"El visualizador necesita {', '.join(COLUMNAS_NECESARIAS)}."
        )

    real, _ = purificar_serie(datos, col_objetivo="Real", metodo_inexistentes=None, tratar_atipicos="mantener")
    tiene_programada = COLUMNA_PROGRAMADA in datos.columns
    if tiene_programada:
        programada, _ = purificar_serie(
            datos, col_objetivo=COLUMNA_PROGRAMADA, metodo_inexistentes=None, tratar_atipicos="mantener"
        )
    else:
        programada = pd.Series(np.nan, index=real.index)
    if real.dropna().empty:
        raise ValueError("La columna Real no tiene ningún valor válido.")
    if len(real) < 2:
        raise ValueError("El CSV tiene que tener al menos dos pasos temporales.")
    historia, _ = purificar_serie(datos, col_objetivo="Real", metodo_inexistentes="interpolar")
    return DatosDemanda(
        nombre=Path(ruta).name,
        real=real.rename("Real"),
        programada=programada.reindex(real.index).rename("Programada"),
        historia=historia.rename("Real"),
        tiene_programada=tiene_programada,
    )


def historia_necesaria(modelo: Any) -> pd.Timedelta:
    """Datos que necesita el modelo antes del inicio de la ventana.

    La regresión usa la demanda de hasta 7 días antes, el ingenuo repite la
    temporada anterior y Holt-Winters se ajusta con al menos dos días.
    """
    if modelo is None:
        return HISTORIA_POR_DEFECTO
    if getattr(modelo, "retardos_dias", None):
        return pd.Timedelta(days=max(modelo.retardos_dias))
    if getattr(modelo, "temporada", None) is not None:
        return pd.Timedelta(modelo.temporada)
    if getattr(modelo, "dias_ajuste", None) is not None:
        return pd.Timedelta(days=2)
    return HISTORIA_POR_DEFECTO


def primer_inicio_posible(datos: DatosDemanda, modelo: Any = None) -> pd.Timestamp:
    """Primer instante del CSV que tiene detrás la historia que necesita el modelo."""
    return datos.desde + historia_necesaria(modelo)


def ventana_por_defecto(datos: DatosDemanda, modelo: Any = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Ventana que se propone al cargar el CSV: sus últimos 7 días.

    Si el CSV es más corto, la ventana empieza en cuanto hay historia
    suficiente para el modelo.
    """
    primero = primer_inicio_posible(datos, modelo)
    if primero > datos.hasta:
        dias_csv = (datos.hasta - datos.desde) / pd.Timedelta(days=1)
        raise ValueError(
            f"El CSV cubre {numero(dias_csv, 1)} días y el modelo necesita "
            f"{_texto_paso(historia_necesaria(modelo))} de datos antes de la ventana. "
            "Carga un CSV con más días."
        )
    desde = max(primero, datos.hasta - pd.Timedelta(days=DIAS_VENTANA_POR_DEFECTO) + datos.paso)
    return desde, datos.hasta


def leer_fecha(texto: str, campo: str) -> pd.Timestamp:
    """Convierte lo que escribe el usuario en una fecha, o explica el error."""
    texto = (texto or "").strip()
    if not texto:
        raise ValueError(f"Falta la fecha '{campo}' de la ventana temporal.")
    try:
        return pd.Timestamp(texto)
    except (ValueError, TypeError):
        raise ValueError(f"La fecha '{campo}' ({texto}) no es válida. Usa el formato AAAA-MM-DD HH:MM.") from None


def validar_ventana(
    datos: DatosDemanda, modelo: Any, desde: pd.Timestamp, hasta: pd.Timestamp
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Comprueba la ventana y la ajusta a los pasos del CSV.

    El inicio se redondea al siguiente paso y el final al anterior, para que
    la ventana esté formada por pasos que existen en el CSV.
    """
    if modelo is not None and getattr(modelo, "paso", None) is not None and modelo.paso != datos.paso:
        raise ValueError(
            f"El modelo trabaja con pasos de {_texto_paso(modelo.paso)} y el CSV tiene pasos de "
            f"{_texto_paso(datos.paso)}. Elige un modelo entrenado con el mismo paso temporal."
        )
    desde = datos.desde + np.ceil((desde - datos.desde) / datos.paso) * datos.paso
    hasta = datos.desde + np.floor((hasta - datos.desde) / datos.paso) * datos.paso
    if hasta < desde:
        raise ValueError("La fecha 'Hasta' tiene que ser posterior a 'Desde'.")
    if hasta > datos.hasta or desde < datos.desde:
        raise ValueError(
            f"La ventana tiene que estar dentro de los datos del CSV, "
            f"del {datos.desde:%d/%m/%Y %H:%M} al {datos.hasta:%d/%m/%Y %H:%M}."
        )
    primero = primer_inicio_posible(datos, modelo)
    if desde < primero:
        raise ValueError(
            f"El modelo necesita {_texto_paso(historia_necesaria(modelo))} de datos antes de la ventana, "
            f"así que la ventana puede empezar como pronto el {primero:%d/%m/%Y %H:%M}."
        )
    return desde, hasta


def generar_prevista(modelo: Any, datos: DatosDemanda, desde: pd.Timestamp, hasta: pd.Timestamp) -> pd.Series:
    """Curva prevista por el modelo para toda la ventana.

    Se predice día a día usando solo la demanda real anterior a cada día,
    como si se hiciera la previsión la víspera.
    """
    if modelo is None:
        raise ValueError("Primero elige un modelo predictivo.")
    desde, hasta = validar_ventana(datos, modelo, desde, hasta)
    prevista = generar_curva_prevista(modelo, datos.historia, desde, hasta)
    return prevista.loc[desde:hasta].rename("Prevista")


# --------------------------------------------------------------------------
# Tarea #42: ausencia de datos
# --------------------------------------------------------------------------

def huecos(serie: pd.Series | None) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Tramos seguidos sin dato de una curva, como (primer paso, último paso)."""
    if serie is None or serie.empty:
        return []
    vacio = serie.isna().to_numpy()
    tramos = []
    inicio = None
    for posicion, falta in enumerate(vacio):
        if falta and inicio is None:
            inicio = posicion
        elif not falta and inicio is not None:
            tramos.append((serie.index[inicio], serie.index[posicion - 1]))
            inicio = None
    if inicio is not None:
        tramos.append((serie.index[inicio], serie.index[-1]))
    return tramos


def aviso_prevista(prevista: pd.Series | None) -> str:
    """Aviso si el modelo no ha podido dar valor en algún paso de la ventana."""
    if prevista is None or prevista.empty:
        return ""
    faltan = int(prevista.isna().sum())
    if not faltan:
        return ""
    return f"Ojo: la curva prevista tiene {faltan} pasos sin valor (se ven sombreados)."


def texto_ausencias(curvas: dict[str, pd.Series | None], tiene_programada: bool = True) -> str:
    """Resumen de los datos que faltan en la ventana, curva a curva."""
    partes = []
    for clave, serie in curvas.items():
        nombre = NOMBRES_CURVAS.get(clave, clave)
        if serie is None:
            continue
        if clave == "programada" and not tiene_programada:
            partes.append("Programada: el CSV no tiene esta columna")
            continue
        faltan = int(serie.isna().sum())
        if not faltan:
            continue
        tramos = len(huecos(serie))
        if faltan == len(serie):
            partes.append(f"{nombre}: sin ningún dato en la ventana")
        else:
            duracion = _texto_duracion(faltan * paso_de(serie)) if len(serie) > 1 else f"{faltan} pasos"
            partes.append(
                f"{nombre}: {faltan} pasos sin dato ({duracion}) en {tramos} "
                + ("tramo" if tramos == 1 else "tramos")
            )
    if not partes:
        return "Ventana completa: ninguna curva tiene huecos."
    return "Faltan datos en la ventana. " + "; ".join(partes) + "."


# --------------------------------------------------------------------------
# Tarea #40: curvas a la granularidad de cada gráfica
# --------------------------------------------------------------------------

def recortar(serie: pd.Series | None, desde: pd.Timestamp, hasta: pd.Timestamp) -> pd.Series | None:
    if serie is None:
        return None
    return serie.loc[desde:hasta]


def agregar(serie: pd.Series | None, frecuencia: str) -> pd.Series | None:
    """Media de la curva en intervalos de `frecuencia` (por ejemplo, '1h').

    Si la granularidad es igual o más fina que el paso de los datos, la curva
    se devuelve tal cual. Un intervalo sin ningún dato queda como NaN, para
    que la gráfica muestre el corte en lugar de inventarse el valor.
    """
    if serie is None or serie.empty:
        return serie
    if len(serie) < 2 or pd.Timedelta(frecuencia) <= paso_de(serie):
        return serie
    return serie.resample(frecuencia).mean().rename(serie.name)


# --------------------------------------------------------------------------
# Tarea #41: valores de demanda
# --------------------------------------------------------------------------

def resumen_valores(curvas: dict[str, pd.Series | None]) -> pd.DataFrame:
    """Media, máxima y mínima de cada curva, con la hora de la máxima y la mínima."""
    filas = []
    for clave, serie in curvas.items():
        nombre = NOMBRES_CURVAS.get(clave, clave)
        validos = serie.dropna() if serie is not None else pd.Series(dtype=float)
        if validos.empty:
            filas.append(dict.fromkeys(COLUMNAS_VALORES, "-") | {"Curva": nombre})
            continue
        filas.append({
            "Curva": nombre,
            "Media (MW)": numero(validos.mean()),
            "Máxima (MW)": numero(validos.max()),
            "Hora de la máxima": f"{validos.idxmax():%d/%m %H:%M}",
            "Mínima (MW)": numero(validos.min()),
            "Hora de la mínima": f"{validos.idxmin():%d/%m %H:%M}",
        })
    return pd.DataFrame(filas, columns=list(COLUMNAS_VALORES))


def desvio(real: pd.Series | None, otra: pd.Series | None) -> dict[str, Any] | None:
    """Cuánto se separa una curva de la real en los instantes que comparten.

    Devuelve el MAE, el RMSE y el MAPE (claves 'mae', 'rmse' y 'mape'), y el desvío más grande con su hora y
    su signo (positivo: la curva queda por encima de la real). None si no
    hay ningún instante con las dos.
    """
    if real is None or otra is None:
        return None
    juntas = pd.concat([real.rename("real"), otra.rename("otra")], axis=1).dropna()
    if juntas.empty:
        return None
    metricas = calcular_metricas(juntas["real"], juntas["otra"])
    diferencia = juntas["otra"] - juntas["real"]
    instante = diferencia.abs().idxmax()
    return {**metricas, "desvio_maximo": float(diferencia[instante]), "hora_desvio_maximo": instante}


def texto_desvio(nombre: str, datos: dict[str, Any] | None) -> str:
    if datos is None:
        return f"{nombre} frente a real: sin datos para comparar."
    lado = "por encima" if datos["desvio_maximo"] > 0 else "por debajo"
    return (
        f"{nombre} frente a real: error medio {numero(datos['mae'])} MW "
        f"(MAPE {numero(datos['mape'], 2)} %). Desvío máximo: {numero(abs(datos['desvio_maximo']))} MW "
        f"{lado} de la real el {datos['hora_desvio_maximo']:%d/%m a las %H:%M}."
    )


def valores_en(
    instante: pd.Timestamp, curvas: dict[str, pd.Series | None]
) -> tuple[pd.Timestamp | None, dict[str, float | None]]:
    """Valor de cada curva en el paso más cercano a `instante`.

    Las curvas tienen que estar ya a la granularidad de la gráfica. Si el
    instante cae fuera de la ventana, devuelve (None, {}).
    """
    referencia = next((s for s in curvas.values() if s is not None and not s.empty), None)
    if referencia is None:
        return None, {}
    instante = pd.Timestamp(instante)
    margen = paso_de(referencia) if len(referencia) > 1 else pd.Timedelta(0)
    if instante < referencia.index[0] - margen or instante > referencia.index[-1] + margen:
        return None, {}
    posicion = referencia.index.get_indexer([instante], method="nearest")[0]
    momento = referencia.index[posicion]
    valores: dict[str, float | None] = {}
    for clave, serie in curvas.items():
        valor = serie.get(momento) if serie is not None else None
        valores[clave] = None if valor is None or pd.isna(valor) else float(valor)
    return momento, valores


def texto_valores(momento: pd.Timestamp | None, valores: dict[str, float | None]) -> str:
    if momento is None:
        return "Pasa el ratón por una gráfica para ver los valores de demanda en cada momento."
    partes = [
        f"{NOMBRES_CURVAS.get(clave, clave)}: " + (f"{numero(valor)} MW" if valor is not None else "sin dato")
        for clave, valor in valores.items()
    ]
    return f"{momento:%d/%m/%Y %H:%M}  ·  " + "  ·  ".join(partes)


def _texto_paso(duracion: pd.Timedelta) -> str:
    minutos = int(duracion / pd.Timedelta(minutes=1))
    if minutos and minutos % 1440 == 0:
        dias = minutos // 1440
        return f"{dias} día" if dias == 1 else f"{dias} días"
    if minutos and minutos % 60 == 0:
        horas = minutos // 60
        return f"{horas} hora" if horas == 1 else f"{horas} horas"
    return f"{minutos} minutos"


def _texto_duracion(duracion: pd.Timedelta) -> str:
    """Duración en días, horas y minutos, por ejemplo '6 h 5 min' o '1 día 2 h'."""
    minutos = int(duracion / pd.Timedelta(minutes=1))
    dias, resto = divmod(minutos, 1440)
    horas, minutos = divmod(resto, 60)
    partes = []
    if dias:
        partes.append(f"{dias} día" if dias == 1 else f"{dias} días")
    if horas:
        partes.append(f"{horas} h")
    if minutos or not partes:
        partes.append(f"{minutos} min")
    return " ".join(partes)
