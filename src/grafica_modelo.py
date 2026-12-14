"""Gráfica del modelo en la pestaña Modelos (historia #3, tarea #34).

Muestra, para el periodo de test, la curva de demanda que predice el modelo
entrenado (una línea) y los valores observados en cada paso temporal (una
serie de puntos), como pide la historia #3. Se dibuja al paso temporal del
modelo, sin agregar, y se puede ver todo el test o solo su final.

Cuando no hay nada que dibujar (no hay modelo, el modelo no se pudo crear o
se ha cargado de un archivo sin su evaluación), la gráfica explica por qué
(tarea #36).
"""
from __future__ import annotations

import matplotlib.dates as mdates
import pandas as pd

from src.prediccion import ResultadoEvaluacion

# Tramo del test que se dibuja: texto que ve el usuario -> duración (None = todo).
PERIODOS: dict[str, str | None] = {
    "Todo el test": None,
    "Última semana": "7D",
    "Último día": "1D",
}
PERIODO_INICIAL = "Última semana"
COLOR_PREDICCION = "#2ca02c"
COLOR_OBSERVADO = "#1f77b4"

TEXTO_SIN_MODELO = "Entrena los modelos o elige uno de la tabla\npara ver su curva sobre el periodo de test."
TEXTO_MODELO_CARGADO = (
    "El modelo cargado no guarda su predicción del test.\n"
    "Pulsa 'Reentrenar con los datos actuales' para verla."
)
TEXTO_MODELO_FALLIDO = "Este modelo no se pudo crear:\n{error}"
TEXTO_SIN_OBSERVACIONES = "No hay valores observados en el periodo de test\npara compararlos con la predicción."


def preparar_eje_vacio(eje, texto: str) -> None:
    eje.clear()
    eje.set_xlabel("Hora")
    eje.set_ylabel("Demanda (MW)")
    eje.grid(True, alpha=0.3)
    eje.text(0.5, 0.5, texto, ha="center", va="center", transform=eje.transAxes, color="gray")


def recortar_periodo(serie: pd.Series, periodo: str) -> pd.Series:
    """Deja el final de la serie que corresponde al periodo elegido."""
    duracion = PERIODOS[periodo]
    if duracion is None or serie.empty:
        return serie
    return serie[serie.index > serie.index.max() - pd.Timedelta(duracion)]


def dibujar_evaluacion(
    eje,
    resultado: ResultadoEvaluacion,
    observado: pd.Series | None,
    periodo: str = PERIODO_INICIAL,
) -> tuple[pd.Series, pd.Series] | None:
    """Dibuja la curva predicha en el test y las observaciones como puntos.

    `observado` es la serie de datos (preprocesada) de la que salió el test;
    se recorta al periodo de test del resultado. Devuelve lo dibujado
    (predicción, observado) o None si no se ha podido dibujar nada.
    """
    if resultado.errores:
        preparar_eje_vacio(eje, TEXTO_MODELO_FALLIDO.format(error=resultado.errores[0]))
        return None
    prediccion = resultado.prediccion_test.dropna()
    if prediccion.empty:
        preparar_eje_vacio(eje, TEXTO_MODELO_CARGADO)
        return None
    inicio, fin = resultado.periodo_test
    reales = observado.loc[inicio:fin].dropna() if observado is not None else pd.Series(dtype=float)
    if reales.empty:
        preparar_eje_vacio(eje, TEXTO_SIN_OBSERVACIONES)
        return None

    prediccion = recortar_periodo(prediccion.loc[inicio:fin], periodo)
    reales = reales.loc[prediccion.index.min():prediccion.index.max()]
    eje.clear()
    eje.scatter(
        reales.index, reales.to_numpy(), s=6, color=COLOR_OBSERVADO, alpha=0.6,
        label=f"Observado ({reales.name or 'real'})", zorder=2,
    )
    eje.plot(
        prediccion.index, prediccion.to_numpy(), color=COLOR_PREDICCION, linewidth=1.4,
        label="Predicción del modelo", zorder=3,
    )
    eje.set_title(f"{resultado.nombre.split(' con ')[0]} · {periodo.lower()}", fontsize=9)
    eje.set_xlabel("Hora")
    eje.set_ylabel("Demanda (MW)")
    eje.grid(True, alpha=0.3)
    localizador = mdates.AutoDateLocator()
    eje.xaxis.set_major_locator(localizador)
    eje.xaxis.set_major_formatter(mdates.ConciseDateFormatter(localizador))
    eje.legend(loc="best", fontsize=8)
    return prediccion, reales
