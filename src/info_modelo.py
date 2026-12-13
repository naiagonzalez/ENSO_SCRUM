"""Información del modelo para las ventanas de la historia #3 (tarea #35).

La pestaña Modelos tiene tres botones que abren una ventana de información
cada uno, como pide la definición de terminado de la historia #3:

- Descripción: el modelo, la variable observada, el paso temporal y los
  periodos de entrenamiento y test.
- Método e hiperparámetros: el método predictivo, la librería y el valor de
  cada hiperparámetro.
- Métrica general: el MAPE en test (la métrica general), con el MAE, el RMSE
  y si el error entra en el objetivo del cliente.

El modelo puede venir de entrenarlo en la aplicación (un
`ResultadoEvaluacion`) o de cargarlo de un archivo (el diccionario que
devuelve `cargar_modelo`). `informacion_modelo` deja las dos cosas en el
mismo formato.
"""
from __future__ import annotations

import math
from typing import Any

from src.datos_demanda import numero
from src.feedback import interpretar_metricas
from src.prediccion import ResultadoEvaluacion, _texto_timedelta

SIN_MODELO = "Todavía no hay ningún modelo. Entrena los modelos o carga uno guardado."


def informacion_modelo(fuente: ResultadoEvaluacion | dict[str, Any] | None) -> dict[str, Any]:
    """Reúne la información del modelo, venga de entrenarlo o de un archivo."""
    if fuente is None:
        raise ValueError(SIN_MODELO)
    if isinstance(fuente, ResultadoEvaluacion):
        modelo = fuente.modelo
        return {
            "descripcion": _sin_repetir(modelo.descripcion()),
            "variable": modelo.variable or "-",
            "paso": _texto_timedelta(modelo.paso),
            "metodo": modelo.metodo,
            "libreria": modelo.libreria,
            "hiperparametros": modelo.hiperparametros(),
            "metricas_test": dict(fuente.metricas_test),
            "metricas_entrenamiento": dict(fuente.metricas_entrenamiento),
            "horizonte": fuente.horizonte,
            "periodo_train": [str(f) for f in fuente.periodo_train],
            "periodo_test": [str(f) for f in fuente.periodo_test],
        }
    return {
        "descripcion": _sin_repetir(fuente.get("descripcion", "-")),
        "variable": fuente.get("variable_observada", "-"),
        "paso": fuente.get("paso_temporal", "-"),
        "metodo": fuente.get("metodo", "-"),
        "libreria": fuente.get("libreria", "-"),
        "hiperparametros": fuente.get("hiperparametros", {}),
        "metricas_test": dict(fuente.get("metricas_test", {})),
        "metricas_entrenamiento": dict(fuente.get("metricas_entrenamiento", {})),
        "horizonte": fuente.get("horizonte_evaluacion", "-"),
        "periodo_train": list(fuente.get("periodo_train", [])),
        "periodo_test": list(fuente.get("periodo_test", [])),
    }


def texto_descripcion(info: dict[str, Any]) -> str:
    """Ventana "Descripción": qué modelo es, qué observa y con qué paso."""
    return "\n".join([
        info["descripcion"],
        "",
        f"Variable observada: {info['variable']}",
        f"Paso temporal: {info['paso']}",
        f"Datos de entrenamiento: {_texto_periodo(info['periodo_train'])}",
        f"Datos de test: {_texto_periodo(info['periodo_test'])}",
    ])


def texto_metodo(info: dict[str, Any]) -> str:
    """Ventana "Método e hiperparámetros"."""
    lineas = [f"Método: {info['metodo']}", f"Librería: {info['libreria']}", "", "Hiperparámetros:"]
    if info["hiperparametros"]:
        lineas += [f"  - {clave}: {valor}" for clave, valor in info["hiperparametros"].items()]
    else:
        lineas.append("  (este método no tiene hiperparámetros que ajustar)")
    return "\n".join(lineas)


def texto_metrica(info: dict[str, Any]) -> str:
    """Ventana "Métrica general": el MAPE en test y lo que significa."""
    test, train = info["metricas_test"], info["metricas_entrenamiento"]
    if not _valido(test.get("mape")):
        return (
            "Este modelo no tiene métricas de test, así que no se puede dar su métrica general.\n\n"
            "Reentrénalo con los datos actuales para evaluarlo."
        )
    lineas = [
        f"Métrica general (MAPE en test, a {info['horizonte']} vista): {numero(test['mape'], 2)} %",
        "",
        f"MAE en test: {_mw(test.get('mae'))}",
        f"RMSE en test: {_mw(test.get('rmse'))}",
    ]
    if _valido(train.get("mape")):
        lineas.append(f"MAPE en entrenamiento: {numero(train['mape'], 2)} %")
    lineas += ["", interpretar_metricas(test)["mensaje"]]
    return "\n".join(lineas)


def _sin_repetir(descripcion: str) -> str:
    """Quita de la descripción la variable y el paso, que la ventana ya muestra aparte."""
    corte = descripcion.find(". Variable observada")
    return descripcion[:corte] + "." if corte > 0 else descripcion


def _texto_periodo(periodo: list[str]) -> str:
    if len(periodo) != 2:
        return "-"
    return f"del {periodo[0][:16]} al {periodo[1][:16]}"


def _valido(valor: Any) -> bool:
    return isinstance(valor, (int, float)) and math.isfinite(valor)


def _mw(valor: Any) -> str:
    return f"{numero(valor)} MW" if _valido(valor) else "-"
