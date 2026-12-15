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

Las mismas ventanas sirven para el modelo optimizado de la historia #5
(tarea #48). En ese caso también dicen cómo se optimizó, cuáles son los
hiperparámetros optimizados y que la métrica general es la media del test
de todos los incrementos.
"""
from __future__ import annotations

import math
from typing import Any

from src.datos_demanda import numero
from src.feedback import interpretar_metricas
from src.prediccion import ResultadoEvaluacion, _descripcion_breve, _texto_timedelta

SIN_MODELO = "Todavía no hay ningún modelo. Entrena los modelos o carga uno guardado."


def informacion_modelo(fuente: ResultadoEvaluacion | dict[str, Any] | None) -> dict[str, Any]:
    """Reúne la información del modelo, venga de entrenarlo o de un archivo."""
    if fuente is None:
        raise ValueError(SIN_MODELO)
    if isinstance(fuente, ResultadoEvaluacion):
        modelo = fuente.modelo
        return {
            "descripcion": _descripcion_breve(modelo.descripcion()),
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
            "optimizacion": fuente.optimizacion,
        }
    return {
        "descripcion": _descripcion_breve(fuente.get("descripcion", "-")),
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
        "optimizacion": fuente.get("optimizacion"),
    }


def texto_descripcion(info: dict[str, Any]) -> str:
    """Ventana "Descripción": qué modelo es, qué observa y con qué paso."""
    lineas = [
        info["descripcion"],
        "",
        f"Variable observada: {info['variable']}",
        f"Paso temporal: {info['paso']}",
        f"Datos de entrenamiento: {_texto_periodo(info['periodo_train'])}",
        f"Datos de test: {_texto_periodo(info['periodo_test'])}",
    ]
    optimizacion = info.get("optimizacion")
    if optimizacion:
        ventanas = optimizacion.get("ventanas", {})
        lineas += [
            "",
            f"Modelo optimizado con {optimizacion.get('n_incrementos', '-')} incrementos: "
            f"entrenamiento inicial de {ventanas.get('entrenamiento_inicial', '-')} que crece "
            f"{ventanas.get('avance', '-')} en cada incremento, validación de {ventanas.get('validacion', '-')} "
            f"y test de {ventanas.get('test', '-')}.",
            "El modelo final se ha entrenado con el entrenamiento y la validación del último incremento.",
        ]
    return "\n".join(lineas)


def texto_metodo(info: dict[str, Any]) -> str:
    """Ventana "Método e hiperparámetros"."""
    lineas = [f"Método: {info['metodo']}", f"Librería: {info['libreria']}", ""]
    optimizacion = info.get("optimizacion")
    if optimizacion:
        lineas += [
            f"Optimizado con: {optimizacion.get('metodo_busqueda', '-')}, "
            f"{optimizacion.get('n_candidatos', '-')} configuraciones probadas "
            f"(se elige la de menor {str(optimizacion.get('metrica_seleccion', 'mape')).upper()} medio en validación).",
            "Valores elegidos por la búsqueda:",
        ]
        lineas += [f"  - {clave}: {valor}" for clave, valor in optimizacion.get("mejores_hiperparametros", {}).items()]
        lineas += ["", "Hiperparámetros optimizados (todos):"]
    else:
        lineas.append("Hiperparámetros:")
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
    optimizacion = info.get("optimizacion")
    if optimizacion:
        lineas = [
            f"Métrica general (MAPE medio en el test de los {optimizacion.get('n_incrementos', '-')} "
            f"incrementos, a {info['horizonte']} vista): {numero(test['mape'], 2)} %",
            "",
            f"MAE medio en test: {_mw(test.get('mae'))}",
            f"RMSE medio en test: {_mw(test.get('rmse'))}",
        ]
        ultimo = optimizacion.get("metricas_ultimo_incremento", {})
        if _valido(ultimo.get("mape")):
            lineas.append(f"MAPE del modelo final en el test del último incremento: {numero(ultimo['mape'], 2)} %")
    else:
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


def _texto_periodo(periodo: list[str]) -> str:
    if len(periodo) != 2:
        return "-"
    return f"del {periodo[0][:16]} al {periodo[1][:16]}"


def _valido(valor: Any) -> bool:
    return isinstance(valor, (int, float)) and math.isfinite(valor)


def _mw(valor: Any) -> str:
    return f"{numero(valor)} MW" if _valido(valor) else "-"
