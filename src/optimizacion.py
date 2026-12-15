"""Optimizador de modelos predictivos (historia #5).

Cuando llegan datos nuevos de demanda, el optimizador busca la configuración
de hiperparámetros que mejor funciona con ellos para el modelo que haya
elegido el usuario, respetando siempre el orden cronológico.

Tareas de la historia que están aquí (la interfaz está en `panel_optimizador.py`):
    - #45 Separar los datos en ventanas incrementales: `separar_incremental`
      divide la serie en incrementos con tres conjuntos disjuntos
      (entrenamiento, validación y test). El entrenamiento empieza siempre al
      principio de la serie y crece en cada incremento; la validación y el
      test son ventanas de tamaño fijo justo después. Nunca se separa al azar.
    - #46 Optimizar los hiperparámetros: `optimizar_modelo` prueba varias
      configuraciones del modelo (búsqueda en rejilla o aleatoria). Cada
      configuración se entrena con el entrenamiento de cada incremento y se
      puntúa con su validación (validación cruzada con ventanas
      incrementales). Gana la que tiene mejor media en validación. El test
      no interviene en la elección: solo sirve para dar la métrica general,
      que es la media del test de todos los incrementos.

`preparar_dataset` carga y preprocesa el CSV actualizado con las mismas
funciones que el resto de la aplicación (`data_loader` y `purificacion`).
"""
from __future__ import annotations

import copy
import itertools
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.data_loader import cargar_csv
from src.prediccion import (
    ModeloBase,
    ModeloHoltWinters,
    ModeloIngenuoEstacional,
    ModeloRegresion,
    ResultadoEvaluacion,
    _texto_timedelta,
    calcular_metricas,
    evaluar_modelo,
    generar_curva_prevista,
    paso_de,
)
from src.purificacion import InformePurificacion, purificar_serie

METODOS_BUSQUEDA: dict[str, str] = {
    "rejilla": "Búsqueda en rejilla (Grid Search)",
    "aleatoria": "Búsqueda aleatoria (Random Search)",
}
METRICAS = ("mape", "mae", "rmse")
N_ALEATORIOS = 4

# Tamaños que propone la interfaz. Con el dataset de optimización del campus
# virtual (casi dos años cada 5 minutos) salen 8 incrementos.
VENTANAS_POR_DEFECTO = {"entrenamiento": "30D", "validacion": "7D", "test": "7D", "avance": "90D"}

# Hiperparámetros de ModeloRegresion que pertenecen al regresor de scikit-learn.
CLAVES_REGRESOR = ("alpha", "learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization")

ProgresoCallback = Callable[[int, int, str], None]


# --------------------------------------------------------------------------
# Cargar y preprocesar el dataset actualizado
# --------------------------------------------------------------------------

def preparar_dataset(
    origen: str | Path | pd.DataFrame,
    col_fecha: str = "Hora",
    col_objetivo: str = "Real",
    metodo_inexistentes: str = "interpolar",
    ventana: int = 12,
    valor_constante: float | None = None,
) -> tuple[pd.Series, InformePurificacion]:
    """Carga el CSV actualizado y lo deja preprocesado, listo para separar.

    Usa las funciones de siempre: `cargar_csv` para leerlo y `purificar_serie`
    para limpiarlo y tratar los valores inexistentes con el método elegido.
    """
    datos = origen if isinstance(origen, pd.DataFrame) else cargar_csv(origen)
    return purificar_serie(
        datos,
        col_fecha=col_fecha,
        col_objetivo=col_objetivo,
        metodo_inexistentes=metodo_inexistentes,
        ventana=ventana,
        valor_constante=valor_constante,
    )


# --------------------------------------------------------------------------
# Tarea #45: separación en ventanas incrementales
# --------------------------------------------------------------------------

@dataclass
class Incremento:
    """Los tres conjuntos disjuntos de un incremento, en orden cronológico."""

    numero: int
    entrenamiento: pd.Series
    validacion: pd.Series
    test: pd.Series

    def filas(self) -> dict[str, Any]:
        return {
            "Incremento": self.numero,
            "Entrenamiento (filas)": len(self.entrenamiento),
            "Validación (filas)": len(self.validacion),
            "Test (filas)": len(self.test),
            "Periodo de test": f"{self.test.index.min():%d/%m/%Y} - {self.test.index.max():%d/%m/%Y}",
        }


def _a_pasos(serie: pd.Series, tamano: str | int, nombre: str) -> int:
    """Convierte un tamaño (número de pasos o duración como "7D") en número de pasos."""
    if isinstance(tamano, (int, np.integer)) and not isinstance(tamano, bool):
        pasos = int(tamano)
    else:
        texto = str(tamano).strip()
        if texto.isdigit():
            pasos = int(texto)
        else:
            try:
                duracion = pd.Timedelta(texto)
            except ValueError as exc:
                raise ValueError(
                    f"'{texto}' no es un tamaño válido para la ventana de {nombre}. Usa, por ejemplo, 30D, 12h o 288."
                ) from exc
            pasos = int(duracion / paso_de(serie))
    if pasos < 1:
        raise ValueError(f"El tamaño de la ventana de {nombre} tiene que ser mayor que 0.")
    return pasos


def separar_incremental(
    serie: pd.Series,
    entrenamiento: str | int,
    validacion: str | int,
    test: str | int,
    avance: str | int | None = None,
) -> list[Incremento]:
    """Divide la serie en incrementos con entrenamiento, validación y test.

    En el incremento k (empezando en 0):
        entrenamiento = desde el principio de la serie hasta
                        `entrenamiento` + k · `avance`
        validación    = la ventana de tamaño `validacion` que viene justo después
        test          = la ventana de tamaño `test` que viene justo después

    Los tamaños pueden ser un número de pasos o una duración ("30D", "12h").
    Si no se indica `avance`, el entrenamiento crece cada vez lo mismo que su
    tamaño inicial (por ejemplo, de mes en mes). Se crean incrementos mientras
    quepa el test entero.

    Solo se puede separar una serie ya preprocesada: si quedan valores
    inexistentes, o si no hay datos ni para el primer incremento, lanza
    ValueError con el motivo.
    """
    if not isinstance(serie, pd.Series) or not isinstance(serie.index, pd.DatetimeIndex):
        raise TypeError("La serie tiene que tener fechas como índice.")
    if serie.empty:
        raise ValueError("No hay datos que separar.")
    faltan = int(serie.isna().sum())
    if faltan:
        raise ValueError(
            f"Antes de separar hay que terminar el preprocesado: quedan {faltan} valores inexistentes."
        )
    serie = serie.sort_index()

    n_train = _a_pasos(serie, entrenamiento, "entrenamiento")
    n_val = _a_pasos(serie, validacion, "validación")
    n_test = _a_pasos(serie, test, "test")
    n_avance = _a_pasos(serie, avance, "avance") if avance not in (None, "") else n_train

    necesarias = n_train + n_val + n_test
    if necesarias > len(serie):
        raise ValueError(
            "No hay datos suficientes para hacer ni la separación inicial: hacen falta "
            f"{necesarias} valores ({n_train} de entrenamiento, {n_val} de validación y {n_test} de test) "
            f"y el dataset tiene {len(serie)}."
        )

    incrementos = []
    fin_train = n_train
    while fin_train + n_val + n_test <= len(serie):
        fin_val = fin_train + n_val
        incrementos.append(
            Incremento(
                numero=len(incrementos) + 1,
                entrenamiento=serie.iloc[:fin_train],
                validacion=serie.iloc[fin_train:fin_val],
                test=serie.iloc[fin_val:fin_val + n_test],
            )
        )
        fin_train += n_avance
    return incrementos


def tabla_incrementos(incrementos: list[Incremento]) -> pd.DataFrame:
    """Número de filas de cada conjunto en cada incremento, para la interfaz."""
    return pd.DataFrame([inc.filas() for inc in incrementos])


def texto_separacion(incrementos: list[Incremento]) -> str:
    """Mensaje de confirmación de la separación."""
    primero, ultimo = incrementos[0], incrementos[-1]
    return (
        f"Separación realizada correctamente. Número total de incrementos: {len(incrementos)}. "
        f"El entrenamiento pasa de {len(primero.entrenamiento)} filas en el primero a "
        f"{len(ultimo.entrenamiento)} en el último; la validación tiene {len(primero.validacion)} "
        f"filas y el test {len(primero.test)} en todos los incrementos."
    )


def describir_ventanas(incrementos: list[Incremento]) -> dict[str, str]:
    """Tamaño de cada ventana en texto (por ejemplo, "30 días")."""
    primero = incrementos[0]
    paso = paso_de(primero.entrenamiento) if len(primero.entrenamiento) > 1 else paso_de(primero.validacion)
    avance = (
        len(incrementos[1].entrenamiento) - len(primero.entrenamiento) if len(incrementos) > 1 else None
    )
    return {
        "entrenamiento_inicial": _texto_timedelta(len(primero.entrenamiento) * paso),
        "validacion": _texto_timedelta(len(primero.validacion) * paso),
        "test": _texto_timedelta(len(primero.test) * paso),
        "avance": _texto_timedelta(avance * paso) if avance else "-",
    }


# --------------------------------------------------------------------------
# Tarea #46: hiperparámetros que se prueban
# --------------------------------------------------------------------------

def espacio_busqueda(modelo: ModeloBase) -> dict[str, list[Any]]:
    """Valores que prueba la búsqueda en rejilla para cada tipo de modelo.

    Las rejillas son pequeñas a propósito: cada configuración se entrena una
    vez por incremento, y con el gradient boosting eso ya son unos segundos.
    Se mueven los hiperparámetros que más cambian el error de cada método.
    """
    if isinstance(modelo, ModeloRegresion):
        if modelo.estimador == "ridge":
            return {"alpha": [0.1, 1.0, 10.0, 100.0], "correccion_horas": [0.0, 6.0]}
        return {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "max_iter": [200, 400]}
    if isinstance(modelo, ModeloHoltWinters):
        return {"dias_ajuste": [14, 28], "tendencia": [None, "add"]}
    if isinstance(modelo, ModeloIngenuoEstacional):
        return {"temporada": ["1D", "7D"]}
    raise ValueError(f"No hay hiperparámetros definidos para optimizar el modelo '{modelo.nombre}'.")


def espacio_aleatorio(modelo: ModeloBase) -> dict[str, Callable[[random.Random], Any]]:
    """Cómo se sortea cada hiperparámetro en la búsqueda aleatoria.

    A diferencia de la rejilla, aquí los valores salen de un rango continuo
    (en escala logarítmica para el learning rate y alpha), así que se pueden
    encontrar valores que la rejilla no prueba.
    """
    def log(minimo: float, maximo: float) -> Callable[[random.Random], float]:
        return lambda rng: round(10 ** rng.uniform(math.log10(minimo), math.log10(maximo)), 4)

    def entero(minimo: int, maximo: int) -> Callable[[random.Random], int]:
        return lambda rng: rng.randint(minimo, maximo)

    def elegir(opciones: list[Any]) -> Callable[[random.Random], Any]:
        return lambda rng: rng.choice(opciones)

    if isinstance(modelo, ModeloRegresion):
        if modelo.estimador == "ridge":
            return {"alpha": log(0.01, 1000.0), "correccion_horas": elegir([0.0, 3.0, 6.0, 12.0])}
        return {"learning_rate": log(0.02, 0.2), "max_leaf_nodes": entero(10, 63), "max_iter": entero(100, 500)}
    if isinstance(modelo, ModeloHoltWinters):
        return {"dias_ajuste": entero(7, 42), "tendencia": elegir([None, "add"])}
    if isinstance(modelo, ModeloIngenuoEstacional):
        return {"temporada": elegir(["1D", "7D"])}
    raise ValueError(f"No hay hiperparámetros definidos para optimizar el modelo '{modelo.nombre}'.")


def generar_candidatos(
    modelo: ModeloBase,
    metodo: str = "rejilla",
    n_aleatorios: int = N_ALEATORIOS,
    semilla: int = 0,
) -> list[dict[str, Any]]:
    """Configuraciones que se van a probar.

    - rejilla: todas las combinaciones de `espacio_busqueda`.
    - aleatoria: `n_aleatorios` configuraciones sorteadas de `espacio_aleatorio`
      (sin repetir; la semilla hace que el sorteo sea reproducible).
    """
    if metodo == "rejilla":
        espacio = espacio_busqueda(modelo)
        return [dict(zip(espacio, valores)) for valores in itertools.product(*espacio.values())]
    if metodo == "aleatoria":
        if not isinstance(n_aleatorios, (int, np.integer)) or n_aleatorios < 1:
            raise ValueError("El número de configuraciones aleatorias tiene que ser un entero mayor que 0.")
        sorteo = espacio_aleatorio(modelo)
        rng = random.Random(semilla)
        candidatos: list[dict[str, Any]] = []
        for _ in range(n_aleatorios * 20):  # por si salen repetidas
            candidato = {clave: sortear(rng) for clave, sortear in sorteo.items()}
            if candidato not in candidatos:
                candidatos.append(candidato)
            if len(candidatos) == n_aleatorios:
                break
        return candidatos
    raise ValueError(f"Método de búsqueda no válido. Opciones: {', '.join(METODOS_BUSQUEDA)}.")


def aplicar_hiperparametros(modelo: ModeloBase, cambios: dict[str, Any]) -> ModeloBase:
    """Copia del modelo con los hiperparámetros cambiados (el original no se toca)."""
    copia = copy.deepcopy(modelo)
    for clave, valor in cambios.items():
        if isinstance(copia, ModeloRegresion) and clave in CLAVES_REGRESOR:
            parametros = dict(getattr(copia, "parametros_regresor", None) or {})
            parametros[clave] = valor
            copia.parametros_regresor = parametros
        elif clave == "temporada":
            copia.temporada = pd.Timedelta(valor)
        elif hasattr(copia, clave):
            setattr(copia, clave, valor)
        else:
            raise ValueError(f"El modelo '{copia.nombre}' no tiene el hiperparámetro '{clave}'.")
    if isinstance(copia, ModeloRegresion):
        copia.regresor = copia._crear_regresor()
    return copia


def texto_hiperparametros(cambios: dict[str, Any]) -> str:
    return ", ".join(f"{clave}={valor}" for clave, valor in cambios.items()) or "(sin cambios)"


# --------------------------------------------------------------------------
# Tarea #46: optimización con validación cruzada incremental
# --------------------------------------------------------------------------

@dataclass
class ResultadoOptimizacion:
    """Todo lo que sale de optimizar un modelo."""

    resultado: ResultadoEvaluacion  # modelo final, listo para guardar
    metodo_busqueda: str
    metrica: str
    mejores_hiperparametros: dict[str, Any]
    candidatos: pd.DataFrame
    por_incremento: pd.DataFrame
    metricas_generales: dict[str, float]

    @property
    def n_incrementos(self) -> int:
        return len(self.por_incremento)


def _evaluar_en_incremento(
    modelo: ModeloBase, incremento: Incremento, horizonte: str
) -> tuple[dict[str, float], dict[str, float]]:
    """Entrena con el entrenamiento del incremento y mide el error en validación y en test.

    Las dos ventanas se predicen por bloques de `horizonte`, cada bloque solo
    con los datos anteriores a él, igual que en `evaluar_modelo`.
    """
    modelo.ajustar(incremento.entrenamiento)
    completa = pd.concat([incremento.entrenamiento, incremento.validacion, incremento.test])
    metricas = []
    for ventana in (incremento.validacion, incremento.test):
        prediccion = generar_curva_prevista(modelo, completa, ventana.index.min(), ventana.index.max(), horizonte)
        metricas.append(calcular_metricas(ventana, prediccion.reindex(ventana.index)))
    return metricas[0], metricas[1]


def _media(metricas: list[dict[str, float]]) -> dict[str, float]:
    media = {clave: float(np.mean([m[clave] for m in metricas])) for clave in METRICAS}
    media["n"] = int(sum(m.get("n", 0) for m in metricas))
    return media


def optimizar_modelo(
    modelo: ModeloBase,
    incrementos: list[Incremento],
    metodo: str = "rejilla",
    metrica: str = "mape",
    horizonte: str = "1D",
    n_aleatorios: int = N_ALEATORIOS,
    semilla: int = 0,
    progreso: ProgresoCallback | None = None,
) -> ResultadoOptimizacion:
    """Busca los mejores hiperparámetros del modelo con los incrementos dados.

    1. Para cada configuración candidata y cada incremento: entrena con el
       entrenamiento y mide el error en la validación y en el test.
    2. Elige la configuración con menor `metrica` media en validación.
    3. La métrica general es la media del test de todos los incrementos con
       esa configuración.
    4. El modelo final se entrena con el entrenamiento y la validación del
       último incremento (los datos más recientes) y se evalúa en su test.

    `progreso(hechos, total, texto)` se llama tras cada entrenamiento, para
    que la interfaz pueda mover la barra. Si una configuración falla, se
    anota el error y se sigue con las demás.
    """
    if not isinstance(modelo, ModeloBase):
        raise TypeError("Hace falta un modelo de la aplicación para optimizarlo.")
    if metodo not in METODOS_BUSQUEDA:
        raise ValueError(f"Método de búsqueda no válido. Opciones: {', '.join(METODOS_BUSQUEDA)}.")
    if metrica not in METRICAS:
        raise ValueError("La métrica tiene que ser 'mape', 'mae' o 'rmse'.")
    if not incrementos:
        raise ValueError("No hay incrementos: primero hay que separar los datos.")

    candidatos = generar_candidatos(modelo, metodo, n_aleatorios, semilla)
    total = len(candidatos) * len(incrementos) + 1
    hechos = 0

    def avisar(texto: str) -> None:
        if progreso is not None:
            progreso(hechos, total, texto)

    filas_candidatos = []
    evaluaciones: list[tuple[dict[str, Any], list[dict[str, float]], list[dict[str, float]]]] = []
    for i, cambios in enumerate(candidatos, start=1):
        validacion, test, error = [], [], ""
        for incremento in incrementos:
            avisar(
                f"Configuración {i} de {len(candidatos)} ({texto_hiperparametros(cambios)}), "
                f"incremento {incremento.numero} de {len(incrementos)}..."
            )
            try:
                m_val, m_test = _evaluar_en_incremento(aplicar_hiperparametros(modelo, cambios), incremento, horizonte)
            except Exception as exc:  # se anota y se sigue con la siguiente configuración
                error = str(exc)
                hechos += len(incrementos) - incremento.numero + 1
                break
            validacion.append(m_val)
            test.append(m_test)
            hechos += 1
        valor = float(np.mean([m[metrica] for m in validacion])) if not error else float("inf")
        filas_candidatos.append({
            "Configuración": i,
            "Hiperparámetros": texto_hiperparametros(cambios),
            f"{metrica.upper()} medio en validación": valor,
            "Error": error,
        })
        if not error:
            evaluaciones.append((cambios, validacion, test))

    if not evaluaciones:
        errores = "; ".join(f["Error"] for f in filas_candidatos if f["Error"])
        raise RuntimeError(f"No se pudo evaluar ninguna configuración. {errores}")

    mejores, mejor_validacion, mejor_test = min(
        evaluaciones, key=lambda e: np.mean([m[metrica] for m in e[1]])
    )
    generales = _media(mejor_test)

    avisar("Entrenando el modelo final con los datos más recientes...")
    ultimo = incrementos[-1]
    final = evaluar_modelo(
        aplicar_hiperparametros(modelo, mejores),
        pd.concat([ultimo.entrenamiento, ultimo.validacion]),
        ultimo.test,
        horizonte=horizonte,
    )
    hechos = total
    avisar("Optimización terminada.")

    por_incremento = pd.DataFrame([
        {
            **inc.filas(),
            f"{metrica.upper()} validación": m_val[metrica],
            "MAPE test (%)": m_test["mape"],
            "MAE test (MW)": m_test["mae"],
            "RMSE test (MW)": m_test["rmse"],
        }
        for inc, m_val, m_test in zip(incrementos, mejor_validacion, mejor_test)
    ])

    ventanas = describir_ventanas(incrementos)
    final.optimizacion = {
        "metodo_busqueda": METODOS_BUSQUEDA[metodo],
        "metrica_seleccion": metrica,
        "n_incrementos": len(incrementos),
        "n_candidatos": len(candidatos),
        "ventanas": ventanas,
        "mejores_hiperparametros": dict(mejores),
        "metricas_ultimo_incremento": dict(final.metricas_test),
        "por_incremento": por_incremento.to_dict(orient="records"),
    }
    # La métrica general del modelo optimizado es la media del test de los incrementos.
    final.metricas_test = generales

    return ResultadoOptimizacion(
        resultado=final,
        metodo_busqueda=METODOS_BUSQUEDA[metodo],
        metrica=metrica,
        mejores_hiperparametros=dict(mejores),
        candidatos=pd.DataFrame(filas_candidatos).sort_values(
            f"{metrica.upper()} medio en validación", kind="stable"
        ).reset_index(drop=True),
        por_incremento=por_incremento,
        metricas_generales=generales,
    )


def resumen_optimizacion(optimizacion: ResultadoOptimizacion) -> str:
    """Texto corto con el resultado, para la interfaz."""
    from src.datos_demanda import numero

    m = optimizacion.metricas_generales
    return (
        f"{optimizacion.metodo_busqueda}: {len(optimizacion.candidatos)} configuraciones probadas "
        f"en {optimizacion.n_incrementos} incrementos.\n"
        f"Mejor configuración: {texto_hiperparametros(optimizacion.mejores_hiperparametros)}.\n"
        f"Métrica general (media del test de los incrementos): MAPE {numero(m['mape'], 2)} % · "
        f"MAE {numero(m['mae'], 0)} MW · RMSE {numero(m['rmse'], 0)} MW."
    )
