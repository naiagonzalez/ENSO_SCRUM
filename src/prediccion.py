"""Modelos de predicción de la demanda eléctrica (historia #1, con #2, #3 y #4).

Este módulo trabaja con la serie limpia que devuelve `purificacion.purificar_serie`:
una `pd.Series` de demanda real con las fechas como índice.

Incluye tres métodos, todos con la misma forma de uso (`ajustar` y `predecir`):

- `ModeloRegresion`: regresión con variables de calendario (hora del día,
  día de la semana, época del año, festivos) y con la demanda del día
  anterior, de dos días antes y de la semana anterior. Por defecto usa
  gradient boosting de scikit-learn; también admite Ridge. Predice día a día
  y corrige las primeras horas con el error que estaba cometiendo justo
  antes de empezar a predecir.
- `ModeloHoltWinters`: suavizado exponencial triple (Holt-Winters) de
  statsmodels, con estacionalidad diaria.
- `ModeloIngenuoEstacional`: repite lo que pasó en el mismo momento de la
  semana (o el día) anterior. Sirve de referencia: un modelo que no lo
  mejore no aporta nada.

Cómo se evalúa: el modelo se entrena solo con la ventana de entrenamiento.
Después se recorre la ventana de test por bloques (un día por defecto) y en
cada bloque se predice usando solo los datos anteriores a ese bloque. Así se
mide el error que tendría el modelo prediciendo de verdad un día por delante,
y no el error de adivinar el siguiente valor conociendo el anterior.

Con nuestros datos (entrenamiento hasta octubre de 2026, test noviembre de
2026), la regresión con gradient boosting queda en torno al 2 % de MAPE a 24
horas, dentro del objetivo del cliente (1,5 %-2 %).
"""
from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

VERSION_FORMATO = 1

# Festivos nacionales de España en el periodo de los datos. La demanda de
# un festivo se parece más a la de un domingo que a la de un día laborable.
FESTIVOS_NACIONALES = frozenset(
    pd.to_datetime(
        [
            "2025-01-01", "2025-01-06", "2025-04-18", "2025-05-01", "2025-08-15",
            "2025-10-12", "2025-11-01", "2025-12-06", "2025-12-08", "2025-12-25",
            "2026-01-01", "2026-01-06", "2026-04-03", "2026-05-01", "2026-08-15",
            "2026-10-12", "2026-11-01", "2026-12-06", "2026-12-08", "2026-12-25",
            "2027-01-01", "2027-01-06", "2027-03-26", "2027-05-01", "2027-08-15",
            "2027-10-12", "2027-11-01", "2027-12-06", "2027-12-08", "2027-12-25",
        ]
    ).date
)


# --------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------

def calcular_metricas(reales: pd.Series | np.ndarray, predichos: pd.Series | np.ndarray) -> dict[str, float]:
    """MAE, RMSE y MAPE (%) entre valores reales y predichos.

    Los pares con algún valor no finito se ignoran. El MAPE no tiene en
    cuenta los reales iguales a 0, porque ahí no se puede dividir.
    """
    real = np.asarray(reales, dtype=float)
    pred = np.asarray(predichos, dtype=float)
    if real.shape != pred.shape:
        raise ValueError("Los valores reales y los predichos tienen que tener la misma longitud.")
    validos = np.isfinite(real) & np.isfinite(pred)
    if not validos.any():
        raise ValueError("No hay ningún par de valores válido para calcular las métricas.")
    real, pred = real[validos], pred[validos]
    error = real - pred
    no_cero = real != 0
    mape = float(np.mean(np.abs(error[no_cero] / real[no_cero])) * 100) if no_cero.any() else float("nan")
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape": mape,
        "n": int(validos.sum()),
    }


# --------------------------------------------------------------------------
# Utilidades de series
# --------------------------------------------------------------------------

def paso_de(serie: pd.Series) -> pd.Timedelta:
    """Paso temporal de la serie (el intervalo más frecuente entre dos fechas)."""
    if not isinstance(serie.index, pd.DatetimeIndex):
        raise TypeError("La serie tiene que tener fechas como índice.")
    if len(serie) < 2:
        raise ValueError("Hacen falta al menos dos valores para saber el paso temporal.")
    diferencias = pd.Series(serie.index).diff().dropna()
    return diferencias[diferencias > pd.Timedelta(0)].mode().iloc[0]


def _indice_futuro(historia: pd.Series, n_pasos: int, paso: pd.Timedelta) -> pd.DatetimeIndex:
    return pd.date_range(historia.index[-1] + paso, periods=n_pasos, freq=paso)


def _comprobar_historia(historia: pd.Series, n_pasos: int) -> None:
    if not isinstance(historia, pd.Series) or not isinstance(historia.index, pd.DatetimeIndex):
        raise TypeError("La historia tiene que ser una serie con fechas como índice.")
    if historia.dropna().empty:
        raise ValueError("La historia no tiene datos.")
    if not isinstance(n_pasos, (int, np.integer)) or n_pasos < 1:
        raise ValueError("El número de pasos a predecir tiene que ser un entero mayor que 0.")


# --------------------------------------------------------------------------
# Modelos
# --------------------------------------------------------------------------

class ModeloBase:
    """Lo que comparten todos los modelos: datos de la serie y descripción."""

    nombre = "base"
    metodo = ""
    libreria = ""

    def __init__(self) -> None:
        self.paso: pd.Timedelta | None = None
        self.variable: str = ""
        self.entrenado_desde: pd.Timestamp | None = None
        self.entrenado_hasta: pd.Timestamp | None = None

    def _registrar_serie(self, serie: pd.Series) -> pd.Series:
        if not isinstance(serie, pd.Series) or not isinstance(serie.index, pd.DatetimeIndex):
            raise TypeError("Para entrenar hace falta una serie con fechas como índice.")
        limpia = serie.dropna().astype(float).sort_index()
        if len(limpia) < 2:
            raise ValueError("No hay datos suficientes para entrenar el modelo.")
        self.paso = paso_de(limpia)
        self.variable = str(serie.name or "Real")
        self.entrenado_desde = limpia.index.min()
        self.entrenado_hasta = limpia.index.max()
        return limpia

    def _comprobar_entrenado(self) -> None:
        if self.paso is None:
            raise RuntimeError("El modelo todavía no se ha entrenado.")

    def hiperparametros(self) -> dict[str, Any]:
        return {}

    def descripcion(self) -> str:
        paso = _texto_timedelta(self.paso) if self.paso is not None else "sin entrenar"
        return (
            f"{self.metodo} ({self.libreria}). Variable observada: {self.variable or '-'}. "
            f"Paso temporal: {paso}."
        )

    # Se sobrescriben en cada modelo
    def ajustar(self, serie: pd.Series) -> "ModeloBase":  # pragma: no cover
        raise NotImplementedError

    def predecir(self, historia: pd.Series, n_pasos: int) -> pd.Series:  # pragma: no cover
        raise NotImplementedError

    def valores_ajustados(self, serie: pd.Series) -> pd.Series:  # pragma: no cover
        raise NotImplementedError


class ModeloIngenuoEstacional(ModeloBase):
    """Repite el valor del mismo momento de la temporada anterior."""

    nombre = "ingenuo_estacional"
    metodo = "Ingenuo estacional (repetir la temporada anterior)"
    libreria = "pandas"

    def __init__(self, temporada: str = "7D") -> None:
        super().__init__()
        self.temporada = pd.Timedelta(temporada)
        if self.temporada <= pd.Timedelta(0):
            raise ValueError("La temporada tiene que ser un intervalo positivo.")

    def hiperparametros(self) -> dict[str, Any]:
        return {"temporada": _texto_timedelta(self.temporada)}

    def ajustar(self, serie: pd.Series) -> "ModeloIngenuoEstacional":
        self._registrar_serie(serie)
        return self

    def predecir(self, historia: pd.Series, n_pasos: int) -> pd.Series:
        self._comprobar_entrenado()
        _comprobar_historia(historia, n_pasos)
        indice = _indice_futuro(historia, n_pasos, self.paso)
        extendida = historia.astype(float).sort_index()
        ultimo_conocido = float(extendida.dropna().iloc[-1])
        pasos_temporada = max(1, int(self.temporada / self.paso))
        trozos = []
        # Se avanza de temporada en temporada: dentro de una misma temporada
        # todos los valores de referencia ya existen.
        for desde in range(0, n_pasos, pasos_temporada):
            instantes = indice[desde: desde + pasos_temporada]
            valores = extendida.reindex(instantes - self.temporada).to_numpy()
            trozo = pd.Series(np.where(np.isnan(valores), ultimo_conocido, valores), index=instantes)
            trozos.append(trozo)
            extendida = pd.concat([extendida, trozo])
        return pd.concat(trozos).rename(self.variable)

    def valores_ajustados(self, serie: pd.Series) -> pd.Series:
        self._comprobar_entrenado()
        desplazada = serie.copy()
        desplazada.index = desplazada.index + self.temporada
        return desplazada.reindex(serie.index).rename(self.variable)


class ModeloRegresion(ModeloBase):
    """Regresión con calendario y demanda de días anteriores.

    Para predecir un instante usa:
      - la hora del día (seno y coseno, para que las 23:55 y las 00:00 queden cerca),
      - el día de la semana y si es festivo nacional,
      - la época del año (seno y coseno del día del año),
      - la demanda a la misma hora 1, 2 y 7 días antes (`retardos_dias`).

    Como el retardo más corto es de un día, puede predecir un día entero de
    una vez sin necesitar valores que todavía no existen. Para horizontes
    más largos predice día a día y usa sus propias predicciones como
    retardos de los días siguientes.

    `correccion_horas`: al empezar a predecir, mira cuánto se estaba
    equivocando el modelo en la última hora conocida y suma ese error a las
    predicciones, cada vez con menos peso (se reduce a un tercio cada
    `correccion_horas` horas). Con 0 no se corrige.

    `parametros_regresor`: hiperparámetros del regresor de scikit-learn que
    se quieren cambiar (por ejemplo `{"learning_rate": 0.1}` o
    `{"alpha": 10.0}`). Los usa el optimizador de la historia #5; sin
    indicarlos se usan los valores de siempre.
    """

    nombre = "regresion"
    libreria = "scikit-learn"
    ESTIMADORES = ("gradient_boosting", "ridge")

    def __init__(
        self,
        estimador: str = "gradient_boosting",
        retardos_dias: tuple[int, ...] = (1, 2, 7),
        correccion_horas: float = 6.0,
        semilla: int = 0,
        parametros_regresor: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if estimador not in self.ESTIMADORES:
            raise ValueError(f"Estimador no válido. Opciones: {', '.join(self.ESTIMADORES)}.")
        if not retardos_dias or min(retardos_dias) < 1:
            raise ValueError("Los retardos tienen que ser números de días mayores o iguales que 1.")
        if correccion_horas < 0:
            raise ValueError("La corrección no puede ser negativa.")
        self.estimador = estimador
        self.retardos_dias = tuple(sorted(set(int(d) for d in retardos_dias)))
        self.correccion_horas = float(correccion_horas)
        self.semilla = semilla
        self.parametros_regresor = dict(parametros_regresor or {})
        self.regresor = self._crear_regresor()
        self.columnas: list[str] = []

    @property
    def metodo(self) -> str:  # type: ignore[override]
        if self.estimador == "ridge":
            return "Regresión lineal Ridge con calendario y retardos diarios"
        return "Gradient boosting (HistGradientBoosting) con calendario y retardos diarios"

    def _crear_regresor(self):
        if self.estimador == "ridge":
            regresor = Ridge(alpha=1.0)
        else:
            regresor = HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.05, random_state=self.semilla
            )
        # Los modelos guardados antes de la historia #5 no tienen este atributo.
        cambios = getattr(self, "parametros_regresor", None) or {}
        if cambios:
            regresor.set_params(**cambios)
        return regresor

    def hiperparametros(self) -> dict[str, Any]:
        params = {
            "estimador": self.estimador,
            "retardos_dias": list(self.retardos_dias),
            "correccion_horas": self.correccion_horas,
        }
        claves = ("alpha",) if self.estimador == "ridge" else (
            "max_iter", "learning_rate", "max_leaf_nodes", "min_samples_leaf", "l2_regularization", "random_state",
        )
        todos = self.regresor.get_params()
        params.update({k: todos[k] for k in claves if k in todos})
        return params

    def _caracteristicas(self, indice: pd.DatetimeIndex, serie: pd.Series) -> pd.DataFrame:
        minuto_dia = (indice.hour * 60 + indice.minute) / 1440 * 2 * np.pi
        dia_anio = indice.day_of_year / 365.25 * 2 * np.pi
        datos: dict[str, np.ndarray] = {
            "hora_sen": np.sin(minuto_dia),
            "hora_cos": np.cos(minuto_dia),
            "anio_sen": np.sin(dia_anio),
            "anio_cos": np.cos(dia_anio),
            "festivo": np.fromiter((d in FESTIVOS_NACIONALES for d in indice.date), float, len(indice)),
        }
        for dia in range(7):
            datos[f"dia_semana_{dia}"] = (indice.day_of_week == dia).astype(float)
        for dias in self.retardos_dias:
            datos[f"demanda_hace_{dias}d"] = serie.reindex(indice - pd.Timedelta(days=dias)).to_numpy()
        return pd.DataFrame(datos, index=indice)

    def ajustar(self, serie: pd.Series) -> "ModeloRegresion":
        limpia = self._registrar_serie(serie)
        X = self._caracteristicas(limpia.index, limpia)
        utiles = X.notna().all(axis=1)
        if utiles.sum() < 10:
            raise ValueError(
                f"Hacen falta más datos: el modelo necesita al menos {max(self.retardos_dias)} días "
                "de historia antes de las fechas de entrenamiento."
            )
        self.columnas = list(X.columns)
        self.regresor = self._crear_regresor()
        self.regresor.fit(X[utiles], limpia[utiles])
        return self

    def valores_ajustados(self, serie: pd.Series) -> pd.Series:
        self._comprobar_entrenado()
        X = self._caracteristicas(serie.index, serie)
        utiles = X.notna().all(axis=1)
        salida = pd.Series(np.nan, index=serie.index, name=self.variable)
        if utiles.any():
            salida[utiles] = self.regresor.predict(X[utiles])
        return salida

    def _error_reciente(self, historia: pd.Series) -> float:
        """Error medio del modelo en la última hora conocida de la historia."""
        pasos_hora = max(1, int(pd.Timedelta(hours=1) / self.paso))
        ultimos = historia.dropna().iloc[-pasos_hora:]
        X = self._caracteristicas(ultimos.index, historia)
        utiles = X.notna().all(axis=1)
        if not utiles.any():
            return 0.0
        error = ultimos[utiles] - self.regresor.predict(X[utiles])
        return float(error.mean())

    def predecir(self, historia: pd.Series, n_pasos: int) -> pd.Series:
        self._comprobar_entrenado()
        _comprobar_historia(historia, n_pasos)
        extendida = historia.astype(float).sort_index()
        pasos_bloque = max(1, int(pd.Timedelta(days=min(self.retardos_dias)) / self.paso))
        predicciones = []
        pendientes = n_pasos
        while pendientes > 0:
            n_bloque = min(pasos_bloque, pendientes)
            indice = _indice_futuro(extendida, n_bloque, self.paso)
            X = self._caracteristicas(indice, extendida)
            if X.isna().any().any():
                # Si falta algún día de referencia, se rellena con el último valor conocido.
                X = X.fillna(float(extendida.dropna().iloc[-1]))
            bloque = pd.Series(self.regresor.predict(X), index=indice)
            predicciones.append(bloque)
            extendida = pd.concat([extendida, bloque])
            pendientes -= n_bloque
        prediccion = pd.concat(predicciones)

        if self.correccion_horas > 0:
            error = self._error_reciente(historia)
            pasos_desde_inicio = np.arange(1, n_pasos + 1)
            pasos_escala = self.correccion_horas * pd.Timedelta(hours=1) / self.paso
            prediccion = prediccion + error * np.exp(-pasos_desde_inicio / pasos_escala)
        return prediccion.rename(self.variable)


class ModeloHoltWinters(ModeloBase):
    """Suavizado exponencial triple (Holt-Winters) con estacionalidad diaria.

    Se ajusta con los últimos `dias_ajuste` días de la historia disponible.
    Para predecir a partir de otro momento se vuelve a ajustar con los días
    anteriores a ese momento, porque el modelo depende del estado al final
    de la serie (nivel, tendencia y estacionalidad).
    """

    nombre = "holt_winters"
    metodo = "Suavizado exponencial triple (Holt-Winters) con estacionalidad diaria"
    libreria = "statsmodels"

    def __init__(self, dias_ajuste: int = 28, tendencia: str | None = None, estacionalidad: str = "add") -> None:
        super().__init__()
        if dias_ajuste < 2:
            raise ValueError("Holt-Winters necesita al menos 2 días para ajustar la estacionalidad diaria.")
        self.dias_ajuste = int(dias_ajuste)
        self.tendencia = tendencia
        self.estacionalidad = estacionalidad
        self.parametros_ajustados: dict[str, float] = {}

    def hiperparametros(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "dias_ajuste": self.dias_ajuste,
            "tendencia": self.tendencia,
            "estacionalidad": self.estacionalidad,
            "periodo_estacional_pasos": self._periodo() if self.paso is not None else None,
        }
        params.update(self.parametros_ajustados)
        return params

    def _periodo(self) -> int:
        return max(2, int(pd.Timedelta(days=1) / self.paso))

    def _ajustar_tramo(self, historia: pd.Series):
        from statsmodels.tools.sm_exceptions import ConvergenceWarning
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        tramo = historia.dropna()
        tramo = tramo[tramo.index > tramo.index[-1] - pd.Timedelta(days=self.dias_ajuste)]
        tramo = tramo.asfreq(self.paso).interpolate(limit_direction="both")
        if len(tramo) < 2 * self._periodo():
            raise ValueError("Holt-Winters necesita al menos dos días completos de datos.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            ajuste = ExponentialSmoothing(
                tramo.to_numpy(),
                trend=self.tendencia,
                seasonal=self.estacionalidad,
                seasonal_periods=self._periodo(),
                initialization_method="estimated",
            ).fit(optimized=True)
        return tramo, ajuste

    def ajustar(self, serie: pd.Series) -> "ModeloHoltWinters":
        limpia = self._registrar_serie(serie)
        _, ajuste = self._ajustar_tramo(limpia)
        self.parametros_ajustados = {
            clave: round(float(ajuste.params[clave]), 4)
            for clave in ("smoothing_level", "smoothing_trend", "smoothing_seasonal")
            if ajuste.params.get(clave) is not None and np.isfinite(ajuste.params[clave])
        }
        return self

    def valores_ajustados(self, serie: pd.Series) -> pd.Series:
        self._comprobar_entrenado()
        tramo, ajuste = self._ajustar_tramo(serie)
        return pd.Series(ajuste.fittedvalues, index=tramo.index, name=self.variable)

    def predecir(self, historia: pd.Series, n_pasos: int) -> pd.Series:
        self._comprobar_entrenado()
        _comprobar_historia(historia, n_pasos)
        tramo, ajuste = self._ajustar_tramo(historia.sort_index())
        indice = _indice_futuro(tramo, n_pasos, self.paso)
        return pd.Series(ajuste.forecast(n_pasos), index=indice, name=self.variable)


def modelos_por_defecto() -> list[ModeloBase]:
    """Los modelos que se comparan si no se indica otra cosa."""
    return [
        ModeloRegresion(estimador="gradient_boosting"),
        ModeloRegresion(estimador="ridge"),
        ModeloHoltWinters(),
        ModeloIngenuoEstacional(temporada="7D"),
    ]


# --------------------------------------------------------------------------
# Separación, evaluación y selección
# --------------------------------------------------------------------------

def separar_train_test(
    serie: pd.Series,
    tam_test: str | int,
    tam_train: str | int | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Separa la serie en entrenamiento y test con ventanas temporales ordenadas.

    El test es el tramo final de la serie y el entrenamiento, el tramo justo
    anterior. Los tamaños pueden ser un número de pasos (int) o una duración
    ("30D", "12h"...). Si `tam_train` es None, el entrenamiento usa todo lo
    anterior al test. Nunca se separa de forma aleatoria.
    """
    if not isinstance(serie.index, pd.DatetimeIndex):
        raise TypeError("La serie tiene que tener fechas como índice.")
    serie = serie.sort_index()
    if serie.empty:
        raise ValueError("No hay datos que separar.")

    def a_pasos(tam: str | int, nombre: str) -> int:
        if isinstance(tam, (int, np.integer)):
            n = int(tam)
        else:
            duracion = pd.Timedelta(tam)
            n = int(duracion / paso_de(serie))
        if n < 1:
            raise ValueError(f"El tamaño de la ventana de {nombre} tiene que ser mayor que 0.")
        return n

    n_test = a_pasos(tam_test, "test")
    n_train = a_pasos(tam_train, "entrenamiento") if tam_train is not None else len(serie) - n_test
    if n_train < 1 or n_train + n_test > len(serie):
        raise ValueError(
            "No hay datos suficientes para esta separación: hacen falta "
            f"{max(n_train, 1) + n_test} valores y la serie tiene {len(serie)}."
        )
    test = serie.iloc[len(serie) - n_test:]
    train = serie.iloc[len(serie) - n_test - n_train: len(serie) - n_test]
    return train, test


def separar_desde_consola(
    serie: pd.Series,
    entrada: Callable[[str], str] = input,
    salida: Callable[[str], None] = print,
) -> tuple[pd.Series, pd.Series] | None:
    """Pide por consola los tamaños de las ventanas y separa la serie.

    Acepta duraciones ("30D", "12h") o números de pasos. Si no hay datos
    suficientes, explica el motivo y cancela la separación (devuelve None).
    Si sale bien, muestra cuántas filas tiene cada conjunto.
    """
    salida(
        f"\n--- Separación en entrenamiento y test ({len(serie)} valores, "
        f"del {serie.index.min()} al {serie.index.max()}) ---"
    )
    salida("Puedes indicar una duración (por ejemplo 30D o 12h) o un número de pasos.")
    tam_test = entrada("Tamaño de la ventana de test: ").strip()
    tam_train = entrada("Tamaño de la ventana de entrenamiento (vacío = todo lo anterior): ").strip()
    try:
        train, test = separar_train_test(
            serie,
            _leer_tamano(tam_test),
            _leer_tamano(tam_train) if tam_train else None,
        )
    except ValueError as exc:
        salida(f"[Error en la separación] {exc} Se cancela la separación.")
        return None
    salida(f"Entrenamiento: {len(train)} filas ({train.index.min()} - {train.index.max()})")
    salida(f"Test: {len(test)} filas ({test.index.min()} - {test.index.max()})")
    salida("[OK] Separación realizada correctamente.")
    return train, test


def _leer_tamano(texto: str) -> str | int:
    if texto.isdigit():
        return int(texto)
    try:
        pd.Timedelta(texto)
    except ValueError as exc:
        raise ValueError(f"'{texto}' no es un tamaño válido.") from exc
    return texto


@dataclass
class ResultadoEvaluacion:
    """Todo lo que sale de entrenar y evaluar un modelo."""

    modelo: ModeloBase
    metricas_test: dict[str, float]
    metricas_entrenamiento: dict[str, float]
    prediccion_test: pd.Series
    horizonte: str
    periodo_train: tuple[pd.Timestamp, pd.Timestamp]
    periodo_test: tuple[pd.Timestamp, pd.Timestamp]
    errores: list[str] = field(default_factory=list)
    # Solo en los modelos que salen del optimizador (historia #5): cómo se
    # optimizaron y la métrica de cada incremento. Ver `optimizacion.py`.
    optimizacion: dict[str, Any] | None = None

    @property
    def nombre(self) -> str:
        return self.modelo.metodo


def evaluar_modelo(
    modelo: ModeloBase,
    train: pd.Series,
    test: pd.Series,
    horizonte: str = "1D",
) -> ResultadoEvaluacion:
    """Entrena con `train` y mide el error sobre `test` prediciendo por bloques.

    El test se recorre en bloques de `horizonte`. Cada bloque se predice solo
    con los datos anteriores a él (entrenamiento más la parte del test que ya
    habría pasado). El modelo no se vuelve a entrenar con datos de test.
    """
    if test.dropna().empty:
        raise ValueError("La ventana de test no tiene datos.")
    if train.index.max() >= test.index.min():
        raise ValueError("El entrenamiento tiene que acabar antes de que empiece el test.")

    modelo.ajustar(train)
    paso = modelo.paso
    pasos_bloque = max(1, int(pd.Timedelta(horizonte) / paso))
    completa = pd.concat([train, test]).sort_index()

    indice_test = pd.date_range(test.index.min(), test.index.max(), freq=paso)
    trozos = []
    for inicio in range(0, len(indice_test), pasos_bloque):
        instantes = indice_test[inicio: inicio + pasos_bloque]
        historia = completa[completa.index < instantes[0]]
        trozos.append(modelo.predecir(historia, len(instantes)))
    prediccion = pd.concat(trozos)

    metricas_test = calcular_metricas(test, prediccion.reindex(test.index))
    ajustados = modelo.valores_ajustados(train)
    metricas_train = calcular_metricas(train.reindex(ajustados.index), ajustados)

    return ResultadoEvaluacion(
        modelo=modelo,
        metricas_test=metricas_test,
        metricas_entrenamiento=metricas_train,
        prediccion_test=prediccion,
        horizonte=_texto_timedelta(pd.Timedelta(horizonte)),
        periodo_train=(train.index.min(), train.index.max()),
        periodo_test=(test.index.min(), test.index.max()),
    )


def crear_y_evaluar_modelos(
    train: pd.Series,
    test: pd.Series,
    modelos: list[ModeloBase] | None = None,
    horizonte: str = "1D",
    metrica: str = "mape",
) -> list[ResultadoEvaluacion]:
    """Evalúa varios modelos y los devuelve ordenados de mejor a peor.

    Si un modelo falla, no se para todo: se queda al final de la lista con
    el error anotado, para poder mostrarlo al usuario.
    """
    if metrica not in ("mae", "rmse", "mape"):
        raise ValueError("La métrica tiene que ser 'mae', 'rmse' o 'mape'.")
    resultados: list[ResultadoEvaluacion] = []
    fallidos: list[ResultadoEvaluacion] = []
    for modelo in modelos if modelos is not None else modelos_por_defecto():
        try:
            resultados.append(evaluar_modelo(modelo, train, test, horizonte))
        except Exception as exc:  # se informa del fallo y se sigue con el resto
            fallidos.append(
                ResultadoEvaluacion(
                    modelo=modelo,
                    metricas_test={metrica: float("inf")},
                    metricas_entrenamiento={},
                    prediccion_test=pd.Series(dtype=float),
                    horizonte=horizonte,
                    periodo_train=(train.index.min(), train.index.max()),
                    periodo_test=(test.index.min(), test.index.max()),
                    errores=[str(exc)],
                )
            )
    def clave(r: ResultadoEvaluacion) -> float:
        valor = r.metricas_test.get(metrica, float("inf"))
        return valor if np.isfinite(valor) else float("inf")

    resultados.sort(key=clave)
    if not resultados:
        raise RuntimeError("Ningún modelo se ha podido entrenar. " + "; ".join(f.errores[0] for f in fallidos))
    return resultados + fallidos


def tabla_resultados(resultados: list[ResultadoEvaluacion]) -> pd.DataFrame:
    """Tabla para mostrar la comparación de modelos."""
    filas = []
    for r in resultados:
        filas.append(
            {
                "modelo": r.nombre,
                "MAPE test (%)": r.metricas_test.get("mape"),
                "MAE test (MW)": r.metricas_test.get("mae"),
                "RMSE test (MW)": r.metricas_test.get("rmse"),
                "MAPE entrenamiento (%)": r.metricas_entrenamiento.get("mape"),
                "error": "; ".join(r.errores),
            }
        )
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------
# Previsión de ventanas (historias #3 y #4)
# --------------------------------------------------------------------------

def pronosticar(modelo: ModeloBase, historia: pd.Series, horizonte: str | int) -> pd.DataFrame:
    """Previsión a partir del final de `historia`.

    `horizonte` puede ser un número de pasos o una duración ("1D", "7D").
    Devuelve una tabla con la fecha y la demanda predicha en MW.
    """
    modelo._comprobar_entrenado()
    if isinstance(horizonte, (int, np.integer)):
        n = int(horizonte)
    else:
        try:
            n = int(pd.Timedelta(horizonte) / modelo.paso)
        except ValueError as exc:
            raise ValueError(f"'{horizonte}' no es un horizonte válido. Usa, por ejemplo, 12h, 1D o 288.") from exc
    prediccion = modelo.predecir(historia, n)
    return pd.DataFrame({"Hora": prediccion.index, "Demanda_Predicha_MW": prediccion.to_numpy()})


def generar_curva_prevista(
    modelo: ModeloBase,
    serie: pd.Series,
    inicio: str | pd.Timestamp,
    fin: str | pd.Timestamp,
    horizonte: str = "1D",
) -> pd.Series:
    """Curva prevista para toda la ventana [inicio, fin] de una serie cargada.

    Se predice por bloques de `horizonte` usando solo lo anterior a cada
    bloque, igual que en la evaluación. Es la curva que hay que comparar
    con la demanda real y la programada en el visualizador (#4).
    """
    modelo._comprobar_entrenado()
    inicio, fin = pd.Timestamp(inicio), pd.Timestamp(fin)
    if fin < inicio:
        raise ValueError("La fecha final de la ventana es anterior a la inicial.")
    if serie[serie.index < inicio].dropna().empty:
        raise ValueError("Hace falta historia anterior al inicio de la ventana para poder predecirla.")
    indice = pd.date_range(inicio, fin, freq=modelo.paso)
    pasos_bloque = max(1, int(pd.Timedelta(horizonte) / modelo.paso))
    trozos = []
    for desde in range(0, len(indice), pasos_bloque):
        instantes = indice[desde: desde + pasos_bloque]
        trozos.append(modelo.predecir(serie[serie.index < instantes[0]], len(instantes)))
    return pd.concat(trozos).rename("Prevista_modelo")


# --------------------------------------------------------------------------
# Guardar y cargar modelos (historia #2)
# --------------------------------------------------------------------------

FORMATOS_MODELO = (".joblib", ".pkl")


def guardar_modelo(resultado: ResultadoEvaluacion, ruta: str | Path) -> Path:
    """Guarda el modelo entrenado con toda su información.

    El formato depende de la extensión: `.joblib` (por defecto) usa joblib y
    `.pkl` usa pickle, la biblioteca estándar de Python. Si la ruta no tiene
    ninguna de las dos, se guarda como `.joblib`. En el README están las
    diferencias entre los dos métodos.
    """
    import sklearn

    destino = Path(ruta)
    if destino.suffix.lower() not in FORMATOS_MODELO:
        destino = destino.with_name(destino.name + ".joblib")
    destino.parent.mkdir(parents=True, exist_ok=True)
    modelo = resultado.modelo
    paquete = {
        "version_formato": VERSION_FORMATO,
        "modelo": modelo,
        "nombre_modelo": modelo.nombre,
        "metodo": modelo.metodo,
        "libreria": modelo.libreria,
        "descripcion": modelo.descripcion(),
        "variable_observada": modelo.variable,
        "paso_temporal": _texto_timedelta(modelo.paso),
        "hiperparametros": modelo.hiperparametros(),
        "metricas_test": resultado.metricas_test,
        "metricas_entrenamiento": resultado.metricas_entrenamiento,
        "metrica_general": resultado.metricas_test.get("mape"),
        "horizonte_evaluacion": resultado.horizonte,
        "periodo_train": [str(f) for f in resultado.periodo_train],
        "periodo_test": [str(f) for f in resultado.periodo_test],
        "optimizacion": resultado.optimizacion,
        "guardado_en": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versiones": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }
    if destino.suffix.lower() == ".pkl":
        with destino.open("wb") as archivo:
            pickle.dump(paquete, archivo, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        joblib.dump(paquete, destino)
    return destino


def cargar_modelo(ruta: str | Path) -> dict[str, Any]:
    """Carga un modelo guardado (.joblib o .pkl) y comprueba que el archivo es válido.

    Solo hay que abrir modelos de confianza: tanto pickle como joblib pueden
    ejecutar código al cargar un archivo manipulado.
    """
    origen = Path(ruta)
    if not origen.exists():
        raise FileNotFoundError(f"No existe el archivo: {origen}")
    if not origen.is_file():
        raise ValueError(f"La ruta no es un archivo: {origen}")
    try:
        if origen.suffix.lower() == ".pkl":
            with origen.open("rb") as archivo:
                paquete = pickle.load(archivo)
        else:
            paquete = joblib.load(origen)
    except Exception as exc:
        raise ValueError(f"Archivo corrupto o con un formato no reconocido: {origen.name}") from exc
    if not isinstance(paquete, dict) or not isinstance(paquete.get("modelo"), ModeloBase):
        raise ValueError(f"'{origen.name}' no contiene un modelo de predicción de esta aplicación.")
    return paquete


def cargar_modelo_desde_consola(
    entrada: Callable[[str], str] = input,
    salida: Callable[[str], None] = print,
) -> dict[str, Any] | None:
    """Pide la ruta de un modelo por consola hasta que se cargue bien.

    Si el archivo no existe o está corrupto, muestra el error y deja probar
    con otro. Con una respuesta vacía se cancela (devuelve None).
    """
    while True:
        ruta = entrada("Ruta del modelo (.joblib o .pkl, vacío para cancelar): ").strip().strip('"')
        if not ruta:
            salida("Carga cancelada.")
            return None
        try:
            paquete = cargar_modelo(ruta)
        except (FileNotFoundError, ValueError) as exc:
            salida(f"[Error al cargar el modelo] {exc}. Prueba con otro archivo.")
            continue
        salida(describir_modelo(paquete))
        return paquete


def describir_modelo(paquete: dict[str, Any]) -> str:
    """Texto con la información del modelo cargado (criterios de la historia #2)."""
    test = paquete.get("metricas_test", {})
    train = paquete.get("metricas_entrenamiento", {})
    lineas = [
        "Modelo recuperado correctamente.",
        f"Descripción: {_descripcion_breve(paquete.get('descripcion', '-'))}",
        f"Variable observada: {paquete.get('variable_observada', '-')}",
        f"Paso temporal: {paquete.get('paso_temporal', '-')}",
        f"Método: {paquete.get('metodo', '-')} ({paquete.get('libreria', '-')})",
        "Hiperparámetros:",
    ]
    for clave, valor in paquete.get("hiperparametros", {}).items():
        lineas.append(f"  - {clave}: {valor}")
    lineas.append(f"Métricas en test (horizonte {paquete.get('horizonte_evaluacion', '-')}):")
    lineas.append(_texto_metricas(test))
    if train:
        lineas.append("Métricas en entrenamiento:")
        lineas.append(_texto_metricas(train))
    lineas.append(f"Entrenado con datos de {' a '.join(paquete.get('periodo_train', ['-', '-']))}")
    optimizacion = paquete.get("optimizacion")
    if optimizacion:
        lineas.append(
            f"Modelo optimizado: {optimizacion.get('metodo_busqueda', '-')}, "
            f"{optimizacion.get('n_incrementos', '-')} incrementos. Las métricas en test son "
            "la media del test de cada incremento."
        )
    return "\n".join(lineas)


def _descripcion_breve(descripcion: str) -> str:
    """La descripción sin la variable y el paso, que se muestran en sus propias líneas."""
    corte = descripcion.find(". Variable observada")
    return descripcion[:corte] + "." if corte > 0 else descripcion


def _texto_metricas(metricas: dict[str, float]) -> str:
    def fmt(clave: str, unidad: str) -> str:
        valor = metricas.get(clave)
        return f"{valor:.2f}{unidad}" if isinstance(valor, (int, float)) and np.isfinite(valor) else "-"

    return f"  MAPE {fmt('mape', ' %')} | MAE {fmt('mae', ' MW')} | RMSE {fmt('rmse', ' MW')}"


def _texto_timedelta(duracion: pd.Timedelta | None) -> str:
    if duracion is None:
        return "-"
    minutos = duracion / pd.Timedelta(minutes=1)
    if minutos < 60:
        valor, unidad = minutos, ("minuto", "minutos")
    elif minutos < 1440:
        valor, unidad = minutos / 60, ("hora", "horas")
    else:
        valor, unidad = minutos / 1440, ("día", "días")
    return f"{valor:g} {unidad[0] if valor == 1 else unidad[1]}"
