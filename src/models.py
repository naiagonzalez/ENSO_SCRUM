from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def validar_arrays_prediccion(
    y_real: pd.Series | np.ndarray | list[float],
    y_pred: pd.Series | np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Valida que los valores reales y predichos tengan longitud válida y sean numéricos."""
    real_arr = np.asarray(y_real, dtype=float)
    pred_arr = np.asarray(y_pred, dtype=float)

    if real_arr.ndim != 1 or pred_arr.ndim != 1:
        raise ValueError("y_real y y_pred deben ser vectores unidimensionales.")
    if len(real_arr) == 0 or len(real_arr) != len(pred_arr):
        raise ValueError("y_real y y_pred deben tener la misma longitud y no estar vacíos.")

    mascara_valida = np.isfinite(real_arr) & np.isfinite(pred_arr)
    if not np.any(mascara_valida):
        raise ValueError("No hay pares válidos (finitos) para calcular métricas.")

    return real_arr[mascara_valida], pred_arr[mascara_valida]


def validar_caracteristicas(
    x_data: pd.DataFrame | np.ndarray,
    y_data: pd.Series | np.ndarray | None = None,
) -> tuple[pd.DataFrame | np.ndarray, np.ndarray | None]:
    """Comprueba que haya filas y que no existan valores NaN o infinitos antes de entrenar/predecir."""
    if len(x_data) == 0:
        raise ValueError("El conjunto de características X no puede estar vacío.")

    if isinstance(x_data, pd.DataFrame):
        if x_data.isna().any().any():
            raise ValueError("X contiene valores NaN; ejecuta el preprocesado y creación de variables antes.")
        vals_x = x_data.to_numpy(dtype=float)
    else:
        vals_x = np.asarray(x_data, dtype=float)

    if not np.all(np.isfinite(vals_x)):
        raise ValueError("X contiene valores no finitos (NaN o inf).")

    if y_data is None:
        return x_data, None

    arr_y = np.asarray(y_data, dtype=float)
    if len(arr_y) != len(x_data):
        raise ValueError("X e y deben tener el mismo número de filas.")
    if len(arr_y) == 0 or not np.all(np.isfinite(arr_y)):
        raise ValueError("y contiene valores vacíos o no finitos (NaN o inf).")

    return x_data, arr_y


def calcular_metricas(
    y_real: pd.Series | np.ndarray | list[float],
    y_pred: pd.Series | np.ndarray | list[float],
    metrica_principal: str = "rmse",
) -> dict[str, float]:
    """Calcula MAE, RMSE, MAPE (%) y R2, devolviendo también la métrica general elegida."""
    real_arr, pred_arr = validar_arrays_prediccion(y_real, y_pred)

    mae = float(mean_absolute_error(real_arr, pred_arr))
    rmse = float(np.sqrt(mean_squared_error(real_arr, pred_arr)))

    mascara_no_cero = real_arr != 0
    if np.any(mascara_no_cero):
        mape = float(
            np.mean(
                np.abs(
                    (real_arr[mascara_no_cero] - pred_arr[mascara_no_cero])
                    / real_arr[mascara_no_cero]
                )
            )
            * 100.0
        )
    else:
        mape = float("nan")

    r2 = float(r2_score(real_arr, pred_arr)) if len(real_arr) >= 2 else float("nan")

    clave_principal = metrica_principal.lower()
    if clave_principal not in {"mae", "rmse", "mape"}:
        raise ValueError("metrica_principal debe ser 'mae', 'rmse' o 'mape'.")

    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "r2": r2,
        "metrica_general": {
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
        }[clave_principal],
    }


def obtener_modelos_candidatos(random_state: int = 42) -> dict[str, Any]:
    """Devuelve modelos base candidatos para series temporales con variables de data_loader."""
    return {
        "ridge_alpha_1": Ridge(alpha=1.0),
        "random_forest_100": RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
        ),
        "random_forest_200": RandomForestRegressor(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def entrenar_modelo(
    modelo: Any,
    x_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
) -> Any:
    """Entrena un modelo validando previamente X_train e y_train."""
    x_validado, y_validado = validar_caracteristicas(x_train, y_train)
    modelo.fit(x_validado, y_validado)
    return modelo


def predecir_y_evaluar(
    modelo: Any,
    x_eval: pd.DataFrame | np.ndarray,
    y_eval: pd.Series | np.ndarray,
    metrica_principal: str = "rmse",
) -> dict[str, Any]:
    """Genera predicciones sobre validación/prueba y calcula métricas."""
    x_validado, y_validado = validar_caracteristicas(x_eval, y_eval)
    predicciones = modelo.predict(x_validado)
    metricas = calcular_metricas(y_validado, predicciones, metrica_principal=metrica_principal)
    return {
        "predicciones": predicciones,
        "metricas": metricas,
        "metrica_general": metricas["metrica_general"],
    }


def seleccionar_mejor_modelo(
    x_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    x_val: pd.DataFrame | np.ndarray,
    y_val: pd.Series | np.ndarray,
    candidatos: dict[str, Any] | None = None,
    metrica_principal: str = "rmse",
) -> dict[str, Any]:
    """Entrena varios candidatos, evalúa en test/validación y devuelve el modelo optimizado."""
    modelos_a_probar = candidatos if candidatos is not None else obtener_modelos_candidatos()
    if not modelos_a_probar:
        raise ValueError("Debe proporcionarse al menos un modelo candidato.")

    resumen: list[dict[str, Any]] = []
    mejor_nombre: str | None = None
    mejor_modelo: Any = None
    mejor_evaluacion: dict[str, Any] | None = None
    mejor_valor = float("inf")

    for nombre, modelo_base in modelos_a_probar.items():
        modelo_entrenado = entrenar_modelo(modelo_base, x_train, y_train)
        evaluacion = predecir_y_evaluar(
            modelo_entrenado,
            x_val,
            y_val,
            metrica_principal=metrica_principal,
        )
        valor_metrica = evaluacion["metrica_general"]

        resumen.append(
            {
                "modelo": nombre,
                "metrica_general": valor_metrica,
                "mae": evaluacion["metricas"]["mae"],
                "rmse": evaluacion["metricas"]["rmse"],
                "mape": evaluacion["metricas"]["mape"],
                "r2": evaluacion["metricas"]["r2"],
            }
        )

        if np.isfinite(valor_metrica) and valor_metrica < mejor_valor:
            mejor_valor = valor_metrica
            mejor_nombre = nombre
            mejor_modelo = modelo_entrenado
            mejor_evaluacion = evaluacion

    if mejor_modelo is None or mejor_evaluacion is None:
        raise RuntimeError("No se pudo seleccionar ningún modelo válido.")

    return {
        "nombre_mejor_modelo": mejor_nombre,
        "modelo_optimizado": mejor_modelo,
        "metrica_general": mejor_valor,
        "metricas": mejor_evaluacion["metricas"],
        "predicciones_val": mejor_evaluacion["predicciones"],
        "resultados": resumen,
    }


def evaluar_desde_dataframes(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    col_objetivo: str = "Real",
    excluir_cols: tuple[str, ...] = ("Hora", "Prevista", "Programada"),
    metrica_principal: str = "rmse",
) -> dict[str, Any]:
    """
    Integra directamente los DataFrames de train y test generados con data_loader
    (usando separar_x_y) para entrenar y seleccionar el mejor modelo.
    """
    from src.data_loader import separar_x_y

    x_train, y_train = separar_x_y(df_train, col_objetivo=col_objetivo, excluir_cols=excluir_cols)
    x_test, y_test = separar_x_y(df_test, col_objetivo=col_objetivo, excluir_cols=excluir_cols)

    return seleccionar_mejor_modelo(
        x_train=x_train,
        y_train=y_train,
        x_val=x_test,
        y_val=y_test,
        metrica_principal=metrica_principal,
    )