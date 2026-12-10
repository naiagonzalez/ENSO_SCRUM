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
    """Valida que los valores reales y predichos tengan la misma longitud y sean numéricos."""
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


def calcular_metricas(
    y_real: pd.Series | np.ndarray | list[float],
    y_pred: pd.Series | np.ndarray | list[float],
    metrica_principal: str = "rmse",
) -> dict[str, float]:
    """Calcula MAE, RMSE, MAPE (%) y R2, indicando la métrica general de referencia."""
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

    metricas = {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "r2": r2,
    }

    clave_principal = metrica_principal.lower()
    if clave_principal not in {"mae", "rmse", "mape"}:
        raise ValueError("metrica_principal debe ser 'mae', 'rmse' o 'mape'.")

    metricas["metrica_general"] = metricas[clave_principal]
    return metricas


def obtener_modelos_candidatos(random_state: int = 42) -> dict[str, Any]:
    """Devuelve un diccionario de modelos base candidatos para series temporales."""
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
    """Entrena un modelo con los datos de entrenamiento y devuelve el modelo ajustado."""
    if len(x_train) == 0 or len(y_train) == 0:
        raise ValueError("Los conjuntos de entrenamiento X e y no pueden estar vacíos.")
    if len(x_train) != len(y_train):
        raise ValueError("X_train e y_train deben tener el mismo número de filas.")

    modelo.fit(x_train, y_train)
    return modelo


def predecir_y_evaluar(
    modelo: Any,
    x_eval: pd.DataFrame | np.ndarray,
    y_eval: pd.Series | np.ndarray,
    metrica_principal: str = "rmse",
) -> dict[str, Any]:
    """Genera predicciones sobre un conjunto de validación/prueba y calcula métricas."""
    predicciones = modelo.predict(x_eval)
    metricas = calcular_metricas(y_eval, predicciones, metrica_principal=metrica_principal)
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
    """Entrena varios candidatos, evalúa en validación y devuelve el modelo optimizado."""
    modelos_a_probar = candidatos if candidatos is not None else obtener_modelos_candidatos()
    if not modelos_a_probar:
        raise ValueError("Debe proporcionarse al menos un modelo candidato.")

    resumen = []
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