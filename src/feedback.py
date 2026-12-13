"""Retroalimentación sobre el error de los modelos.

Convierte las métricas de `models.calcular_metricas` en un estado y un mensaje
comprensibles para el usuario, comparando el MAPE con el objetivo del cliente
(error medio inferior al 1,5 %-2 %).
"""
from __future__ import annotations

import math
from typing import Any

UMBRAL_EXCELENTE = 1.5  # % de MAPE
UMBRAL_OBJETIVO = 2.0   # % de MAPE


def _es_valido(valor: Any) -> bool:
    return isinstance(valor, (int, float)) and math.isfinite(valor)


def interpretar_metricas(
    metricas: dict[str, float],
    umbral_excelente: float = UMBRAL_EXCELENTE,
    umbral_objetivo: float = UMBRAL_OBJETIVO,
) -> dict[str, Any]:
    """Compara el MAPE con el objetivo y devuelve estado y mensaje.

    Estados: 'cumple', 'limite', 'no_cumple' o 'sin_datos'.
    """
    mape = metricas.get("mape")
    if not _es_valido(mape):
        return {
            "estado": "sin_datos",
            "mape": None,
            "mensaje": "No se pudo calcular el error porcentual (MAPE); "
            "revisa que los valores reales no sean cero.",
        }
    if mape <= umbral_excelente:
        estado = "cumple"
        mensaje = f"El error medio ({mape:.2f} %) cumple el objetivo del cliente."
    elif mape <= umbral_objetivo:
        estado = "limite"
        mensaje = (
            f"El error medio ({mape:.2f} %) está en el límite del objetivo "
            f"({umbral_excelente:g} %-{umbral_objetivo:g} %). "
            "Conviene vigilarlo al reentrenar."
        )
    else:
        estado = "no_cumple"
        mensaje = (
            f"El error medio ({mape:.2f} %) supera el objetivo del "
            f"{umbral_objetivo:g} %. Se recomienda reentrenar con más datos "
            "o probar otro modelo."
        )
    return {"estado": estado, "mape": float(mape), "mensaje": mensaje}


def formatear_resumen(metricas: dict[str, float]) -> str:
    """Texto multilínea con las métricas para mostrar en la interfaz."""
    def fmt(clave: str, sufijo: str = "") -> str:
        valor = metricas.get(clave)
        return f"{valor:.4f}{sufijo}" if _es_valido(valor) else "no disponible"

    return (
        f"MAE:  {fmt('mae')}\n"
        f"RMSE: {fmt('rmse')}\n"
        f"MAPE: {fmt('mape', ' %')}\n"
        f"R2:   {fmt('r2')}"
    )


def comparar_con_anterior(
    metricas_nuevas: dict[str, float],
    metricas_anteriores: dict[str, float],
) -> str:
    """Indica si un reentrenamiento ha mejorado o empeorado el MAPE."""
    nuevo = metricas_nuevas.get("mape")
    anterior = metricas_anteriores.get("mape")
    if not (_es_valido(nuevo) and _es_valido(anterior)):
        return "No se pudo comparar con el modelo anterior."
    diferencia = nuevo - anterior
    if abs(diferencia) < 1e-9:
        return f"El error no ha cambiado (MAPE {nuevo:.2f} %)."
    if diferencia < 0:
        return f"El modelo mejora: el MAPE baja de {anterior:.2f} % a {nuevo:.2f} %."
    return f"El modelo empeora: el MAPE sube de {anterior:.2f} % a {nuevo:.2f} %."
