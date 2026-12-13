"""Lógica de carga y validación de CSV para la interfaz.

Reutiliza las funciones de data_loader y las junta en un único paso que
devuelve el DataFrame y un resumen listo para mostrar al usuario.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data_loader import (
    cargar_csv,
    contar_valores_inexistentes,
    preparar_fechas,
    validar_columnas,
)

COL_FECHA = "Hora"
COL_OBJETIVO = "Real"


def cargar_y_validar(
    ruta: str | Path,
    col_fecha: str = COL_FECHA,
    col_objetivo: str = COL_OBJETIVO,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Carga el CSV, valida columnas y fechas y cuenta los valores ausentes.

    Lanza FileNotFoundError o ValueError con mensajes pensados para el usuario.
    """
    df = cargar_csv(ruta)
    validar_columnas(df, [col_fecha, col_objetivo])
    df = preparar_fechas(df, col_fecha=col_fecha)
    df[col_objetivo] = pd.to_numeric(df[col_objetivo], errors="coerce")

    nulos = contar_valores_inexistentes(df, [col_objetivo])[col_objetivo]
    resumen = {
        "filas": len(df),
        "columnas": list(df.columns),
        "desde": df[col_fecha].min(),
        "hasta": df[col_fecha].max(),
        "nulos": nulos,
    }
    return df, resumen


def describir_resumen(resumen: dict[str, Any], col_objetivo: str = COL_OBJETIVO) -> str:
    """Mensaje corto para el registro de la interfaz."""
    texto = (
        f"CSV cargado: {resumen['filas']} filas, "
        f"del {resumen['desde']:%Y-%m-%d %H:%M} al {resumen['hasta']:%Y-%m-%d %H:%M}."
    )
    if resumen["nulos"]:
        texto += f" Se detectaron {resumen['nulos']} valores ausentes en '{col_objetivo}'."
    return texto
