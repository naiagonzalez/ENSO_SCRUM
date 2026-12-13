from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from sklearn.base import clone
import joblib
import numpy as np
import pandas as pd

from src.models import calcular_metricas, entrenar_modelo, validar_caracteristicas


def guardar_paquete_modelo(
    modelo: Any,
    ruta_archivo: str | Path,
    metrica_general: float | None = None,
    metricas: dict[str, float] | None = None,
    nombre_modelo: str | None = None,
    metadatos_extra: dict[str, Any] | None = None,
) -> Path:
    """Guarda el modelo entrenado junto con sus métricas y metadatos en disco."""
    ruta = Path(ruta_archivo)
    ruta.parent.mkdir(parents=True, exist_ok=True)

    paquete = {
        "modelo": modelo,
        "nombre_modelo": nombre_modelo or type(modelo).__name__,
        "metrica_general": metrica_general,
        "metricas": metricas or {},
        "guardado_en": datetime.now(timezone.utc).isoformat(),
        "metadatos": metadatos_extra or {},
    }
    joblib.dump(paquete, ruta)
    return ruta


def cargar_paquete_modelo(ruta_archivo: str | Path) -> dict[str, Any]:
    """Carga un paquete de modelo guardado desde disco y valida su estructura."""
    ruta = Path(ruta_archivo)
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo de modelo: {ruta}")
    if not ruta.is_file():
        raise ValueError(f"La ruta no apunta a un archivo válido: {ruta}")

    paquete = joblib.load(ruta)
    if not isinstance(paquete, dict) or "modelo" not in paquete:
        raise ValueError(f"El archivo '{ruta}' no contiene un paquete de modelo válido.")
    return paquete


def cargar_modelo(ruta_archivo: str | Path) -> Any:
    """Devuelve directamente el objeto modelo cargado desde disco."""
    paquete = cargar_paquete_modelo(ruta_archivo)
    return paquete["modelo"]


def listar_modelos_guardados(directorio_modelos: str | Path = "models") -> list[Path]:
    """Lista los archivos de modelos (.joblib) disponibles en la carpeta de modelos."""
    carpeta = Path(directorio_modelos)
    if not carpeta.exists() or not carpeta.is_dir():
        return []
    return sorted(carpeta.glob("*.joblib"))


def reentrenar_modelo(
    ruta_modelo_entrada: str | Path,
    x_nuevo_train: pd.DataFrame | np.ndarray,
    y_nuevo_train: pd.Series | np.ndarray,
    x_val: pd.DataFrame | np.ndarray,
    y_val: pd.Series | np.ndarray,
    ruta_modelo_salida: str | Path | None = None,
    metrica_principal: str = "rmse",
    conservar_si_empeora: bool = False,
) -> dict[str, Any]:
    """Carga un modelo, lo reentrena con nuevos datos, compara en validación y guarda el optimizado."""
    validar_caracteristicas(x_nuevo_train, y_nuevo_train)
    validar_caracteristicas(x_val, y_val)

    paquete_anterior = cargar_paquete_modelo(ruta_modelo_entrada)
    modelo_base = paquete_anterior["modelo"]

    pred_anterior = modelo_base.predict(x_val)
    metricas_anteriores = calcular_metricas(
        y_val,
        pred_anterior,
        metrica_principal=metrica_principal,
    )
    metrica_anterior_actual = metricas_anteriores["metrica_general"]

    try:
        candidato_reentrenado = clone(modelo_base)
    except Exception:
        candidato_reentrenado = modelo_base

    modelo_reentrenado = entrenar_modelo(candidato_reentrenado, x_nuevo_train, y_nuevo_train)
    pred_nuevo = modelo_reentrenado.predict(x_val)
    metricas_nuevas = calcular_metricas(
        y_val,
        pred_nuevo,
        metrica_principal=metrica_principal,
    )
    nueva_metrica_general = metricas_nuevas["metrica_general"]

    mejora_o_iguala = (
        np.isfinite(nueva_metrica_general)
        and (not np.isfinite(metrica_anterior_actual) or nueva_metrica_general <= metrica_anterior_actual)
    )

    if conservar_si_empeora or mejora_o_iguala:
        modelo_final = modelo_reentrenado
        metricas_finales = metricas_nuevas
        metrica_final = nueva_metrica_general
        pred_final = pred_nuevo
        seleccionado = "reentrenado"
    else:
        modelo_final = modelo_base
        metricas_finales = metricas_anteriores
        metrica_final = metrica_anterior_actual
        pred_final = pred_anterior
        seleccionado = "anterior"

    destino = Path(ruta_modelo_salida) if ruta_modelo_salida else Path(ruta_modelo_entrada)
    metadatos_combinados = {
        **paquete_anterior.get("metadatos", {}),
        "seleccionado": seleccionado,
        "metrica_paquete_previo": paquete_anterior.get("metrica_general"),
        "metrica_anterior_eval": metrica_anterior_actual,
        "metrica_reentrenado_eval": nueva_metrica_general,
        "reentrenado_desde": str(Path(ruta_modelo_entrada)),
    }

    guardar_paquete_modelo(
        modelo=modelo_final,
        ruta_archivo=destino,
        metrica_general=metrica_final,
        metricas=metricas_finales,
        nombre_modelo=paquete_anterior.get("nombre_modelo"),
        metadatos_extra=metadatos_combinados,
    )

    return {
        "modelo": modelo_final,
        "seleccionado": seleccionado,
        "ruta_guardado": str(destino),
        "metrica_general": metrica_final,
        "metricas": metricas_finales,
        "predicciones_val": pred_final,
    }