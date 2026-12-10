from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

from src.models import calcular_metricas, entrenar_modelo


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
) -> dict[str, Any]:
    """Carga un modelo existente, lo reentrena con nuevos datos, evalúa y guarda."""
    paquete_anterior = cargar_paquete_modelo(ruta_modelo_entrada)
    modelo_base = paquete_anterior["modelo"]

    modelo_actualizado = entrenar_modelo(modelo_base, x_nuevo_train, y_nuevo_train)
    pred_val = modelo_actualizado.predict(x_val)
    metricas_nuevas = calcular_metricas(
        y_val,
        pred_val,
        metrica_principal=metrica_principal,
    )
    nueva_metrica_general = metricas_nuevas["metrica_general"]

    destino = Path(ruta_modelo_salida) if ruta_modelo_salida else Path(ruta_modelo_entrada)
    metadatos_combinados = {
        **paquete_anterior.get("metadatos", {}),
        "metrica_anterior": paquete_anterior.get("metrica_general"),
        "reentrenado_desde": str(Path(ruta_modelo_entrada)),
    }

    guardar_paquete_modelo(
        modelo=modelo_actualizado,
        ruta_archivo=destino,
        metrica_general=nueva_metrica_general,
        metricas=metricas_nuevas,
        nombre_modelo=paquete_anterior.get("nombre_modelo"),
        metadatos_extra=metadatos_combinados,
    )

    return {
        "modelo": modelo_actualizado,
        "ruta_guardado": str(destino),
        "metrica_general": nueva_metrica_general,
        "metricas": metricas_nuevas,
        "predicciones_val": pred_val,
    }