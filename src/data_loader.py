from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Literal, Sequence

import numpy as np
import pandas as pd


MetodoNulos = Literal["eliminar", "media_ventana", "mediana_ventana", "constante"]


def _detectar_separador(ruta_path: Path, encoding: str = "utf-8") -> str:
    """Detecta automáticamente el separador de columnas en un archivo CSV."""
    try:
        with ruta_path.open("r", encoding=encoding, newline="") as f:
            muestra = f.read(8192)
    except UnicodeDecodeError:
        try:
            with ruta_path.open("r", encoding="latin-1", newline="") as f:
                muestra = f.read(8192)
        except Exception as exc:
            raise ValueError("Archivo corrupto: no se pudo decodificar el contenido.") from exc
    except OSError as exc:
        raise ValueError(f"Archivo corrupto: error de lectura ({exc}).") from exc

    if not muestra.strip():
        raise ValueError("Archivo corrupto: el archivo CSV está vacío.")

    try:
        dialecto = csv.Sniffer().sniff(muestra, delimiters=",;\t|")
        return dialecto.delimiter
    except csv.Error:
        primera_linea = muestra.splitlines()[0] if muestra.splitlines() else ""
        for sep in (";", ",", "\t", "|"):
            if sep in primera_linea:
                return sep
        return ","


def cargar_csv(ruta: str | Path, encoding: str = "utf-8") -> pd.DataFrame:
    """Carga un archivo CSV validando existencia, formato, separador y cabecera."""
    ruta_path = Path(ruta)
    if not ruta_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo CSV: {ruta}")

    if ruta_path.suffix.lower() != ".csv":
        raise ValueError("Formato de archivo inválido: se esperaba un archivo con extensión .csv.")

    if not ruta_path.is_file() or ruta_path.stat().st_size == 0:
        raise ValueError("Archivo corrupto: el archivo CSV está vacío o no es un fichero válido.")

    sep = _detectar_separador(ruta_path, encoding=encoding)

    try:
        df = pd.read_csv(ruta_path, sep=sep, encoding=encoding)
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(ruta_path, sep=sep, encoding="latin-1")
        except Exception as exc:
            raise ValueError("Archivo corrupto: no se pudo interpretar la codificación del CSV.") from exc
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Archivo corrupto: el CSV no contiene datos ni columnas.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Archivo corrupto: error al parsear el CSV ({exc}).") from exc
    except Exception as exc:
        raise ValueError(f"Archivo corrupto al leer el CSV: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise ValueError("Archivo corrupto: el CSV no tiene columnas o filas válidas.")

    # Si todo quedó en una sola columna con separador ';' o ',' no detectado, reintenta
    if len(df.columns) == 1:
        col_unica = str(df.columns[0])
        for sep_alt in (";", ",", "\t", "|"):
            if sep_alt in col_unica:
                try:
                    df_alt = pd.read_csv(ruta_path, sep=sep_alt, encoding=encoding)
                    if len(df_alt.columns) > 1:
                        df = df_alt
                        break
                except Exception:
                    pass

    return df


def validar_columnas(df: pd.DataFrame, columnas_requeridas: Iterable[str]) -> None:
    """Verifica que existan todas las columnas requeridas en el DataFrame."""
    faltantes = [col for col in columnas_requeridas if col not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas requeridas en el dataset: {faltantes}")


def preparar_fechas(
    df: pd.DataFrame,
    col_fecha: str = "Hora",
    ordenar: bool = True,
) -> pd.DataFrame:
    """Convierte la columna temporal a datetime y opcionalmente ordena cronológicamente."""
    validar_columnas(df, [col_fecha])
    out = df.copy()
    out[col_fecha] = pd.to_datetime(out[col_fecha], errors="coerce")
    if out[col_fecha].isna().all():
        raise ValueError(f"Formato de fecha inválido en la columna '{col_fecha}'.")
    if ordenar:
        out = out.sort_values(col_fecha).reset_index(drop=True)
    return out


def contar_valores_inexistentes(
    df: pd.DataFrame,
    columnas: Sequence[str] | None = None,
) -> dict[str, int]:
    """Devuelve el número de valores inexistentes (NaN) por columna."""
    cols = list(columnas) if columnas is not None else list(df.columns)
    validar_columnas(df, cols)
    return {col: int(df[col].isna().sum()) for col in cols}


def tratar_valores_inexistentes(
    df: pd.DataFrame,
    columnas: Sequence[str],
    metodo: MetodoNulos = "eliminar",
    ventana: int = 3,
    valor_constante: float | None = None,
    col_fecha: str | None = None,
    eliminar_duplicados_fecha: str | None = None,
) -> pd.DataFrame:
    """
    Aplica el tratamiento seleccionado para celdas inexistentes (NaN):
    - 'eliminar': elimina filas con NaN en las columnas indicadas.
    - 'media_ventana': rellena NaN con la media de una ventana temporal/móvil.
    - 'mediana_ventana': rellena NaN con la mediana de una ventana temporal/móvil.
    - 'constante': rellena NaN con un valor constante indicado por el usuario.
    """
    cols = list(columnas)
    validar_columnas(df, cols)
    out = df.copy()

    if eliminar_duplicados_fecha:
        validar_columnas(out, [eliminar_duplicados_fecha])
        out = out.drop_duplicates(subset=[eliminar_duplicados_fecha], keep="first")

    if metodo == "eliminar":
        out = out.dropna(subset=cols).reset_index(drop=True)
        return out

    if ventana < 1:
        raise ValueError("El tamaño de la ventana temporal debe ser mayor o igual que 1.")

    if metodo in ("media_ventana", "mediana_ventana"):
        out_trabajo = out.copy()
        if col_fecha and col_fecha in out_trabajo.columns:
            out_trabajo[col_fecha] = pd.to_datetime(out_trabajo[col_fecha], errors="coerce")
            out_trabajo = out_trabajo.sort_values(col_fecha)

        for col in cols:
            serie = pd.to_numeric(out_trabajo[col], errors="coerce")
            if metodo == "media_ventana":
                relleno = serie.rolling(window=ventana, min_periods=1).mean()
            else:
                relleno = serie.rolling(window=ventana, min_periods=1).median()

            # Respaldo global si toda la ventana fuera NaN
            respaldo = serie.mean() if metodo == "media_ventana" else serie.median()
            if pd.isna(respaldo):
                respaldo = 0.0
            relleno = relleno.fillna(respaldo)
            out_trabajo[col] = serie.fillna(relleno)

        if col_fecha and col_fecha in out_trabajo.columns:
            out_trabajo = out_trabajo.sort_index()
        return out_trabajo.reset_index(drop=True)

    if metodo == "constante":
        if valor_constante is None or not np.isfinite(valor_constante):
            raise ValueError("Debes indicar un valor constante numérico válido.")
        for col in cols:
            serie = pd.to_numeric(out[col], errors="coerce")
            out[col] = serie.fillna(float(valor_constante))
        return out.reset_index(drop=True)

    raise ValueError(f"Método de tratamiento de nulos no soportado: {metodo}")


def limpiar_columnas_numericas(
    df: pd.DataFrame,
    columnas: Sequence[str],
    eliminar_duplicados_fecha: str | None = None,
    metodo_nulos: MetodoNulos = "eliminar",
    ventana: int = 3,
    valor_constante: float | None = None,
    col_fecha: str | None = None,
) -> pd.DataFrame:
    """Convierte columnas a numérico y gestiona valores nulos o duplicados de fecha."""
    cols = list(columnas)
    validar_columnas(df, cols)
    out = df.copy()

    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return tratar_valores_inexistentes(
        out,
        columnas=cols,
        metodo=metodo_nulos,
        ventana=ventana,
        valor_constante=valor_constante,
        col_fecha=col_fecha or eliminar_duplicados_fecha,
        eliminar_duplicados_fecha=eliminar_duplicados_fecha,
    )


def crear_variables_temporales(
    df: pd.DataFrame,
    col_fecha: str = "Hora",
    col_objetivo: str = "Real",
) -> pd.DataFrame:
    """Genera variables de calendario y retardos básicos a partir de la serie objetivo."""
    validar_columnas(df, [col_fecha, col_objetivo])
    out = df.copy()
    dt = pd.to_datetime(out[col_fecha], errors="coerce")

    out["hora_dia"] = dt.dt.hour
    out["dia_semana"] = dt.dt.dayofweek
    out["dia_mes"] = dt.dt.day
    out["mes"] = dt.dt.month

    y = pd.to_numeric(out[col_objetivo], errors="coerce")
    out["lag_1"] = y.shift(1)
    out["lag_24"] = y.shift(24)
    out["rolling_mean_24"] = y.rolling(window=24, min_periods=1).mean()

    return out.dropna().reset_index(drop=True)


def dividir_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide un DataFrame ordenado temporalmente en entrenamiento y prueba."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size debe estar entre 0 y 1 (exclusivos).")
    n_total = len(df)
    if n_total < 2:
        raise ValueError("Se necesitan al menos 2 filas para dividir en train y test.")
    n_test = max(1, int(round(n_total * test_size)))
    n_train = n_total - n_test
    if n_train < 1:
        n_train = n_total - 1
    return df.iloc[:n_train].copy(), df.iloc[n_train:].copy()


def separar_x_y(
    df: pd.DataFrame,
    col_objetivo: str = "Real",
    excluir_cols: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa características numéricas (X) y variable objetivo (y)."""
    validar_columnas(df, [col_objetivo])
    excluidas = set(excluir_cols or ())
    excluidas.add(col_objetivo)

    cols_x = [
        col for col in df.columns
        if col not in excluidas and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not cols_x:
        raise ValueError("No se encontraron columnas numéricas de entrada para X.")

    X = df[cols_x].copy()
    y = pd.to_numeric(df[col_objetivo], errors="coerce").copy()
    return X, y


def ejecutar_flujo_consola(ruta_csv: str, col_fecha: str = "Hora", col_objetivo: str = "Real") -> pd.DataFrame:
    """Menú textual en consola para importar CSV, alertar de nulos y preprocesar."""
    while True:
        try:
            df = cargar_csv(ruta_csv)
            df = preparar_fechas(df, col_fecha=col_fecha)
            break
        except Exception as exc:
            print(f"[Error] {exc}")
            ruta_csv = input("Introduce de nuevo la ruta del archivo CSV (o 'salir'): ").strip()
            if ruta_csv.lower() == "salir":
                raise SystemExit(0)

    print("\n--- Primeras filas cargadas ---")
    print(df.head(5))

    validar_columnas(df, [col_objetivo])
    df[col_objetivo] = pd.to_numeric(df[col_objetivo], errors="coerce")
    n_nulos = int(df[col_objetivo].isna().sum())
    print(f"\n[Aviso] Valores inexistentes (NaN) detectados en '{col_objetivo}': {n_nulos}")

    if n_nulos == 0:
        print("[OK] Preprocesado completado sin valores inexistentes pendientes.")
        return df

    while True:
        print("\nElige cómo tratar los valores inexistentes:")
        print("1. Eliminar filas con valores inexistentes")
        print("2. Rellenar con la media de una ventana temporal")
        print("3. Rellenar con la mediana de una ventana temporal")
        print("4. Rellenar con un valor constante")

        opcion = input("Selecciona una opción (1-4): ").strip()

        try:
            if opcion == "1":
                metodo: MetodoNulos = "eliminar"
                ventana = 1
                constante = None
            elif opcion in ("2", "3"):
                metodo = "media_ventana" if opcion == "2" else "mediana_ventana"
                ventana = int(input("Tamaño de la ventana temporal (ej. 3): ").strip())
                constante = None
            elif opcion == "4":
                metodo = "constante"
                ventana = 1
                constante = float(input("Introduce el valor constante numérico: ").strip())
            else:
                print("[Error] Opción no válida. Elige entre 1 y 4.")
                continue

            confirmar = input("¿Confirmar y aplicar estos cambios? (s/n): ").strip().lower()
            if confirmar != "s":
                print("Cambios cancelados. Puedes elegir otra opción.")
                continue

            df_limpio = tratar_valores_inexistentes(
                df,
                columnas=[col_objetivo],
                metodo=metodo,
                ventana=ventana,
                valor_constante=constante,
                col_fecha=col_fecha,
            )
            print("[Éxito] Preprocesado completado correctamente.")
            return df_limpio
        except Exception as exc:
            print(f"[Error en el preprocesado] {exc}. Ajusta las opciones e inténtalo de nuevo.")


def dividir_ventanas_temporales(
    df: pd.DataFrame,
    tam_train: int,
    tam_test: int,
    col_fecha: str = "Hora",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide el DataFrame ordenado cronológicamente en train y test usando tamaños de ventana (nunca aleatorio)."""
    if not isinstance(tam_train, int) or not isinstance(tam_test, int) or tam_train < 1 or tam_test < 1:
        raise ValueError("Los tamaños de las ventanas de entrenamiento y test deben ser enteros mayores que 0.")

    if df.empty:
        raise ValueError("No se puede realizar la separación: el dataset está vacío.")

    out = df.copy()
    if col_fecha in out.columns:
        out[col_fecha] = pd.to_datetime(out[col_fecha], errors="coerce")
        if out[col_fecha].isna().any():
            raise ValueError(f"Hay fechas inválidas en '{col_fecha}' para ordenar temporalmente.")
        out = out.sort_values(col_fecha).reset_index(drop=True)

    total_filas = len(out)
    requeridas = tam_train + tam_test
    if total_filas < requeridas:
        raise ValueError(
            f"Datos insuficientes para la separación temporal solicitada: se requieren al menos "
            f"{requeridas} filas (train={tam_train}, test={tam_test}) y el dataset tiene {total_filas}."
        )

    return out.iloc[:tam_train].copy(), out.iloc[tam_train : tam_train + tam_test].copy()


def ejecutar_separacion_consola(
    df_preprocesado: pd.DataFrame,
    col_fecha: str = "Hora",
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Pide por consola los tamaños de ventana tras el preprocesado y realiza la separación temporal."""
    print(f"\n--- Separación temporal de datos (filas disponibles: {len(df_preprocesado)}) ---")
    try:
        tam_train = int(input("Introduce el tamaño de la ventana de entrenamiento (nº de filas): ").strip())
        tam_test = int(input("Introduce el tamaño de la ventana de test (nº de filas): ").strip())

        df_train, df_test = dividir_ventanas_temporales(
            df_preprocesado,
            tam_train=tam_train,
            tam_test=tam_test,
            col_fecha=col_fecha,
        )
        print(f"[OK] Separación completada correctamente. Filas train: {len(df_train)} | Filas test: {len(df_test)}")
        return df_train, df_test
    except Exception as exc:
        print(f"[Error en separación de datos] {exc}. Se cancela el proceso de separación.")
        return None