from pathlib import Path
import pandas as pd


def cargar_csv(
    ruta_csv: str | Path,
    separador: str = ",",
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Carga un archivo CSV desde disco y valida que exista y no esté vacío."""
    ruta = Path(ruta_csv)
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo CSV: {ruta}")
    if not ruta.is_file():
        raise ValueError(f"La ruta no apunta a un archivo válido: {ruta}")

    df = pd.read_csv(ruta, sep=separador, encoding=encoding)
    if df.empty:
        raise ValueError(f"El archivo CSV está vacío: {ruta}")
    return df


def validar_columnas(df: pd.DataFrame, columnas_requeridas: list[str]) -> None:
    """Comprueba que existan todas las columnas obligatorias en el DataFrame."""
    faltantes = [col for col in columnas_requeridas if col not in df.columns]
    if faltantes:
        raise ValueError(
            f"Faltan columnas requeridas: {faltantes}. "
            f"Columnas disponibles: {list(df.columns)}"
        )


def preparar_fechas(
    df: pd.DataFrame,
    col_fecha: str = "fecha",
    ordenar: bool = True,
) -> pd.DataFrame:
    """Convierte la columna de fecha a datetime, elimina fechas inválidas y ordena."""
    validar_columnas(df, [col_fecha])
    datos = df.copy()
    datos[col_fecha] = pd.to_datetime(datos[col_fecha], errors="coerce")
    datos = datos.dropna(subset=[col_fecha])

    if ordenar:
        datos = datos.sort_values(col_fecha)

    return datos.reset_index(drop=True)


def limpiar_columnas_numericas(
    df: pd.DataFrame,
    columnas: list[str],
    eliminar_duplicados_fecha: str | None = None,
) -> pd.DataFrame:
    """Convierte columnas a numérico, descarta filas con nulos y opcionalmente deduplica fechas."""
    validar_columnas(df, columnas)
    datos = df.copy()

    for col in columnas:
        datos[col] = pd.to_numeric(datos[col], errors="coerce")

    datos = datos.dropna(subset=columnas)

    if eliminar_duplicados_fecha:
        validar_columnas(datos, [eliminar_duplicados_fecha])
        datos = datos.drop_duplicates(subset=[eliminar_duplicados_fecha], keep="last")

    return datos.reset_index(drop=True)


def crear_variables_temporales(
    df: pd.DataFrame,
    col_fecha: str = "fecha",
    col_objetivo: str = "demanda",
    lags: tuple[int, ...] = (1, 2, 24),
    ventanas_media: tuple[int, ...] = (3, 24),
) -> pd.DataFrame:
    """Añade variables de calendario, retardos (lags) y medias móviles sin fuga futura."""
    validar_columnas(df, [col_fecha, col_objetivo])
    datos = df.copy()

    datos["hora"] = datos[col_fecha].dt.hour
    datos["dia_semana"] = datos[col_fecha].dt.dayofweek
    datos["dia_mes"] = datos[col_fecha].dt.day
    datos["mes"] = datos[col_fecha].dt.month
    datos["fin_de_semana"] = (datos["dia_semana"] >= 5).astype(int)

    for lag in lags:
        if lag <= 0:
            raise ValueError("Los valores de 'lags' deben ser enteros positivos.")
        datos[f"{col_objetivo}_lag_{lag}"] = datos[col_objetivo].shift(lag)

    # Desplazamos 1 paso antes de calcular medias móviles para no usar el valor actual/futuro
    serie_desplazada = datos[col_objetivo].shift(1)
    for ventana in ventanas_media:
        if ventana <= 0:
            raise ValueError("Los tamaños de ventana deben ser enteros positivos.")
        datos[f"{col_objetivo}_media_{ventana}h"] = serie_desplazada.rolling(ventana).mean()

    return datos.dropna().reset_index(drop=True)


def dividir_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide el DataFrame cronológicamente en entrenamiento y prueba/validación."""
    if not 0 < test_size < 1:
        raise ValueError("test_size debe estar entre 0 y 1.")
    if len(df) < 2:
        raise ValueError("Se necesitan al menos 2 filas para dividir los datos.")

    corte = int(len(df) * (1 - test_size))
    corte = max(1, min(corte, len(df) - 1))
    return df.iloc[:corte].copy(), df.iloc[corte:].copy()


def separar_x_y(
    df: pd.DataFrame,
    col_objetivo: str = "demanda",
    excluir_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa variables predictoras (X) y variable objetivo (y)."""
    validar_columnas(df, [col_objetivo])
    excluidas = set(excluir_cols or [])
    excluidas.add(col_objetivo)

    cols_x = [col for col in df.columns if col not in excluidas]
    if not cols_x:
        raise ValueError("No quedan columnas predictoras (X) tras aplicar las exclusiones.")

    return df[cols_x].copy(), df[col_objetivo].copy()