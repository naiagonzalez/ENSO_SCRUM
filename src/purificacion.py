"""Purificación de los datos de demanda antes de crear los modelos (tarea #16).

Convierte el CSV ya cargado en una serie temporal limpia y regular de la
demanda real. Solo se queda con la columna observada (`Real` por defecto; en
la interfaz se puede elegir otra con `columnas_candidatas`), porque los
requisitos dicen que la demanda prevista y la programada no hacen falta para
crear los modelos.

Pasos, en este orden:
    1. Comprobar que están las columnas de fecha y de demanda.
    2. Convertir las fechas y los valores (lo que no se pueda convertir pasa a NaN).
    3. Quitar las filas con fecha inválida y las horas repetidas.
    4. Ordenar y colocar la serie sobre una rejilla regular (cada 5 minutos en
       nuestros datos): los huecos aparecen como valores inexistentes.
    5. Marcar como inexistentes los valores imposibles (por defecto, <= 0 MW).
    6. Detectar valores atípicos comparando cada punto con la misma hora de los
       días vecinos (así se detecta, por ejemplo, el apagón del 28/04/2025).
    7. Tratar los valores inexistentes con el método que elija el usuario.

La función principal, `purificar_serie`, devuelve la serie limpia y un
`InformePurificacion` con lo que se ha hecho en cada paso.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Literal

import numpy as np
import pandas as pd

MetodoInexistentes = Literal["eliminar", "media", "mediana", "constante", "interpolar"]
TratamientoAtipicos = Literal["inexistente", "mantener"]

METODOS_INEXISTENTES: tuple[str, ...] = ("eliminar", "media", "mediana", "constante", "interpolar")


@dataclass
class InformePurificacion:
    """Resumen de lo que ha cambiado durante la purificación."""

    filas_leidas: int = 0
    fechas_invalidas: int = 0
    fechas_duplicadas: int = 0
    paso_temporal: str = ""
    huecos_rellenados: int = 0
    valores_no_numericos: int = 0
    valores_imposibles: int = 0
    atipicos_detectados: int = 0
    inexistentes_totales: int = 0
    metodo_inexistentes: str = ""
    filas_eliminadas: int = 0
    filas_finales: int = 0
    desde: pd.Timestamp | None = None
    hasta: pd.Timestamp | None = None
    dias_con_atipicos: list[str] = field(default_factory=list)

    def como_dict(self) -> dict:
        return asdict(self)

    def resumen(self) -> str:
        """Texto corto para mostrar en la consola o en la interfaz."""
        lineas = [
            f"Filas leídas: {self.filas_leidas}",
            f"Paso temporal detectado: {self.paso_temporal}",
            f"Fechas inválidas descartadas: {self.fechas_invalidas}",
            f"Horas duplicadas descartadas: {self.fechas_duplicadas}",
            f"Huecos en la serie (pasos que faltaban): {self.huecos_rellenados}",
            f"Valores no numéricos: {self.valores_no_numericos}",
            f"Valores imposibles (<= mínimo): {self.valores_imposibles}",
            f"Valores atípicos detectados: {self.atipicos_detectados}",
            f"Valores inexistentes detectados: {self.inexistentes_totales} "
            f"(tratamiento: {self.metodo_inexistentes})",
            f"Filas eliminadas: {self.filas_eliminadas}",
            f"Filas finales: {self.filas_finales}",
        ]
        if self.desde is not None and self.hasta is not None:
            lineas.append(f"Periodo: {self.desde} - {self.hasta}")
        if self.dias_con_atipicos:
            lineas.append("Días con atípicos: " + ", ".join(self.dias_con_atipicos))
        return "\n".join(lineas)


def inferir_paso_temporal(indice: pd.DatetimeIndex) -> pd.Timedelta:
    """Devuelve el intervalo más frecuente entre dos filas consecutivas."""
    if len(indice) < 2:
        raise ValueError("Hacen falta al menos dos fechas para saber el paso temporal.")
    diferencias = pd.Series(indice).diff().dropna()
    diferencias = diferencias[diferencias > pd.Timedelta(0)]
    if diferencias.empty:
        raise ValueError("No se pudo determinar el paso temporal: todas las fechas son iguales.")
    return diferencias.mode().iloc[0]


def leer_numero(texto: str, que: str, entero: bool = False) -> float | int:
    """Convierte lo que escribe el usuario en un número, con un error claro si no lo es.

    Acepta la coma decimal (12,5). Lo usan el menú de consola y la interfaz.
    """
    limpio = (texto or "").strip().replace(",", ".")
    try:
        return int(limpio) if entero else float(limpio)
    except ValueError:
        tipo = "un número entero" if entero else "un número"
        raise ValueError(f"{que} tiene que ser {tipo} y has escrito '{texto.strip()}'.") from None


def columnas_candidatas(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Columnas que pueden servir de entrada (fecha y hora) y de salida (numéricas).

    La interfaz las ofrece para que el usuario elija con qué columnas se crea
    el modelo (historia #3). Una columna cuenta como temporal si al menos el
    90 % de sus primeros valores se pueden leer como fechas.
    """
    temporales: list[str] = []
    numericas: list[str] = []
    for columna in df.columns:
        muestra = df[columna].dropna().head(200)
        if muestra.empty:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[columna]):
            temporales.append(str(columna))
        elif pd.api.types.is_numeric_dtype(df[columna]) and not pd.api.types.is_bool_dtype(df[columna]):
            numericas.append(str(columna))
        else:
            fechas = pd.to_datetime(muestra.astype(str), errors="coerce", format="mixed")
            if fechas.notna().mean() >= 0.9:
                temporales.append(str(columna))
    return temporales, numericas


def columnas_por_defecto(temporales: list[str], numericas: list[str]) -> tuple[str, str]:
    """Columnas que se proponen al cargar el CSV: Hora y Real si existen.

    Si el CSV no tiene ninguna columna de fechas o ninguna numérica, no se
    puede crear un modelo y se explica.
    """
    if not temporales:
        raise ValueError("El CSV no tiene ninguna columna con fechas que pueda servir de entrada.")
    if not numericas:
        raise ValueError("El CSV no tiene ninguna columna numérica que se pueda predecir.")
    fecha = "Hora" if "Hora" in temporales else temporales[0]
    objetivo = "Real" if "Real" in numericas else numericas[0]
    return fecha, objetivo


def contar_inexistentes(serie: pd.Series) -> int:
    """Número de valores inexistentes (NaN) de la serie."""
    return int(serie.isna().sum())


def detectar_atipicos(
    serie: pd.Series,
    paso: pd.Timedelta,
    umbral_relativo: float = 0.4,
    dias_vecinos: int = 3,
) -> pd.Series:
    """Marca los puntos que se alejan mucho de la misma hora en los días vecinos.

    Para cada instante se calcula la mediana de los valores a la misma hora
    de los `dias_vecinos` días anteriores y posteriores. Si el valor se aleja
    de esa referencia más de `umbral_relativo` (0.4 = 40 %), se marca como
    atípico. Con 0.4, en nuestros datos solo salta el apagón del 28/04/2025;
    con umbrales más bajos empiezan a aparecer festivos y fines de semana,
    que son variaciones normales de la demanda.
    """
    if umbral_relativo <= 0:
        raise ValueError("El umbral de atípicos tiene que ser mayor que 0.")
    pasos_dia = int(pd.Timedelta(days=1) / paso)
    if pasos_dia < 1:
        return pd.Series(False, index=serie.index)
    vecinos = [serie.shift(pasos_dia * k) for k in range(-dias_vecinos, dias_vecinos + 1) if k != 0]
    referencia = pd.concat(vecinos, axis=1).median(axis=1, skipna=True)
    desviacion = (serie - referencia).abs() / referencia.abs()
    return (desviacion > umbral_relativo).fillna(False)


def tratar_inexistentes(
    serie: pd.Series,
    metodo: MetodoInexistentes = "eliminar",
    ventana: int = 12,
    valor_constante: float | None = None,
) -> pd.Series:
    """Aplica a la serie el tratamiento de valores inexistentes elegido.

    - eliminar: quita las filas sin valor.
    - media / mediana: rellena con la media o la mediana de una ventana
      temporal centrada de `ventana` pasos (si toda la ventana está vacía,
      se usa la media o la mediana de toda la serie).
    - constante: rellena con `valor_constante`.
    - interpolar: interpola en el tiempo entre los valores conocidos.
    """
    if metodo not in METODOS_INEXISTENTES:
        raise ValueError(
            f"Método '{metodo}' no válido. Usa uno de estos: {', '.join(METODOS_INEXISTENTES)}."
        )
    if metodo == "eliminar":
        return serie.dropna()
    if metodo == "constante":
        if valor_constante is None or not np.isfinite(valor_constante):
            raise ValueError("Para rellenar con una constante hay que indicar un número válido.")
        return serie.fillna(float(valor_constante))
    if metodo == "interpolar":
        return serie.interpolate(method="time", limit_direction="both")

    if not isinstance(ventana, (int, np.integer)) or ventana < 1:
        raise ValueError("La ventana temporal tiene que ser un número entero mayor o igual que 1.")
    rodante = serie.rolling(window=ventana, min_periods=1, center=True)
    relleno = rodante.mean() if metodo == "media" else rodante.median()
    respaldo = serie.mean() if metodo == "media" else serie.median()
    if pd.isna(respaldo):
        raise ValueError("La serie no tiene ningún valor válido con el que rellenar.")
    return serie.fillna(relleno).fillna(respaldo)


def purificar_serie(
    df: pd.DataFrame,
    col_fecha: str = "Hora",
    col_objetivo: str = "Real",
    metodo_inexistentes: MetodoInexistentes | None = "interpolar",
    ventana: int = 12,
    valor_constante: float | None = None,
    valor_minimo: float | None = 0.0,
    tratar_atipicos: TratamientoAtipicos = "inexistente",
    umbral_atipicos: float = 0.4,
) -> tuple[pd.Series, InformePurificacion]:
    """Devuelve la serie de demanda limpia y regular, junto con el informe.

    La serie resultante tiene como índice las fechas (`col_fecha`) y como
    nombre `col_objetivo`. Si el método es "eliminar", la serie puede tener
    huecos; el resto de módulos trabaja por fecha y no por número de fila,
    así que eso no rompe los retardos.

    `valor_minimo`: los valores menores o iguales se consideran imposibles y
    pasan a inexistentes. Con None no se aplica.
    `tratar_atipicos`: "inexistente" los convierte en NaN para que se traten
    igual que el resto; "mantener" solo los cuenta en el informe.
    `metodo_inexistentes=None`: no se tratan los valores inexistentes; la serie
    se devuelve con sus NaN para que el usuario decida después qué hacer
    (por ejemplo, con `menu_consola_inexistentes`).
    """
    for columna in (col_fecha, col_objetivo):
        if columna not in df.columns:
            raise ValueError(f"Falta la columna obligatoria '{columna}' en los datos.")
    if df.empty:
        raise ValueError("No hay filas que purificar.")

    informe = InformePurificacion(
        filas_leidas=len(df), metodo_inexistentes=metodo_inexistentes or "sin tratar todavía"
    )

    fechas = pd.to_datetime(df[col_fecha], errors="coerce")
    valores_crudos = df[col_objetivo]
    valores = pd.to_numeric(valores_crudos, errors="coerce")
    informe.valores_no_numericos = int((valores.isna() & valores_crudos.notna()).sum())

    datos = pd.DataFrame({"fecha": fechas, "valor": valores})
    informe.fechas_invalidas = int(datos["fecha"].isna().sum())
    datos = datos.dropna(subset=["fecha"])
    if datos.empty:
        raise ValueError(f"Ninguna fecha de la columna '{col_fecha}' tiene un formato válido.")

    datos = datos.sort_values("fecha", kind="stable")
    repetidas = datos["fecha"].duplicated(keep="first")
    informe.fechas_duplicadas = int(repetidas.sum())
    datos = datos[~repetidas]

    serie = datos.set_index("fecha")["valor"].astype(float)
    paso = inferir_paso_temporal(serie.index)
    informe.paso_temporal = _texto_paso(paso)

    rejilla = pd.date_range(serie.index.min(), serie.index.max(), freq=paso)
    fuera_de_rejilla = ~serie.index.isin(rejilla)
    if fuera_de_rejilla.any():
        # Fechas que no caen en el paso habitual: se descartan para mantener una
        # serie regular, y se cuentan como fechas inválidas.
        informe.fechas_invalidas += int(fuera_de_rejilla.sum())
        serie = serie[~fuera_de_rejilla]
    informe.huecos_rellenados = int(len(rejilla) - len(serie))
    serie = serie.reindex(rejilla)

    if valor_minimo is not None:
        imposibles = serie <= valor_minimo
        informe.valores_imposibles = int(imposibles.sum())
        serie = serie.mask(imposibles)

    atipicos = detectar_atipicos(serie, paso, umbral_relativo=umbral_atipicos)
    informe.atipicos_detectados = int(atipicos.sum())
    informe.dias_con_atipicos = sorted({str(d) for d in serie.index[atipicos].date})
    if tratar_atipicos == "inexistente":
        serie = serie.mask(atipicos)
    elif tratar_atipicos != "mantener":
        raise ValueError("tratar_atipicos tiene que ser 'inexistente' o 'mantener'.")

    informe.inexistentes_totales = contar_inexistentes(serie)
    longitud_antes = len(serie)
    if metodo_inexistentes is not None:
        serie = tratar_inexistentes(serie, metodo_inexistentes, ventana, valor_constante)
    informe.filas_eliminadas = longitud_antes - len(serie)

    if serie.dropna().empty:
        raise ValueError("Después de purificar no queda ningún dato válido.")

    serie.index.name = col_fecha
    serie.name = col_objetivo
    informe.filas_finales = len(serie)
    informe.desde = serie.index.min()
    informe.hasta = serie.index.max()
    return serie, informe


def vista_previa(df: pd.DataFrame, filas: int = 5) -> str:
    """Primeras filas de los datos cargados, para comprobar que se han leído bien."""
    if filas < 1:
        raise ValueError("El número de filas de la vista previa tiene que ser mayor que 0.")
    tipos = ", ".join(f"{col} ({tipo})" for col, tipo in df.dtypes.astype(str).items())
    return (
        f"Primeras {min(filas, len(df))} de {len(df)} filas:\n"
        f"{df.head(filas).to_string(index=False)}\n"
        f"Columnas y tipos: {tipos}"
    )


def menu_consola_inexistentes(
    serie: pd.Series,
    entrada: Callable[[str], str] = input,
    salida: Callable[[str], None] = print,
) -> pd.Series:
    """Menú de consola para decidir qué hacer con los valores inexistentes.

    Cumple los criterios de la historia #1: avisa de cuántos valores faltan,
    deja elegir el tratamiento, pide confirmación antes de aplicarlo, muestra
    un mensaje de éxito y, si algo falla, explica el error y deja volver a
    elegir. `entrada` y `salida` se pueden sustituir en los tests.
    """
    faltan = contar_inexistentes(serie)
    salida(f"[Aviso] Valores inexistentes detectados: {faltan}")
    if faltan == 0:
        salida("[OK] No hay valores inexistentes. Preprocesado completado.")
        return serie

    opciones = {
        "1": ("eliminar", "Eliminar las filas con valores inexistentes"),
        "2": ("media", "Rellenar con la media de una ventana temporal"),
        "3": ("mediana", "Rellenar con la mediana de una ventana temporal"),
        "4": ("constante", "Rellenar con un valor constante"),
        "5": ("interpolar", "Interpolar en el tiempo"),
    }
    while True:
        salida("\n¿Qué quieres hacer con los valores inexistentes?")
        for clave, (_, texto) in opciones.items():
            salida(f"  {clave}. {texto}")
        opcion = entrada("Opción (1-5): ").strip()
        if opcion not in opciones:
            salida("[Error] Opción no válida. Elige un número del 1 al 5.")
            continue
        metodo = opciones[opcion][0]
        try:
            ventana, constante = 12, None
            if metodo in ("media", "mediana"):
                ventana = leer_numero(
                    entrada("Tamaño de la ventana (número de pasos, p. ej. 12): "), "El tamaño de la ventana", entero=True
                )
            elif metodo == "constante":
                constante = leer_numero(entrada("Valor constante: "), "El valor constante")
            if entrada("¿Aplicar los cambios? (s/n): ").strip().lower() != "s":
                salida("Cambios cancelados. Puedes elegir otra opción.")
                continue
            resultado = tratar_inexistentes(serie, metodo, ventana, constante)
        except ValueError as exc:
            salida(f"[Error en el preprocesado] {exc} Revisa las opciones e inténtalo de nuevo.")
            continue
        salida(f"[Éxito] Preprocesado completado. Filas resultantes: {len(resultado)}")
        return resultado


def _texto_paso(paso: pd.Timedelta) -> str:
    minutos = paso / pd.Timedelta(minutes=1)
    if minutos < 60:
        valor, unidad = minutos, ("minuto", "minutos")
    elif minutos < 1440:
        valor, unidad = minutos / 60, ("hora", "horas")
    else:
        valor, unidad = minutos / 1440, ("día", "días")
    return f"{valor:g} {unidad[0] if valor == 1 else unidad[1]}"
