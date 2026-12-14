"""Visualizador de demanda (historia #4).

Panel para contrastar la demanda real, la programada y la prevista por un
modelo en una misma ventana temporal. Tiene cuatro gráficas: una para cada
curva y una cuarta con las tres superpuestas, cada una con su propia
granularidad del eje temporal. Va dentro de la pestaña "4. Visualizador" de
la interfaz principal.

Tareas de la historia:
    - #38 Diseño de la interfaz: controles y cuatro gráficas.
    - #39 Obtención de datos: cargar el CSV con la demanda real y la
      programada, crear la ventana temporal y generar la curva prevista con
      el modelo elegido.
    - #40 Gráfico de demanda: dibujar las curvas con la granularidad de cada
      gráfica.
    - #41 Valores de demanda: tabla con la media, la máxima y la mínima de
      cada curva, desvíos respecto a la real y valores bajo el ratón.
    - #42 Gestionar ausencia de datos: los tramos sin dato se sombrean en
      gris, cada gráfica explica por qué está vacía y debajo se resume qué
      falta en la ventana.
La parte de datos, sin interfaz, está en `datos_demanda.py`.
"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from src import datos_demanda as dd

# Opciones del eje temporal: texto que ve el usuario -> frecuencia de pandas.
GRANULARIDADES: dict[str, str] = {
    "5 minutos": "5min",
    "15 minutos": "15min",
    "1 hora": "1h",
    "1 día": "1D",
}
GRANULARIDAD_INICIAL = "1 hora"

# Las cuatro gráficas, en el orden en que aparecen (de izquierda a derecha y
# de arriba abajo), con su título.
GRAFICAS: dict[str, str] = {
    "real": "Demanda real instantánea",
    "programada": "Demanda programada",
    "prevista": "Demanda prevista por el modelo",
    "superpuestas": "Real, programada y prevista",
}
COLORES: dict[str, str] = {
    "real": "#1f77b4",
    "programada": "#ff7f0e",
    "prevista": "#2ca02c",
}
TEXTO_SIN_DATOS = "Sin datos.\nCarga un CSV y genera la curva prevista."
TEXTO_SIN_PREVISTA = "Sin curva prevista.\nElige un modelo y pulsa 'Generar curva prevista'."
TEXTO_SIN_PROGRAMADA = "El CSV no tiene la columna Programada.\nCarga otro CSV para ver esta curva."
TEXTO_CURVA_VACIA = "No hay datos de la demanda {curva}\nen esta ventana temporal."
COLOR_HUECO = "gray"


def aviso_sin_datos(nombre: str, curvas: dict[str, pd.Series | None], tiene_programada: bool = True) -> str:
    """Por qué una gráfica sale vacía (tarea #42)."""
    if curvas.get("real") is None:
        return TEXTO_SIN_DATOS
    if nombre == "prevista" and curvas.get("prevista") is None:
        return TEXTO_SIN_PREVISTA
    if nombre == "programada" and not tiene_programada:
        return TEXTO_SIN_PROGRAMADA
    if nombre == "superpuestas":
        return TEXTO_CURVA_VACIA.format(curva="real, programada ni prevista")
    return TEXTO_CURVA_VACIA.format(curva=dd.NOMBRES_CURVAS.get(nombre, nombre).lower())


def preparar_eje_vacio(eje, titulo: str, aviso: str = TEXTO_SIN_DATOS) -> None:
    """Deja una gráfica vacía con su título, sus ejes y un aviso en el centro."""
    eje.clear()
    eje.set_title(titulo, fontsize=10)
    eje.set_xlabel("Hora")
    eje.set_ylabel("Demanda (MW)")
    eje.grid(True, alpha=0.3)
    eje.text(
        0.5, 0.5, aviso,
        ha="center", va="center", transform=eje.transAxes, color="gray", fontsize=9,
    )


def crear_figura() -> tuple[Figure, dict[str, Any]]:
    """Figura con las cuatro gráficas vacías, en una cuadrícula de 2x2.

    Devuelve la figura y un diccionario con el eje de cada gráfica, con las
    mismas claves que GRAFICAS.
    """
    figura = Figure(figsize=(10, 6), dpi=100, layout="constrained")
    ejes = figura.subplots(2, 2).flatten()
    por_nombre = dict(zip(GRAFICAS, ejes))
    for nombre, eje in por_nombre.items():
        preparar_eje_vacio(eje, GRAFICAS[nombre])
    return figura, por_nombre


def curvas_de_grafica(nombre: str, curvas: dict[str, pd.Series | None]) -> dict[str, pd.Series | None]:
    """Curvas que van en cada gráfica: la suya, o las tres en la superpuesta."""
    if nombre == "superpuestas":
        return dict(curvas)
    return {nombre: curvas.get(nombre)}


def dibujar_grafica(
    eje, nombre: str, curvas: dict[str, pd.Series | None], frecuencia: str, tiene_programada: bool = True
) -> dict[str, pd.Series | None]:
    """Dibuja en `eje` las curvas de una gráfica, agregadas a `frecuencia` (tarea #40).

    `curvas` tiene las tres curvas ya recortadas a la ventana (o None si
    todavía no existen). Devuelve lo que se ha dibujado, a la granularidad
    de la gráfica, para poder consultar después los valores (tarea #41).
    Los tramos sin dato se sombrean en gris y, si no hay nada que dibujar,
    se explica el motivo en el centro de la gráfica (tarea #42).
    """
    propias = curvas_de_grafica(nombre, curvas)
    agregadas = {clave: dd.agregar(serie, frecuencia) for clave, serie in propias.items()}
    con_datos = {clave: serie for clave, serie in agregadas.items() if serie is not None and not serie.dropna().empty}
    if not con_datos:
        preparar_eje_vacio(eje, GRAFICAS[nombre], aviso_sin_datos(nombre, curvas, tiene_programada))
        return {}

    eje.clear()
    eje.set_title(GRAFICAS[nombre], fontsize=10)
    for clave, serie in con_datos.items():
        eje.plot(
            serie.index, serie.to_numpy(), color=COLORES[clave], linewidth=1.2,
            label=dd.NOMBRES_CURVAS[clave],
        )
    hay_huecos = sombrear_huecos(eje, {clave: propias[clave] for clave in con_datos})
    eje.set_xlabel("Hora")
    eje.set_ylabel("Demanda (MW)")
    eje.grid(True, alpha=0.3)
    localizador = mdates.AutoDateLocator()
    eje.xaxis.set_major_locator(localizador)
    eje.xaxis.set_major_formatter(mdates.ConciseDateFormatter(localizador))
    if nombre == "superpuestas" or hay_huecos:
        manejadores, etiquetas = eje.get_legend_handles_labels()
        if nombre != "superpuestas":
            manejadores, etiquetas = [], []
        if hay_huecos:
            manejadores.append(Patch(color=COLOR_HUECO, alpha=0.25))
            etiquetas.append("Sin dato")
        eje.legend(manejadores, etiquetas, loc="best", fontsize=8)
    return agregadas


def sombrear_huecos(eje, curvas: dict[str, pd.Series | None]) -> bool:
    """Sombrea en gris los tramos sin dato de las curvas (tarea #42).

    Se usan las curvas a su paso original, para marcar el hueco exacto
    aunque la gráfica esté agregada. Devuelve True si había algún hueco.
    """
    hay = False
    for serie in curvas.values():
        if serie is None or len(serie) < 2:
            continue
        medio_paso = dd.paso_de(serie) / 2
        for inicio, fin in dd.huecos(serie):
            eje.axvspan(inicio - medio_paso, fin + medio_paso, color=COLOR_HUECO, alpha=0.25, linewidth=0)
            hay = True
    return hay


class PanelVisualizadorDemanda:
    """Panel del visualizador de demanda, dentro de un contenedor de tkinter.

    `obtener_modelo` y `obtener_descripcion` devuelven el modelo activo de la
    pestaña "Modelos" (o None) y su descripción. Se piden cada vez, porque el
    usuario puede entrenar o cargar otro modelo mientras tanto. Desde aquí
    también se puede elegir un modelo guardado en un archivo.
    `estilizar` adapta la figura al modo claro u oscuro de la ventana.
    """

    OPCION_SESION = "Modelo de la pestaña Modelos"
    OPCION_ARCHIVO = "Modelo guardado en un archivo"

    def __init__(
        self,
        contenedor: tk.Misc,
        obtener_modelo: Callable[[], Any] = lambda: None,
        obtener_descripcion: Callable[[], str] = lambda: "",
        avisar: Callable[[str, str], None] | None = None,
        estilizar: Callable[[Figure], None] | None = None,
    ) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        self.contenedor = contenedor
        self.obtener_modelo = obtener_modelo
        self.obtener_descripcion = obtener_descripcion
        self.avisar = avisar
        self.estilizar = estilizar
        self.modelo_archivo: Any = None
        self.descripcion_archivo = ""
        self.datos: dd.DatosDemanda | None = None  # demanda real y programada del CSV
        self.ventana: tuple[pd.Timestamp, pd.Timestamp] | None = None
        self.curva_prevista: pd.Series | None = None
        self.modelo_prevista: Any = None  # modelo con el que se generó la curva prevista
        self.combos_granularidad: dict[str, ttk.Combobox] = {}
        self.dibujado: dict[str, dict[str, pd.Series | None]] = {}
        self._cola: queue.Queue = queue.Queue()
        self.generando = False

        self._construir_controles()
        self._construir_valores()

        self.figura, self.ejes = crear_figura()
        marco_graficas = ttk.Frame(contenedor)
        marco_graficas.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.lienzo = FigureCanvasTkAgg(self.figura, master=marco_graficas)
        # La barra de matplotlib permite hacer zoom, moverse y guardar la imagen.
        # A su derecha se muestran los valores de las curvas bajo el ratón (#41).
        barra_herramientas = NavigationToolbar2Tk(self.lienzo, marco_graficas, pack_toolbar=False)
        barra_herramientas.update()
        barra_herramientas.pack(side=tk.BOTTOM, fill=tk.X)
        self.lbl_cursor = ttk.Label(barra_herramientas, text=dd.texto_valores(None, {}))
        self.lbl_cursor.pack(side=tk.RIGHT, padx=(0, 8))
        self.lienzo.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.lienzo.mpl_connect("motion_notify_event", self._al_mover_raton)
        self._redibujar()

    # ------------------------------------------------------------------
    # Construcción
    # ------------------------------------------------------------------

    def _construir_controles(self) -> None:
        barra = ttk.Frame(self.contenedor)
        barra.pack(fill=tk.X)

        panel_datos = ttk.LabelFrame(barra, text="1. Datos de demanda", padding=8)
        panel_datos.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        ttk.Button(
            panel_datos, text="Cargar CSV (real y programada)", command=self.accion_cargar_csv
        ).pack(anchor=tk.W)
        self.lbl_csv = ttk.Label(panel_datos, text="Ningún archivo cargado", wraplength=300)
        self.lbl_csv.pack(anchor=tk.W, pady=(4, 0))
        # Qué datos faltan en la ventana (tarea #42).
        self.lbl_ausencias = ttk.Label(panel_datos, text="", wraplength=300, foreground="gray")
        self.lbl_ausencias.pack(anchor=tk.W, pady=(4, 0))

        panel_modelo = ttk.LabelFrame(barra, text="2. Modelo predictivo", padding=8)
        panel_modelo.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        self.combo_modelo = ttk.Combobox(
            panel_modelo, values=[self.OPCION_SESION, self.OPCION_ARCHIVO], state="readonly", width=30
        )
        self.combo_modelo.set(self.OPCION_SESION)
        self.combo_modelo.bind("<<ComboboxSelected>>", lambda _evento: self.accion_cambiar_modelo())
        self.combo_modelo.pack(anchor=tk.W)
        self.lbl_modelo = ttk.Label(panel_modelo, text="", wraplength=380)
        self.lbl_modelo.pack(anchor=tk.W, pady=(4, 0))

        panel_ventana = ttk.LabelFrame(barra, text="3. Ventana temporal", padding=8)
        panel_ventana.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(panel_ventana, text="Desde:").grid(row=0, column=0, sticky=tk.W)
        self.entrada_desde = ttk.Entry(panel_ventana, width=17)
        self.entrada_desde.grid(row=0, column=1, padx=(4, 0))
        ttk.Label(panel_ventana, text="Hasta:").grid(row=1, column=0, sticky=tk.W, pady=(4, 0))
        self.entrada_hasta = ttk.Entry(panel_ventana, width=17)
        self.entrada_hasta.grid(row=1, column=1, padx=(4, 0), pady=(4, 0))
        ttk.Label(panel_ventana, text="Formato: AAAA-MM-DD HH:MM", foreground="gray").grid(
            row=2, column=0, columnspan=2, sticky=tk.W, pady=(2, 0)
        )
        self.btn_generar = ttk.Button(
            panel_ventana, text="Generar curva prevista", command=self.accion_generar_curva
        )
        self.btn_generar.grid(row=3, column=0, columnspan=2, sticky=tk.EW, pady=(6, 0))
        self.barra_progreso = ttk.Progressbar(panel_ventana, mode="indeterminate")
        self.barra_progreso.grid(row=4, column=0, columnspan=2, sticky=tk.EW, pady=(4, 0))
        self.barra_progreso.grid_remove()

        self.actualizar_modelo()

        panel_gran = ttk.LabelFrame(self.contenedor, text="Granularidad del eje temporal", padding=8)
        panel_gran.pack(fill=tk.X, pady=(6, 0))
        for nombre in GRAFICAS:
            ttk.Label(panel_gran, text=f"{nombre.capitalize()}:").pack(side=tk.LEFT, padx=(0, 4))
            combo = ttk.Combobox(panel_gran, values=list(GRANULARIDADES), state="readonly", width=11)
            combo.set(GRANULARIDAD_INICIAL)
            combo.bind("<<ComboboxSelected>>", lambda _evento, n=nombre: self.accion_cambiar_granularidad(n))
            combo.pack(side=tk.LEFT, padx=(0, 14))
            self.combos_granularidad[nombre] = combo

    def _construir_valores(self) -> None:
        """Valores de demanda de la ventana (tarea #41), debajo de las gráficas."""
        marco = ttk.LabelFrame(self.contenedor, text="Valores de demanda en la ventana", padding=8)
        marco.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))
        columnas = list(dd.COLUMNAS_VALORES)
        self.tabla_valores = ttk.Treeview(marco, columns=columnas, show="headings", height=3)
        for columna in columnas:
            self.tabla_valores.heading(columna, text=columna)
            self.tabla_valores.column(columna, width=112, anchor=tk.CENTER)
        self.tabla_valores.pack(side=tk.LEFT)
        desvios = ttk.Frame(marco)
        desvios.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(12, 0))
        ttk.Label(desvios, text="Desvíos respecto a la demanda real").pack(anchor=tk.W)
        self.lbl_desvio_prevista = ttk.Label(desvios, text="", wraplength=420)
        self.lbl_desvio_prevista.pack(anchor=tk.W, pady=(4, 0))
        self.lbl_desvio_programada = ttk.Label(desvios, text="", wraplength=420)
        self.lbl_desvio_programada.pack(anchor=tk.W, pady=(4, 0))

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------

    def _estado(self, texto: str, tipo: str = "info") -> None:
        if self.avisar is not None:
            self.avisar(texto, tipo)

    def _error(self, titulo: str, texto: str) -> None:
        self._estado(texto, "error")
        messagebox.showerror(titulo, texto)

    @property
    def modelo(self) -> Any:
        if self.combo_modelo.get() == self.OPCION_ARCHIVO:
            return self.modelo_archivo
        return self.obtener_modelo()

    def actualizar_modelo(self) -> None:
        """Refresca el texto del modelo elegido (por ejemplo, al volver a la pestaña).

        Si el modelo ha cambiado desde que se generó la curva prevista, esa
        curva ya no corresponde al modelo elegido y se quita.
        """
        if self.combo_modelo.get() == self.OPCION_ARCHIVO:
            texto = self.descripcion_archivo or "Elige un archivo de modelo."
        else:
            texto = self.obtener_descripcion() if self.obtener_modelo() is not None else (
                "Todavía no hay modelo: entrena o carga uno en la pestaña Modelos, "
                "o elige uno guardado en un archivo."
            )
        self.lbl_modelo.config(text=texto)
        if self.curva_prevista is not None and self.modelo is not self.modelo_prevista:
            self.curva_prevista = None
            self.modelo_prevista = None
            self._redibujar()
            self._estado("Has cambiado de modelo: vuelve a generar la curva prevista.")

    def granularidad(self, grafica: str) -> str:
        """Frecuencia de pandas elegida para una gráfica (por ejemplo '1h')."""
        return GRANULARIDADES[self.combos_granularidad[grafica].get()]

    def curvas_ventana(self) -> dict[str, pd.Series | None]:
        """Las tres curvas recortadas a la ventana actual (None si no existen)."""
        if self.datos is None or self.ventana is None:
            return {"real": None, "programada": None, "prevista": None}
        desde, hasta = self.ventana
        return {
            "real": dd.recortar(self.datos.real, desde, hasta),
            "programada": dd.recortar(self.datos.programada, desde, hasta),
            "prevista": dd.recortar(self.curva_prevista, desde, hasta),
        }

    def _poner_ventana(self, desde: pd.Timestamp, hasta: pd.Timestamp) -> None:
        self.ventana = (desde, hasta)
        for entrada, fecha in ((self.entrada_desde, desde), (self.entrada_hasta, hasta)):
            entrada.delete(0, tk.END)
            entrada.insert(0, fecha.strftime(dd.FORMATO_FECHA))

    # ------------------------------------------------------------------
    # Dibujo (tarea #40) y valores (tarea #41)
    # ------------------------------------------------------------------

    def _redibujar(self, solo: str | None = None) -> None:
        curvas = self.curvas_ventana()
        tiene_programada = self.datos is None or self.datos.tiene_programada
        for nombre, eje in self.ejes.items():
            if solo is None or solo == nombre:
                self.dibujado[nombre] = dibujar_grafica(
                    eje, nombre, curvas, self.granularidad(nombre), tiene_programada
                )
        if self.estilizar is not None:
            self.estilizar(self.figura)
        self.lienzo.draw_idle()
        if solo is None:
            self._actualizar_valores(curvas)

    def _actualizar_valores(self, curvas: dict[str, pd.Series | None]) -> None:
        self.tabla_valores.delete(*self.tabla_valores.get_children())
        if self.datos is None:
            self.lbl_desvio_prevista.config(text="")
            self.lbl_desvio_programada.config(text="")
            self.lbl_ausencias.config(text="")
            return
        for fila in dd.resumen_valores(curvas).itertuples(index=False):
            self.tabla_valores.insert("", tk.END, values=list(fila))
        if curvas["prevista"] is None:
            self.lbl_desvio_prevista.config(text="Prevista frente a real: genera la curva prevista para compararla.")
        else:
            self.lbl_desvio_prevista.config(text=dd.texto_desvio("Prevista", dd.desvio(curvas["real"], curvas["prevista"])))
        if self.datos.tiene_programada:
            texto_programada = dd.texto_desvio("Programada", dd.desvio(curvas["real"], curvas["programada"]))
        else:
            texto_programada = "Programada frente a real: el CSV no tiene la columna Programada."
        self.lbl_desvio_programada.config(text=texto_programada)
        self.lbl_ausencias.config(text=dd.texto_ausencias(curvas, self.datos.tiene_programada))

    def _al_mover_raton(self, evento) -> None:
        nombre = next((n for n, eje in self.ejes.items() if eje is evento.inaxes), None)
        if nombre is None or evento.xdata is None or not self.dibujado.get(nombre):
            return
        instante = pd.Timestamp(mdates.num2date(evento.xdata)).tz_localize(None)
        self.lbl_cursor.config(text=dd.texto_valores(*dd.valores_en(instante, self.dibujado[nombre])))

    # ------------------------------------------------------------------
    # Acciones
    # ------------------------------------------------------------------

    def accion_cambiar_modelo(self) -> None:
        if self.combo_modelo.get() == self.OPCION_SESION:
            self.actualizar_modelo()
            return

        from src.prediccion import cargar_modelo

        ruta = filedialog.askopenfilename(
            title="Elegir modelo guardado",
            initialdir="models",
            filetypes=[("Modelo Joblib", "*.joblib"), ("Modelo Pickle", "*.pkl"), ("Todos los archivos", "*.*")],
        )
        if not ruta:
            self.actualizar_modelo()
            return
        try:
            paquete = cargar_modelo(ruta)
        except (FileNotFoundError, ValueError) as exc:
            self._estado(f"No se pudo cargar el modelo: {exc}", "error")
            messagebox.showerror("Error al cargar el modelo", f"{exc}\n\nElige otro archivo.")
            return
        self.modelo_archivo = paquete["modelo"]
        self.descripcion_archivo = paquete.get("descripcion", "")
        self.actualizar_modelo()
        self._estado("Modelo cargado correctamente en el visualizador.", "ok")

    def accion_cargar_csv(self) -> None:
        """Carga la demanda real y la programada y crea la ventana temporal (tarea #39)."""
        ruta = filedialog.askopenfilename(
            title="CSV con la demanda real y la programada",
            initialdir="data",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if not ruta:
            return
        try:
            datos = dd.cargar_demanda(ruta)
            desde, hasta = dd.ventana_por_defecto(datos, self.modelo)
        except (FileNotFoundError, ValueError) as exc:
            self._error("Error al cargar el CSV", f"{exc}\n\nRevisa el archivo y vuelve a intentarlo.")
            return

        self.datos = datos
        self.curva_prevista = None
        self.modelo_prevista = None
        self._poner_ventana(desde, hasta)
        self.lbl_csv.config(text=datos.resumen())
        self._redibujar()
        if not datos.tiene_programada:
            messagebox.showwarning("Falta la demanda programada", datos.texto_sin_dato())
        self._estado(
            f"CSV cargado. Ventana propuesta: del {desde:%d/%m/%Y %H:%M} al {hasta:%d/%m/%Y %H:%M}. "
            f"Puedes cambiarla y pulsar 'Generar curva prevista'. {datos.texto_sin_dato()}".strip(),
            "ok",
        )

    def accion_generar_curva(self) -> None:
        """Genera con el modelo elegido la curva prevista de toda la ventana (tarea #39)."""
        if self.generando:
            return
        if self.datos is None:
            messagebox.showwarning("Faltan los datos", "Primero carga el CSV con la demanda real y la programada.")
            self._estado("Primero carga el CSV con la demanda real y la programada.", "error")
            return
        modelo = self.modelo
        if modelo is None:
            self._estado("Primero elige un modelo predictivo.", "error")
            messagebox.showwarning("Falta el modelo", "Primero elige un modelo predictivo.")
            return
        try:
            desde = dd.leer_fecha(self.entrada_desde.get(), "Desde")
            hasta = dd.leer_fecha(self.entrada_hasta.get(), "Hasta")
            desde, hasta = dd.validar_ventana(self.datos, modelo, desde, hasta)
        except ValueError as exc:
            self._error("Ventana temporal no válida", str(exc))
            return

        self._poner_ventana(desde, hasta)
        self.curva_prevista = None
        self._redibujar()
        datos = self.datos
        self.generando = True
        self.btn_generar.state(["disabled"])
        self.barra_progreso.grid()
        self.barra_progreso.start(12)
        self._estado("Generando la curva prevista...")

        def trabajo() -> None:
            try:
                self._cola.put(("ok", modelo, dd.generar_prevista(modelo, datos, desde, hasta)))
            except Exception as exc:  # se muestra al usuario en el hilo de la interfaz
                self._cola.put(("error", modelo, exc))

        threading.Thread(target=trabajo, daemon=True).start()
        self.contenedor.after(100, self._esperar_curva)

    def _esperar_curva(self) -> None:
        try:
            tipo, modelo, valor = self._cola.get_nowait()
        except queue.Empty:
            self.contenedor.after(100, self._esperar_curva)
            return
        self.generando = False
        self.barra_progreso.stop()
        self.barra_progreso.grid_remove()
        self.btn_generar.state(["!disabled"])
        if tipo == "error":
            self._error("Error al generar la curva prevista", str(valor))
            return
        self.curva_prevista = valor
        self.modelo_prevista = modelo
        self._redibujar()
        desde, hasta = self.ventana
        aviso = dd.aviso_prevista(valor)
        self._estado(
            f"Curva prevista generada: {len(valor)} valores, del {desde:%d/%m/%Y %H:%M} al {hasta:%d/%m/%Y %H:%M}. {aviso}".strip(),
            "error" if aviso else "ok",
        )

    def accion_cambiar_granularidad(self, grafica: str) -> None:
        """Vuelve a dibujar solo la gráfica cuya granularidad ha cambiado (tarea #40)."""
        self._redibujar(solo=grafica)
        self._estado(f"Granularidad de '{GRAFICAS[grafica]}': {self.combos_granularidad[grafica].get()}.")
