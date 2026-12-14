"""Visualizador de demanda (historia #4).

Panel para contrastar la demanda real, la programada y la prevista por un
modelo en una misma ventana temporal. Tiene cuatro gráficas: una para cada
curva y una cuarta con las tres superpuestas, cada una con su propia
granularidad del eje temporal. Va dentro de la pestaña "4. Visualizador" de
la interfaz principal.

Estado actual (tarea #38, diseño de la interfaz): los controles y las
gráficas vacías están hechos, y se puede elegir el modelo. Lo que falta lo
completan las tareas siguientes del sprint:
    - #39 Implementar obtención de datos: cargar el CSV y generar la curva prevista.
    - #40 Implementar gráfico de demanda: dibujar las curvas con su granularidad.
    - #41 Mostrar valores de demanda.
    - #42 Gestionar ausencia de datos.
Los métodos que dependen de esas tareas están marcados con su número.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from matplotlib.figure import Figure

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


def preparar_eje_vacio(eje, titulo: str) -> None:
    """Deja una gráfica vacía con su título, sus ejes y un aviso en el centro."""
    eje.clear()
    eje.set_title(titulo, fontsize=10)
    eje.set_xlabel("Hora")
    eje.set_ylabel("Demanda (MW)")
    eje.grid(True, alpha=0.3)
    eje.text(
        0.5, 0.5, TEXTO_SIN_DATOS,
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


class PanelVisualizadorDemanda:
    """Panel del visualizador de demanda, dentro de un contenedor de tkinter.

    `obtener_modelo` y `obtener_descripcion` devuelven el modelo activo de la
    pestaña "Modelos" (o None) y su descripción. Se piden cada vez, porque el
    usuario puede entrenar o cargar otro modelo mientras tanto. Desde aquí
    también se puede elegir un modelo guardado en un archivo.
    """

    OPCION_SESION = "Modelo de la pestaña Modelos"
    OPCION_ARCHIVO = "Modelo guardado en un archivo"

    def __init__(
        self,
        contenedor: tk.Misc,
        obtener_modelo: Callable[[], Any] = lambda: None,
        obtener_descripcion: Callable[[], str] = lambda: "",
        avisar: Callable[[str, str], None] | None = None,
    ) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        self.contenedor = contenedor
        self.obtener_modelo = obtener_modelo
        self.obtener_descripcion = obtener_descripcion
        self.avisar = avisar
        self.modelo_archivo: Any = None
        self.descripcion_archivo = ""
        self.datos = None  # demanda real y programada del CSV (tarea #39)
        self.curva_prevista = None  # curva prevista de la ventana (tarea #39)
        self.combos_granularidad: dict[str, ttk.Combobox] = {}

        self._construir_controles()

        self.figura, self.ejes = crear_figura()
        marco_graficas = ttk.Frame(contenedor)
        marco_graficas.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.lienzo = FigureCanvasTkAgg(self.figura, master=marco_graficas)
        # La barra de matplotlib permite hacer zoom, moverse y guardar la imagen.
        NavigationToolbar2Tk(self.lienzo, marco_graficas).update()
        self.lienzo.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.lienzo.draw()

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
        self.lbl_csv = ttk.Label(panel_datos, text="Ningún archivo cargado")
        self.lbl_csv.pack(anchor=tk.W, pady=(4, 0))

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
        self.actualizar_modelo()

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
        ttk.Button(
            panel_ventana, text="Generar curva prevista", command=self.accion_generar_curva
        ).grid(row=3, column=0, columnspan=2, sticky=tk.EW, pady=(6, 0))

        panel_gran = ttk.LabelFrame(self.contenedor, text="Granularidad del eje temporal", padding=8)
        panel_gran.pack(fill=tk.X, pady=(6, 0))
        for nombre in GRAFICAS:
            ttk.Label(panel_gran, text=f"{nombre.capitalize()}:").pack(side=tk.LEFT, padx=(0, 4))
            combo = ttk.Combobox(panel_gran, values=list(GRANULARIDADES), state="readonly", width=11)
            combo.set(GRANULARIDAD_INICIAL)
            combo.bind("<<ComboboxSelected>>", lambda _evento, n=nombre: self.accion_cambiar_granularidad(n))
            combo.pack(side=tk.LEFT, padx=(0, 14))
            self.combos_granularidad[nombre] = combo

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------

    def _estado(self, texto: str, tipo: str = "info") -> None:
        if self.avisar is not None:
            self.avisar(texto, tipo)

    @property
    def modelo(self) -> Any:
        if self.combo_modelo.get() == self.OPCION_ARCHIVO:
            return self.modelo_archivo
        return self.obtener_modelo()

    def actualizar_modelo(self) -> None:
        """Refresca el texto del modelo elegido (por ejemplo, al volver a la pestaña)."""
        if self.combo_modelo.get() == self.OPCION_ARCHIVO:
            texto = self.descripcion_archivo or "Elige un archivo de modelo."
        else:
            texto = self.obtener_descripcion() if self.obtener_modelo() is not None else (
                "Todavía no hay modelo: entrena o carga uno en la pestaña Modelos, "
                "o elige uno guardado en un archivo."
            )
        self.lbl_modelo.config(text=texto)

    def _pendiente(self, accion: str, tarea: str) -> None:
        self._estado(f"{accion}: se completa en la tarea {tarea}.")
        messagebox.showinfo("En desarrollo", f"{accion} se completa en la tarea {tarea}.")

    def granularidad(self, grafica: str) -> str:
        """Frecuencia de pandas elegida para una gráfica (por ejemplo '1h')."""
        return GRANULARIDADES[self.combos_granularidad[grafica].get()]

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

    def accion_cargar_csv(self) -> None:  # tarea #39
        self._pendiente("La carga del CSV de demanda real y programada", "#39")

    def accion_generar_curva(self) -> None:  # tareas #39 y #40
        if self.modelo is None:
            self._estado("Primero elige un modelo predictivo.", "error")
            messagebox.showwarning("Falta el modelo", "Primero elige un modelo predictivo.")
            return
        self._pendiente("La generación de la curva prevista", "#39")

    def accion_cambiar_granularidad(self, grafica: str) -> None:  # tarea #40
        self._estado(
            f"Granularidad de '{GRAFICAS[grafica]}': {self.combos_granularidad[grafica].get()}. "
            "Se aplicará al dibujar las curvas (tarea #40)."
        )
