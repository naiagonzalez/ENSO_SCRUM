"""Interfaz gráfica para predecir la demanda eléctrica.

La ventana está organizada en pestañas que siguen el orden de uso:

    1. Datos: cargar el CSV, ver las primeras filas, elegir las columnas de
       entrada y salida, ver el informe de la purificación y tratar los
       valores inexistentes.
    2. Modelos: separar en entrenamiento y test, crear y comparar los modelos,
       ver la gráfica del modelo elegido y sus ventanas de información,
       guardarlos, cargarlos y reentrenarlos.
    3. Predicción: prever la demanda desde el final de los datos, en tabla y
       en gráfica.
    4. Visualizador: contrastar la demanda real, la programada y la prevista
       (historia #4, en `visualizador.py`).
    5. Optimizador: buscar los mejores hiperparámetros del modelo elegido con
       un CSV actualizado (historia #5, en `panel_optimizador.py`).

Las pestañas 2 y 3 se desbloquean al terminar la anterior, y la 5 en cuanto
hay un modelo disponible, creado o cargado. El entrenamiento
se hace en segundo plano, con una barra de progreso, para que la ventana no
se quede congelada. La lógica está en `purificacion.py` y `prediccion.py`; el
mensaje sobre si el error cumple el objetivo del cliente sale de `feedback.py`.
"""
from __future__ import annotations

import copy
import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

import pandas as pd
from matplotlib.figure import Figure

from src.data_loader import cargar_csv
from src import grafica_modelo
from src.feedback import comparar_con_anterior, interpretar_metricas
from src.info_modelo import (
    SIN_MODELO,
    informacion_modelo,
    texto_descripcion,
    texto_metodo,
    texto_metrica,
)
from src.prediccion import (
    ResultadoEvaluacion,
    cargar_modelo,
    crear_y_evaluar_modelos,
    describir_modelo,
    evaluar_modelo,
    guardar_modelo,
    pronosticar,
    separar_train_test,
)
from src.purificacion import (
    METODOS_INEXISTENTES,
    columnas_candidatas,
    columnas_por_defecto,
    contar_inexistentes,
    leer_numero,
    purificar_serie,
    tratar_inexistentes,
)

PESTANA_DATOS, PESTANA_MODELOS, PESTANA_PREDICCION, PESTANA_VISUALIZADOR, PESTANA_OPTIMIZADOR = range(5)
TEXTO_GRAFICA_MODELO_VACIA = grafica_modelo.TEXTO_SIN_MODELO
COLORES_ESTADO = {"info": "", "ok": "#1a7f37", "error": "#c62828"}


def aplicar_tema(root: tk.Tk, tema: str = "light") -> bool:
    """Aplica el tema Sun Valley (sv-ttk), con aspecto de aplicación actual.

    Si sv-ttk no está instalado, usa el tema "clam" de tkinter y devuelve False.
    """
    try:
        import sv_ttk

        sv_ttk.set_theme(tema)
        return True
    except Exception:
        estilo = ttk.Style(root)
        if "clam" in estilo.theme_names():
            estilo.theme_use("clam")
        return False


def rellenar_tabla(tabla: ttk.Treeview, datos: pd.DataFrame, anchos: dict[str, int] | None = None) -> None:
    """Vuelca un DataFrame en una tabla de tkinter (Treeview)."""
    tabla.delete(*tabla.get_children())
    columnas = [str(c) for c in datos.columns]
    tabla.configure(columns=columnas, show="headings")
    for columna in columnas:
        tabla.heading(columna, text=columna)
        ancho = (anchos or {}).get(columna, max(90, min(320, 9 * len(columna))))
        tabla.column(columna, width=ancho, anchor=tk.W if columna == columnas[0] else tk.E, stretch=True)
    for fila in datos.itertuples(index=False):
        tabla.insert("", tk.END, values=[_formatear(valor) for valor in fila])


def _formatear(valor: Any) -> str:
    if isinstance(valor, float):
        return numero(valor, 2 if abs(valor) < 1000 else 0)
    if isinstance(valor, pd.Timestamp):
        return valor.strftime("%Y-%m-%d %H:%M")
    return str(valor)


def numero(valor: float, decimales: int = 2) -> str:
    """Número con coma decimal y espacio de miles, como se escribe en español."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", " ").replace(".", ",")


def estilo_figura(figura: Figure, oscuro: bool) -> None:
    """Adapta los colores de una figura de matplotlib al modo claro u oscuro."""
    fondo, texto = ("#1c1c1c", "#e6e6e6") if oscuro else ("#ffffff", "#1c1c1c")
    figura.set_facecolor(fondo)
    for eje in figura.axes:
        eje.set_facecolor(fondo)
        eje.tick_params(colors=texto)
        eje.xaxis.label.set_color(texto)
        eje.yaxis.label.set_color(texto)
        eje.title.set_color(texto)
        for borde in eje.spines.values():
            borde.set_color(texto)


def crear_tabla(contenedor: tk.Misc, alto: int = 8) -> ttk.Treeview:
    """Tabla con barra de desplazamiento vertical, ya colocada en el contenedor."""
    marco = ttk.Frame(contenedor)
    marco.pack(fill=tk.BOTH, expand=True)
    tabla = ttk.Treeview(marco, height=alto, show="headings")
    barra = ttk.Scrollbar(marco, orient=tk.VERTICAL, command=tabla.yview)
    tabla.configure(yscrollcommand=barra.set)
    tabla.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    barra.pack(side=tk.RIGHT, fill=tk.Y)
    return tabla


class VentanaPrediccionDemanda:
    """Ventana principal con las cinco pestañas."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ENSO_SCRUM - Predicción de Demanda Eléctrica")
        self.root.geometry("1200x860")
        self.root.minsize(1000, 720)
        self.tema = "light"
        self.tema_moderno = aplicar_tema(root, self.tema)

        self.datos: pd.DataFrame | None = None
        self.serie_sin_tratar: pd.Series | None = None
        self.serie: pd.Series | None = None  # serie ya preprocesada
        self.train: pd.Series | None = None
        self.test: pd.Series | None = None
        self.resultados: list[ResultadoEvaluacion] = []
        self.resultado_activo: ResultadoEvaluacion | None = None
        self.paquete_cargado: dict[str, Any] | None = None
        self.ruta_modelo_actual: str | None = None
        self.trabajando = False
        self._cola: queue.Queue = queue.Queue()
        self._botones_bloqueables: list[ttk.Button] = []

        self._construir_ui()
        self._actualizar_pestanas()

    # ------------------------------------------------------------------
    # Construcción de la ventana
    # ------------------------------------------------------------------

    def _construir_ui(self) -> None:
        cabecera = ttk.Frame(self.root, padding=(14, 10, 14, 4))
        cabecera.pack(fill=tk.X)
        ttk.Label(cabecera, text="Predicción de demanda eléctrica", font=("", 17, "bold")).pack(side=tk.LEFT)
        self.btn_tema = ttk.Button(cabecera, text="Modo oscuro", command=self.accion_cambiar_tema)
        self.btn_tema.pack(side=tk.RIGHT)

        # La barra de estado se coloca antes que las pestañas para que siempre se vea.
        pie = ttk.Frame(self.root, padding=(14, 0, 14, 10))
        pie.pack(side=tk.BOTTOM, fill=tk.X)
        self.barra_progreso = ttk.Progressbar(pie, mode="indeterminate", length=180)
        self.lbl_estado = ttk.Label(pie, text="", anchor=tk.W)
        self.lbl_estado.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.pestanas = ttk.Notebook(self.root)
        self.pestanas.pack(fill=tk.BOTH, expand=True, padx=14, pady=(4, 6))
        self.pestanas.bind("<<NotebookTabChanged>>", lambda _evento: self._al_cambiar_pestana())

        self._construir_pestana_datos()
        self._construir_pestana_modelos()
        self._construir_pestana_prediccion()
        self._construir_pestana_visualizador()
        self._construir_pestana_optimizador()

        self._estado("Empieza cargando un archivo CSV en la pestaña Datos.")

    def _boton(self, contenedor: tk.Misc, texto: str, accion: Callable[[], None], principal: bool = False) -> ttk.Button:
        estilo = "Accent.TButton" if principal and self.tema_moderno else "TButton"
        boton = ttk.Button(contenedor, text=texto, command=accion, style=estilo)
        self._botones_bloqueables.append(boton)
        return boton

    def _construir_pestana_datos(self) -> None:
        pestana = ttk.Frame(self.pestanas, padding=12)
        self.pestanas.add(pestana, text="  1. Datos  ")

        barra = ttk.Frame(pestana)
        barra.pack(fill=tk.X)
        self._boton(barra, "Cargar CSV", self.accion_cargar_csv, principal=True).pack(side=tk.LEFT)
        self.lbl_csv = ttk.Label(barra, text="Ningún archivo cargado")
        self.lbl_csv.pack(side=tk.LEFT, padx=12)

        marco_previa = ttk.LabelFrame(pestana, text="Primeras filas", padding=8)
        marco_previa.pack(fill=tk.X, pady=(10, 0))
        self.tabla_previa = crear_tabla(marco_previa, alto=5)

        # Columnas con las que se crea el modelo (historia #3).
        marco_columnas = ttk.LabelFrame(pestana, text="Columnas del modelo", padding=8)
        marco_columnas.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(marco_columnas, text="Entrada (fecha y hora):").pack(side=tk.LEFT)
        self.combo_entrada = ttk.Combobox(marco_columnas, state="readonly", width=16)
        self.combo_entrada.pack(side=tk.LEFT, padx=(6, 18))
        ttk.Label(marco_columnas, text="Salida (variable a predecir):").pack(side=tk.LEFT)
        self.combo_salida = ttk.Combobox(marco_columnas, state="readonly", width=16)
        self.combo_salida.pack(side=tk.LEFT, padx=(6, 18))
        for combo in (self.combo_entrada, self.combo_salida):
            combo.bind("<<ComboboxSelected>>", lambda _evento: self.accion_cambiar_columnas())
        self.lbl_columnas = ttk.Label(
            marco_columnas, text="Carga un CSV para elegirlas. Por defecto: Hora y Real.", foreground="gray"
        )
        self.lbl_columnas.pack(side=tk.LEFT)

        inferior = ttk.Frame(pestana)
        inferior.pack(fill=tk.BOTH, expand=True, pady=(10, 0))

        marco_informe = ttk.LabelFrame(inferior, text="Purificación de los datos", padding=8)
        marco_informe.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        self.lbl_informe = ttk.Label(marco_informe, text="Todavía no hay datos.", justify=tk.LEFT, anchor=tk.NW)
        self.lbl_informe.pack(fill=tk.BOTH, expand=True)

        marco_prepro = ttk.LabelFrame(inferior, text="Valores inexistentes", padding=10)
        marco_prepro.pack(side=tk.LEFT, fill=tk.Y)
        self.lbl_inexistentes = ttk.Label(marco_prepro, text="Carga un CSV para ver cuántos hay.", wraplength=320)
        self.lbl_inexistentes.grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 10))
        ttk.Label(marco_prepro, text="Tratamiento:").grid(row=1, column=0, sticky=tk.W)
        self.combo_inexistentes = ttk.Combobox(
            marco_prepro, values=list(METODOS_INEXISTENTES), state="readonly", width=12
        )
        self.combo_inexistentes.set("interpolar")
        self.combo_inexistentes.grid(row=1, column=1, sticky=tk.W, padx=(6, 0), pady=3)
        ttk.Label(marco_prepro, text="Ventana (media/mediana):").grid(row=2, column=0, sticky=tk.W)
        self.entrada_ventana = ttk.Entry(marco_prepro, width=8)
        self.entrada_ventana.insert(0, "12")
        self.entrada_ventana.grid(row=2, column=1, sticky=tk.W, padx=(6, 0), pady=3)
        ttk.Label(marco_prepro, text="Constante:").grid(row=3, column=0, sticky=tk.W)
        self.entrada_constante = ttk.Entry(marco_prepro, width=8)
        self.entrada_constante.grid(row=3, column=1, sticky=tk.W, padx=(6, 0), pady=3)
        self._boton(marco_prepro, "Aplicar preprocesado", self.accion_aplicar_preprocesado, principal=True).grid(
            row=4, column=0, columnspan=2, sticky=tk.EW, pady=(10, 0)
        )

    def _construir_pestana_modelos(self) -> None:
        pestana = ttk.Frame(self.pestanas, padding=12)
        self.pestanas.add(pestana, text="  2. Modelos  ")

        config = ttk.LabelFrame(pestana, text="Separación en entrenamiento y test", padding=10)
        config.pack(fill=tk.X)
        ttk.Label(config, text="Ventana de test:").grid(row=0, column=0, sticky=tk.W)
        self.entrada_test = ttk.Entry(config, width=9)
        self.entrada_test.insert(0, "30D")
        self.entrada_test.grid(row=0, column=1, padx=(6, 16))
        ttk.Label(config, text="Ventana de entrenamiento:").grid(row=0, column=2, sticky=tk.W)
        self.entrada_train = ttk.Entry(config, width=9)
        self.entrada_train.grid(row=0, column=3, padx=(6, 16))
        ttk.Label(config, text="Métrica:").grid(row=0, column=4, sticky=tk.W)
        self.combo_metrica = ttk.Combobox(config, values=["mape", "mae", "rmse"], state="readonly", width=7)
        self.combo_metrica.set("mape")
        self.combo_metrica.grid(row=0, column=5, padx=(6, 16))
        ttk.Label(config, text="Evaluar a:").grid(row=0, column=6, sticky=tk.W)
        self.combo_eval = ttk.Combobox(config, values=["1D", "7D"], state="readonly", width=5)
        self.combo_eval.set("1D")
        self.combo_eval.grid(row=0, column=7, padx=(6, 16))
        self._boton(config, "Entrenar y comparar modelos", self.accion_entrenar, principal=True).grid(
            row=0, column=8, sticky=tk.E
        )
        ttk.Label(
            config,
            text="Tamaños como duración (30D, 12h) o número de pasos (288). Entrenamiento vacío = todo lo anterior al test.",
            foreground="gray",
        ).grid(row=1, column=0, columnspan=9, sticky=tk.W, pady=(6, 0))

        marco_tabla = ttk.LabelFrame(pestana, text="Comparación de modelos (pulsa una fila para elegir el modelo)", padding=8)
        marco_tabla.pack(fill=tk.X, pady=(10, 0))
        self.tabla_modelos = crear_tabla(marco_tabla, alto=4)
        self.tabla_modelos.bind("<<TreeviewSelect>>", lambda _evento: self._al_elegir_modelo())

        inferior = ttk.Frame(pestana)
        inferior.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        acciones = ttk.LabelFrame(inferior, text="Acciones", padding=10)
        acciones.pack(side=tk.RIGHT, fill=tk.Y)

        marco_info = ttk.LabelFrame(inferior, text="Modelo elegido", padding=8)
        marco_info.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        self.texto_info = tk.Text(marco_info, width=32, height=12, wrap=tk.WORD, relief=tk.FLAT, font=("", 11))
        self.texto_info.pack(fill=tk.BOTH, expand=True)
        self._escribir_info("Todavía no hay ningún modelo. Entrena los modelos o carga uno guardado.")

        # Gráfica del modelo elegido sobre el periodo de test (historia #3).
        self._construir_grafica_modelo(inferior)

        for texto, accion in (
            ("Guardar modelo", self.accion_guardar_modelo),
            ("Cargar modelo guardado", self.accion_cargar_modelo),
            ("Reentrenar con los datos actuales", self.accion_reentrenar_modelo),
        ):
            self._boton(acciones, texto, accion).pack(fill=tk.X, pady=3)

        # Ventanas de información del modelo (historia #3).
        ttk.Separator(acciones).pack(fill=tk.X, pady=(10, 6))
        ttk.Label(acciones, text="Información del modelo:").pack(anchor=tk.W, pady=(0, 3))
        for texto, accion in (
            ("Descripción", self.accion_info_descripcion),
            ("Método e hiperparámetros", self.accion_info_metodo),
            ("Métrica general", self.accion_info_metrica),
        ):
            self._boton(acciones, texto, accion).pack(fill=tk.X, pady=3)

    def _construir_grafica_modelo(self, contenedor: tk.Misc) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        marco = ttk.LabelFrame(contenedor, text="Gráfica del modelo en el periodo de test", padding=8)
        marco.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        opciones = ttk.Frame(marco)
        opciones.pack(fill=tk.X)
        ttk.Label(opciones, text="Ver:").pack(side=tk.LEFT)
        self.combo_periodo_modelo = ttk.Combobox(
            opciones, values=list(grafica_modelo.PERIODOS), state="readonly", width=14
        )
        self.combo_periodo_modelo.set(grafica_modelo.PERIODO_INICIAL)
        self.combo_periodo_modelo.bind("<<ComboboxSelected>>", lambda _evento: self._actualizar_grafica_modelo())
        self.combo_periodo_modelo.pack(side=tk.LEFT, padx=(6, 12))
        ttk.Label(opciones, text="Línea: predicción · Puntos: observado", foreground="gray").pack(side=tk.LEFT)
        self.figura_modelo = Figure(figsize=(6, 3.2), dpi=100, layout="constrained")
        self.eje_modelo = self.figura_modelo.add_subplot()
        self._grafica_modelo_vacia()
        self.lienzo_modelo = FigureCanvasTkAgg(self.figura_modelo, master=marco)
        barra = NavigationToolbar2Tk(self.lienzo_modelo, marco, pack_toolbar=False)
        barra.update()
        barra.pack(side=tk.BOTTOM, fill=tk.X)
        self.lienzo_modelo.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.lienzo_modelo.draw()

    def _grafica_modelo_vacia(self, texto: str = TEXTO_GRAFICA_MODELO_VACIA) -> None:
        grafica_modelo.preparar_eje_vacio(self.eje_modelo, texto)

    def _actualizar_grafica_modelo(self, resultado: ResultadoEvaluacion | None = None) -> None:
        """Dibuja la predicción del test frente a los valores observados (historia #3).

        Si no se puede (no hay modelo, el modelo falló o viene de un archivo
        sin su evaluación), la gráfica explica el motivo.
        """
        resultado = resultado or self.resultado_activo
        if resultado is not None:
            grafica_modelo.dibujar_evaluacion(
                self.eje_modelo, resultado, self.serie, self.combo_periodo_modelo.get()
            )
        elif self.paquete_cargado is not None:
            self._grafica_modelo_vacia(grafica_modelo.TEXTO_MODELO_CARGADO)
        else:
            self._grafica_modelo_vacia()
        estilo_figura(self.figura_modelo, self.tema == "dark")
        self.lienzo_modelo.draw_idle()

    def _construir_pestana_prediccion(self) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        pestana = ttk.Frame(self.pestanas, padding=12)
        self.pestanas.add(pestana, text="  3. Predicción  ")

        barra = ttk.Frame(pestana)
        barra.pack(fill=tk.X)
        ttk.Label(barra, text="Horizonte:").pack(side=tk.LEFT)
        self.combo_horizonte = ttk.Combobox(barra, values=["12h", "1D", "2D", "7D"], width=6)
        self.combo_horizonte.set("1D")
        self.combo_horizonte.pack(side=tk.LEFT, padx=(6, 12))
        self._boton(barra, "Predecir demanda", self.accion_predecir_demanda, principal=True).pack(side=tk.LEFT)
        self.lbl_prediccion = ttk.Label(barra, text="")
        self.lbl_prediccion.pack(side=tk.LEFT, padx=12)

        cuerpo = ttk.Frame(pestana)
        cuerpo.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        marco_tabla = ttk.LabelFrame(cuerpo, text="Valores previstos (uno por hora)", padding=8)
        marco_tabla.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        self.tabla_prediccion = crear_tabla(marco_tabla, alto=20)

        marco_grafica = ttk.LabelFrame(cuerpo, text="Demanda real reciente y prevista", padding=8)
        marco_grafica.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.figura_prediccion = Figure(figsize=(7, 4.5), dpi=100, layout="constrained")
        self.eje_prediccion = self.figura_prediccion.add_subplot()
        self._grafica_prediccion_vacia()
        self.lienzo_prediccion = FigureCanvasTkAgg(self.figura_prediccion, master=marco_grafica)
        self.lienzo_prediccion.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.lienzo_prediccion.draw()

    def _construir_pestana_visualizador(self) -> None:
        from src.visualizador import PanelVisualizadorDemanda

        pestana = ttk.Frame(self.pestanas, padding=12)
        self.pestanas.add(pestana, text="  4. Visualizador  ")
        self.panel_visualizador = PanelVisualizadorDemanda(
            pestana,
            obtener_modelo=self._modelo_activo,
            obtener_descripcion=self._descripcion_modelo_activo,
            avisar=self._estado,
            estilizar=lambda figura: estilo_figura(figura, self.tema == "dark"),
        )

    def _construir_pestana_optimizador(self) -> None:
        from src.panel_optimizador import PanelOptimizador

        pestana = ttk.Frame(self.pestanas, padding=12)
        self.pestanas.add(pestana, text="  5. Optimizador  ")
        self.panel_optimizador = PanelOptimizador(
            pestana,
            obtener_modelo=self._modelo_activo,
            obtener_descripcion=self._descripcion_modelo_activo,
            obtener_preprocesado=self._opciones_preprocesado,
            obtener_horizonte=lambda: self.combo_eval.get().strip() or "1D",
            avisar=self._estado,
        )

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------

    def _opciones_preprocesado(self) -> dict[str, Any]:
        """Opciones de la pestaña Datos, para preprocesar igual el CSV del optimizador."""
        metodo = self.combo_inexistentes.get().strip() or "interpolar"
        opciones: dict[str, Any] = {
            "col_fecha": self.combo_entrada.get().strip() or "Hora",
            "col_objetivo": self.combo_salida.get().strip() or "Real",
            "metodo_inexistentes": metodo,
            "ventana": leer_numero(
                self.entrada_ventana.get() or "12", "El tamaño de la ventana de la pestaña Datos", entero=True
            ),
        }
        if metodo == "constante":
            opciones["valor_constante"] = leer_numero(
                self.entrada_constante.get(), "El valor constante de la pestaña Datos"
            )
        return opciones

    def _estado(self, texto: str, tipo: str = "info") -> None:
        self.lbl_estado.config(text=texto, foreground=COLORES_ESTADO.get(tipo, ""))

    def _escribir_info(self, texto: str) -> None:
        self.texto_info.config(state=tk.NORMAL)
        self.texto_info.delete("1.0", tk.END)
        self.texto_info.insert(tk.END, texto)
        self.texto_info.config(state=tk.DISABLED)

    def _actualizar_pestanas(self) -> None:
        """Desbloquea cada pestaña cuando se ha terminado el paso anterior."""
        hay_datos = self.serie is not None
        hay_modelo = self._modelo_activo() is not None
        self.pestanas.tab(PESTANA_MODELOS, state=tk.NORMAL if hay_datos else tk.DISABLED)
        self.pestanas.tab(PESTANA_PREDICCION, state=tk.NORMAL if hay_datos and hay_modelo else tk.DISABLED)
        # El optimizador se habilita en cuanto hay un modelo, creado o cargado (historia #5).
        self.pestanas.tab(PESTANA_OPTIMIZADOR, state=tk.NORMAL if hay_modelo else tk.DISABLED)
        if hasattr(self, "panel_optimizador"):
            self.panel_optimizador.actualizar_modelo()

    def _al_cambiar_pestana(self) -> None:
        actual = self.pestanas.index("current")
        if actual == PESTANA_VISUALIZADOR:
            self.panel_visualizador.actualizar_modelo()
        elif actual == PESTANA_OPTIMIZADOR:
            self.panel_optimizador.actualizar_modelo()

    def _modelo_activo(self):
        if self.resultado_activo is not None:
            return self.resultado_activo.modelo
        if self.paquete_cargado is not None:
            return self.paquete_cargado["modelo"]
        return None

    def _descripcion_modelo_activo(self) -> str:
        if self.resultado_activo is not None:
            return self.resultado_activo.modelo.descripcion()
        if self.paquete_cargado is not None:
            return self.paquete_cargado.get("descripcion", "")
        return ""

    @staticmethod
    def _leer_tamano(texto: str) -> str | int:
        texto = texto.strip()
        if texto.isdigit():
            return int(texto)
        try:
            pd.Timedelta(texto)
        except ValueError as exc:
            raise ValueError(f"'{texto}' no es un tamaño válido. Usa, por ejemplo, 30D, 12h o 288.") from exc
        return texto

    def _separar(self) -> bool:
        """Separa la serie con los tamaños de la pestaña Modelos. Devuelve False si no se puede."""
        try:
            tam_test = self._leer_tamano(self.entrada_test.get())
            texto_train = self.entrada_train.get().strip()
            tam_train = self._leer_tamano(texto_train) if texto_train else None
            self.train, self.test = separar_train_test(self.serie, tam_test, tam_train)
        except ValueError as exc:
            messagebox.showerror("Error en la separación", f"{exc}\n\nSe cancela la separación.")
            self._estado(f"Separación cancelada: {exc}", "error")
            return False
        self._estado(self._texto_separacion(), "ok")
        return True

    def _texto_separacion(self) -> str:
        """Confirmación de la separación con el tamaño de cada conjunto."""
        if self.train is None or self.test is None:
            return ""
        return (
            f"Separación realizada correctamente. Entrenamiento: {len(self.train)} filas "
            f"({self.train.index.min():%d/%m/%Y} - {self.train.index.max():%d/%m/%Y}). "
            f"Test: {len(self.test)} filas ({self.test.index.min():%d/%m/%Y} - {self.test.index.max():%d/%m/%Y})."
        )

    # ------------------------------------------------------------------
    # Tareas largas en segundo plano
    # ------------------------------------------------------------------

    def _en_segundo_plano(self, mensaje: str, trabajo: Callable[[], Any], al_terminar: Callable[[Any], None]) -> None:
        """Ejecuta `trabajo` en otro hilo y llama a `al_terminar` con el resultado.

        Mientras tanto se bloquean los botones y se mueve la barra de progreso.
        tkinter no se puede tocar desde otro hilo, así que el resultado se pasa
        por una cola y se recoge desde el hilo de la ventana con `after`.
        """
        self.trabajando = True
        for boton in self._botones_bloqueables:
            boton.state(["disabled"])
        self.barra_progreso.pack(side=tk.RIGHT)
        self.barra_progreso.start(12)
        self._estado(mensaje)

        def ejecutar() -> None:
            try:
                self._cola.put(("ok", trabajo()))
            except Exception as exc:  # se muestra al usuario al terminar
                self._cola.put(("error", exc))

        threading.Thread(target=ejecutar, daemon=True).start()
        self.root.after(150, lambda: self._esperar_resultado(al_terminar))

    def _esperar_resultado(self, al_terminar: Callable[[Any], None]) -> None:
        try:
            tipo, valor = self._cola.get_nowait()
        except queue.Empty:
            self.root.after(150, lambda: self._esperar_resultado(al_terminar))
            return
        self.barra_progreso.stop()
        self.barra_progreso.pack_forget()
        for boton in self._botones_bloqueables:
            boton.state(["!disabled"])
        self.trabajando = False
        if tipo == "error":
            self._estado(f"Error: {valor}", "error")
            messagebox.showerror("Error", str(valor))
            return
        al_terminar(valor)

    # ------------------------------------------------------------------
    # Pestaña 1: datos
    # ------------------------------------------------------------------

    def accion_cargar_csv(self) -> None:
        """Carga el CSV, enseña las primeras filas y avisa de los valores inexistentes."""
        ruta = filedialog.askopenfilename(
            title="Seleccionar archivo CSV",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if not ruta:
            return

        try:
            datos = cargar_csv(ruta)
            temporales, numericas = columnas_candidatas(datos)
            entrada, salida = columnas_por_defecto(temporales, numericas)
            serie, informe = purificar_serie(datos, col_fecha=entrada, col_objetivo=salida, metodo_inexistentes=None)
        except Exception as exc:
            messagebox.showerror("Error al cargar el CSV", f"{exc}\n\nRevisa el archivo y vuelve a intentarlo.")
            self._estado(f"No se pudo cargar el CSV: {exc}", "error")
            return

        self.datos = datos
        self.combo_entrada.config(values=temporales)
        self.combo_entrada.set(entrada)
        self.combo_salida.config(values=numericas)
        self.combo_salida.set(salida)
        self.lbl_columnas.config(text="Si las cambias, los datos se vuelven a preparar.")
        self.lbl_csv.config(text=f"{Path(ruta).name}  ·  {len(datos)} filas")
        rellenar_tabla(self.tabla_previa, datos.head(5))
        self._preparar_serie(serie, informe)

    def accion_cambiar_columnas(self) -> None:
        """Vuelve a purificar los datos con las columnas elegidas (historia #3).

        Cambiar de columnas es como empezar con otros datos: se descartan el
        preprocesado, la separación y los modelos creados con las anteriores.
        """
        if self.datos is None:
            return
        entrada, salida = self.combo_entrada.get(), self.combo_salida.get()
        try:
            serie, informe = purificar_serie(
                self.datos, col_fecha=entrada, col_objetivo=salida, metodo_inexistentes=None
            )
        except ValueError as exc:
            messagebox.showerror(
                "Columnas no válidas",
                f"No se pueden usar '{entrada}' y '{salida}': {exc}\n\nElige otras columnas.",
            )
            self._estado(f"Columnas no válidas: {exc}", "error")
            return
        self._preparar_serie(serie, informe, f"Columnas elegidas: entrada '{entrada}' y salida '{salida}'.")

    def _preparar_serie(self, serie: pd.Series, informe, origen: str = "CSV cargado.") -> None:
        """Deja lista la serie sin tratar y avisa de los valores inexistentes."""
        self.serie_sin_tratar = serie
        self.serie = None
        self.train = self.test = None
        self.resultados = []
        self.resultado_activo = None
        self.tabla_modelos.delete(*self.tabla_modelos.get_children())
        if self.paquete_cargado is None:
            # Un modelo cargado de un archivo se conserva para poder reentrenarlo con estos datos.
            self._escribir_info("Todavía no hay ningún modelo. Entrena los modelos o carga uno guardado.")
        self._actualizar_grafica_modelo()
        self.lbl_informe.config(text=informe.resumen())

        faltan = contar_inexistentes(serie)
        if faltan == 0:
            self.serie = serie
            self.lbl_inexistentes.config(text="No hay valores inexistentes. Los datos están listos.")
            self._estado(f"{origen} No hay valores inexistentes: ya puedes pasar a la pestaña Modelos.", "ok")
            messagebox.showinfo("Preprocesado completado", "No hay valores inexistentes: los datos están listos.")
        else:
            self.lbl_inexistentes.config(
                text=f"Hay {faltan} valores inexistentes. Elige el tratamiento y pulsa 'Aplicar preprocesado'."
            )
            self._estado(f"{origen} Hay {faltan} valores inexistentes por tratar.")
            messagebox.showwarning(
                "Valores inexistentes",
                f"Se han detectado {faltan} valores inexistentes.\n\n"
                "Elige qué hacer con ellos y pulsa 'Aplicar preprocesado'.",
            )
        self._actualizar_pestanas()

    def accion_aplicar_preprocesado(self) -> None:
        """Aplica el tratamiento elegido a los valores inexistentes, tras confirmarlo."""
        if self.serie_sin_tratar is None:
            messagebox.showwarning("Aviso", "Primero carga un archivo CSV.")
            return

        metodo = self.combo_inexistentes.get().strip() or "interpolar"
        faltan = contar_inexistentes(self.serie_sin_tratar)
        if not messagebox.askyesno(
            "Confirmar preprocesado",
            f"Se van a tratar {faltan} valores inexistentes con el método '{metodo}'.\n\n¿Aplicar los cambios?",
        ):
            self._estado("Preprocesado cancelado. Puedes cambiar las opciones y volver a aplicarlo.")
            return

        try:
            ventana = leer_numero(self.entrada_ventana.get() or "12", "El tamaño de la ventana", entero=True)
            constante = None
            if metodo == "constante":
                texto = self.entrada_constante.get().strip()
                if not texto:
                    raise ValueError("Has elegido rellenar con una constante: escribe el valor.")
                constante = leer_numero(texto, "El valor constante")
            serie = tratar_inexistentes(self.serie_sin_tratar, metodo, ventana, constante)
            if serie.dropna().empty:
                raise ValueError("Después del preprocesado no queda ningún dato.")
        except ValueError as exc:
            messagebox.showerror(
                "Error en el preprocesado",
                f"{exc}\n\nCambia las opciones y vuelve a pulsar 'Aplicar preprocesado'.",
            )
            self._estado(f"Error en el preprocesado: {exc}", "error")
            return

        self.serie = serie
        self.train = self.test = None
        self.lbl_inexistentes.config(text=f"Tratados con '{metodo}'. Valores resultantes: {len(serie)}.")
        self._estado("Preprocesado completado. Ya puedes pasar a la pestaña Modelos.", "ok")
        messagebox.showinfo("Preprocesado completado", f"Preprocesado aplicado correctamente ({metodo}).")
        self._actualizar_pestanas()

    # ------------------------------------------------------------------
    # Pestaña 2: modelos
    # ------------------------------------------------------------------

    def accion_entrenar(self) -> None:
        if self.serie is None:
            messagebox.showwarning("Aviso", "Primero carga el CSV y termina el preprocesado.")
            return
        if not self._separar():
            return
        metrica = self.combo_metrica.get().strip() or "mape"
        horizonte = self.combo_eval.get().strip() or "1D"
        train, test = self.train, self.test
        self._en_segundo_plano(
            "Creando y evaluando los modelos. Puede tardar unos segundos...",
            lambda: crear_y_evaluar_modelos(train, test, horizonte=horizonte, metrica=metrica),
            self._al_terminar_entrenamiento,
        )

    def _al_terminar_entrenamiento(self, resultados: list[ResultadoEvaluacion]) -> None:
        self.resultados = resultados
        self.paquete_cargado = None
        filas = []
        for r in resultados:
            filas.append({
                "Modelo": r.nombre if not r.errores else f"{r.nombre} (error)",
                "MAPE test (%)": r.metricas_test.get("mape", float("nan")),
                "MAE test (MW)": r.metricas_test.get("mae", float("nan")),
                "RMSE test (MW)": r.metricas_test.get("rmse", float("nan")),
                "MAPE entrenamiento (%)": r.metricas_entrenamiento.get("mape", float("nan")),
            })
        rellenar_tabla(self.tabla_modelos, pd.DataFrame(filas), anchos={"Modelo": 520})
        self._elegir_resultado(resultados[0])
        primera = self.tabla_modelos.get_children()[0]
        self.tabla_modelos.selection_set(primera)
        self._estado(f"Modelos creados y evaluados. Mejor modelo: {resultados[0].nombre}.", "ok")
        texto = (
            f"Modelos creados y evaluados correctamente.\n\n{self._texto_separacion()}\n\n"
            f"Mejor modelo: {resultados[0].nombre}\n"
            f"MAPE en test: {numero(resultados[0].metricas_test['mape'])} %"
        )
        fallidos = [r for r in resultados if r.errores]
        if fallidos:
            texto += "\n\nNo se pudieron crear:\n" + "\n".join(f"- {r.nombre}: {r.errores[0]}" for r in fallidos)
            messagebox.showwarning("Modelos creados con avisos", texto)
        else:
            messagebox.showinfo("Modelos creados", texto)
        self._actualizar_pestanas()

    def _al_elegir_modelo(self) -> None:
        seleccion = self.tabla_modelos.selection()
        if not seleccion or not self.resultados:
            return
        indice = self.tabla_modelos.index(seleccion[0])
        resultado = self.resultados[indice]
        if resultado.errores:
            self._escribir_info(f"Este modelo no se pudo crear: {resultado.errores[0]}")
            self._actualizar_grafica_modelo(resultado)
            return
        if resultado is not self.resultado_activo:
            self._elegir_resultado(resultado)
            self._estado(f"Modelo elegido: {resultado.nombre}.", "ok")

    def _elegir_resultado(self, resultado: ResultadoEvaluacion) -> None:
        self.resultado_activo = resultado
        self.paquete_cargado = None
        modelo = resultado.modelo
        hiper = "\n".join(f"  - {k}: {v}" for k, v in modelo.hiperparametros().items())
        m_test, m_train = resultado.metricas_test, resultado.metricas_entrenamiento
        self._escribir_info(
            f"{modelo.descripcion()}\n\n"
            f"Hiperparámetros:\n{hiper}\n\n"
            f"Métricas en test (a {resultado.horizonte} vista): MAPE {numero(m_test['mape'])} % · "
            f"MAE {numero(m_test['mae'], 0)} MW · RMSE {numero(m_test['rmse'], 0)} MW\n"
            f"MAPE en entrenamiento: {numero(m_train.get('mape', float('nan')))} %\n\n"
            f"{interpretar_metricas(m_test)['mensaje']}"
        )
        self._actualizar_grafica_modelo()
        self._actualizar_pestanas()

    def accion_guardar_modelo(self) -> None:
        if self.resultado_activo is None:
            messagebox.showwarning("Aviso", "Primero entrena o reentrena un modelo para poder guardarlo.")
            return
        ruta = filedialog.asksaveasfilename(
            title="Guardar modelo",
            defaultextension=".joblib",
            initialdir="models",
            filetypes=[("Modelo Joblib", "*.joblib"), ("Modelo Pickle", "*.pkl")],
        )
        if not ruta:
            return
        try:
            destino = guardar_modelo(self.resultado_activo, ruta)
        except Exception as exc:
            messagebox.showerror("Error al guardar", str(exc))
            return
        self.ruta_modelo_actual = str(destino)
        self._estado(f"Modelo guardado en {destino}.", "ok")
        messagebox.showinfo("Guardado", f"Modelo guardado en:\n{destino}")

    def accion_cargar_modelo(self) -> None:
        ruta = filedialog.askopenfilename(
            title="Cargar modelo guardado",
            initialdir="models",
            filetypes=[("Modelo Joblib", "*.joblib"), ("Modelo Pickle", "*.pkl"), ("Todos los archivos", "*.*")],
        )
        if not ruta:
            return
        try:
            paquete = cargar_modelo(ruta)
        except Exception as exc:
            messagebox.showerror("Error al cargar el modelo", f"{exc}\n\nElige otro archivo.")
            self._estado(f"No se pudo cargar el modelo: {exc}", "error")
            return

        self.paquete_cargado = paquete
        self.resultado_activo = None
        self.ruta_modelo_actual = ruta
        self.tabla_modelos.selection_remove(*self.tabla_modelos.selection())
        self._escribir_info(f"Archivo: {Path(ruta).name}\n\n{describir_modelo(paquete)}")
        self._actualizar_grafica_modelo()
        self._estado("Modelo recuperado correctamente.", "ok")
        self._actualizar_pestanas()

    # Ventanas de información del modelo (historia #3)

    def _mostrar_info(self, titulo: str, componer: Callable[[dict[str, Any]], str]) -> None:
        fuente = self.resultado_activo if self.resultado_activo is not None else self.paquete_cargado
        if fuente is None:
            messagebox.showwarning("Sin modelo", SIN_MODELO)
            self._estado(SIN_MODELO, "error")
            return
        messagebox.showinfo(titulo, componer(informacion_modelo(fuente)))

    def accion_info_descripcion(self) -> None:
        self._mostrar_info("Descripción del modelo", texto_descripcion)

    def accion_info_metodo(self) -> None:
        self._mostrar_info("Método e hiperparámetros", texto_metodo)

    def accion_info_metrica(self) -> None:
        self._mostrar_info("Métrica general del modelo", texto_metrica)

    def accion_reentrenar_modelo(self) -> None:
        """Vuelve a entrenar el modelo activo con los datos cargados ahora.

        Se usa la misma configuración (método e hiperparámetros) y se compara
        el error con el que tenía antes. El modelo original no se toca: el
        nuevo queda como modelo activo y se puede guardar.
        """
        modelo = self._modelo_activo()
        if modelo is None:
            messagebox.showwarning("Aviso", "Primero entrena o carga un modelo.")
            return
        if self.serie is None:
            messagebox.showwarning("Aviso", "Primero carga el CSV con los datos nuevos y termina el preprocesado.")
            return
        if self.paquete_cargado is not None:
            anteriores = self.paquete_cargado.get("metricas_test", {})
            periodo_anterior = [str(f) for f in self.paquete_cargado.get("periodo_test", [])]
        else:
            anteriores = self.resultado_activo.metricas_test
            periodo_anterior = [str(f) for f in self.resultado_activo.periodo_test]
        if not self._separar():
            return
        horizonte = self.combo_eval.get().strip() or "1D"
        train, test = self.train, self.test

        def al_terminar(nuevo: ResultadoEvaluacion) -> None:
            self._elegir_resultado(nuevo)
            aviso = comparar_con_anterior(nuevo.metricas_test, anteriores)
            if periodo_anterior != [str(f) for f in nuevo.periodo_test]:
                aviso += " Ojo: el modelo anterior se evaluó con otro periodo de test, así que la comparación es orientativa."
            self.texto_info.config(state=tk.NORMAL)
            self.texto_info.insert(tk.END, f"\n\nReentrenamiento: {aviso}\nSi quieres conservarlo, pulsa 'Guardar modelo'.")
            self.texto_info.config(state=tk.DISABLED)
            self._estado("Modelo reentrenado.", "ok")

        self._en_segundo_plano(
            "Reentrenando con los datos actuales...",
            lambda: evaluar_modelo(copy.deepcopy(modelo), train, test, horizonte=horizonte),
            al_terminar,
        )

    # ------------------------------------------------------------------
    # Pestaña 3: predicción
    # ------------------------------------------------------------------

    def _grafica_prediccion_vacia(self) -> None:
        self.eje_prediccion.clear()
        self.eje_prediccion.set_xlabel("Hora")
        self.eje_prediccion.set_ylabel("Demanda (MW)")
        self.eje_prediccion.grid(True, alpha=0.3)
        self.eje_prediccion.text(
            0.5, 0.5, "Pulsa 'Predecir demanda'", ha="center", va="center",
            transform=self.eje_prediccion.transAxes, color="gray",
        )

    def accion_predecir_demanda(self) -> None:
        if self.serie is None:
            messagebox.showwarning("Aviso", "Primero carga el CSV y termina el preprocesado.")
            return
        modelo = self._modelo_activo()
        if modelo is None:
            messagebox.showwarning("Aviso", "Primero entrena o carga un modelo para predecir.")
            return

        try:
            horizonte = self._leer_tamano(self.combo_horizonte.get() or "1D")
            tabla = pronosticar(modelo, self.serie, horizonte)
        except Exception as exc:
            messagebox.showerror("Error al predecir", str(exc))
            self._estado(f"Error al predecir: {exc}", "error")
            return

        por_hora = tabla[tabla["Hora"].dt.minute == 0].rename(columns={"Demanda_Predicha_MW": "Demanda prevista (MW)"})
        rellenar_tabla(self.tabla_prediccion, por_hora, anchos={"Hora": 150, "Demanda prevista (MW)": 160})
        self.lbl_prediccion.config(
            text=f"Mínimo {numero(tabla['Demanda_Predicha_MW'].min(), 0)} MW · "
            f"Máximo {numero(tabla['Demanda_Predicha_MW'].max(), 0)} MW"
        )

        reciente = self.serie[self.serie.index > self.serie.index.max() - pd.Timedelta(days=2)]
        eje = self.eje_prediccion
        eje.clear()
        eje.plot(reciente.index, reciente.to_numpy(), color="#1f77b4", label="Real (últimos 2 días)")
        eje.plot(tabla["Hora"], tabla["Demanda_Predicha_MW"], color="#2ca02c", label="Prevista")
        eje.axvline(self.serie.index.max(), color="gray", linestyle="--", linewidth=1)
        eje.set_xlabel("Hora")
        eje.set_ylabel("Demanda (MW)")
        eje.grid(True, alpha=0.3)
        eje.legend(loc="upper left")
        self.figura_prediccion.autofmt_xdate()
        estilo_figura(self.figura_prediccion, self.tema == "dark")
        self.lienzo_prediccion.draw()
        self._estado(
            f"Predicción de {len(tabla)} valores, del {tabla['Hora'].iloc[0]:%d/%m/%Y %H:%M} "
            f"al {tabla['Hora'].iloc[-1]:%d/%m/%Y %H:%M}.",
            "ok",
        )

    # ------------------------------------------------------------------
    # Tema
    # ------------------------------------------------------------------

    def accion_cambiar_tema(self) -> None:
        if not self.tema_moderno:
            messagebox.showinfo("Tema", "Para el modo oscuro instala sv-ttk: pip install -r requirements.txt")
            return
        self.tema = "dark" if self.tema == "light" else "light"
        aplicar_tema(self.root, self.tema)
        self.btn_tema.config(text="Modo claro" if self.tema == "dark" else "Modo oscuro")
        oscuro = self.tema == "dark"
        fondo, texto = ("#1c1c1c", "#fafafa") if oscuro else ("#ffffff", "#1c1c1c")
        self.texto_info.config(background=fondo, foreground=texto, insertbackground=texto)
        for figura, lienzo in (
            (self.figura_modelo, self.lienzo_modelo),
            (self.figura_prediccion, self.lienzo_prediccion),
            (self.panel_visualizador.figura, self.panel_visualizador.lienzo),
        ):
            estilo_figura(figura, oscuro)
            lienzo.draw()


def ejecutar_gui() -> None:
    root = tk.Tk()
    VentanaPrediccionDemanda(root)
    root.mainloop()


if __name__ == "__main__":
    ejecutar_gui()
