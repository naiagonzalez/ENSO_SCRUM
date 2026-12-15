"""Pestaña "5. Optimizador" de la interfaz (historia #5).

Tareas de la historia que están aquí (la lógica está en `optimizacion.py`):
    - #47 Añadir el optimizador a la interfaz: la pestaña solo se activa
      cuando hay un modelo disponible, creado o cargado. Tiene los campos
      para los tamaños de las ventanas y un botón que hace todo seguido:
      cargar el CSV actualizado, preprocesarlo con lo que ya existe,
      separarlo en incrementos y optimizar el modelo elegido. Al separar
      muestra el número de incrementos, las filas de cada conjunto y un
      mensaje de confirmación.
    - #48 Mostrar y guardar el modelo optimizado: botones para ver la
      descripción, el método con los hiperparámetros optimizados y la
      métrica general (con las mismas ventanas que la pestaña Modelos), y
      para guardar el modelo en un archivo que se puede volver a cargar desde
      la pestaña Modelos.

El trabajo pesado se hace en otro hilo, con una barra de progreso, para que
la ventana no se congele.
"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

import pandas as pd

from src import optimizacion as opt
from src.info_modelo import informacion_modelo, texto_descripcion, texto_metodo, texto_metrica
from src.prediccion import guardar_modelo

SIN_MODELO = "Todavía no hay ningún modelo. Entrena o carga uno en la pestaña Modelos para optimizarlo."
SIN_OPTIMIZAR = "Todavía no has optimizado ningún modelo. Pulsa 'Optimizar con un CSV actualizado'."
BUSQUEDAS = {texto: clave for clave, texto in opt.METODOS_BUSQUEDA.items()}


ANCHOS_TABLA = {
    "Incremento": 80, "Entrenamiento (filas)": 140, "Validación (filas)": 120, "Test (filas)": 90,
    "Periodo de test": 175, "MAPE validación": 110, "MAE validación": 110, "RMSE validación": 110,
    "MAPE test (%)": 100, "MAE test (MW)": 100, "RMSE test (MW)": 110,
}


def _rellenar(tabla: ttk.Treeview, datos: pd.DataFrame) -> None:
    from src.gui import rellenar_tabla

    rellenar_tabla(tabla, datos, anchos=ANCHOS_TABLA)


class PanelOptimizador:
    """Panel del optimizador, dentro de un contenedor de tkinter.

    `obtener_modelo` y `obtener_descripcion` devuelven el modelo activo de la
    pestaña Modelos (o None) y su descripción. `obtener_preprocesado` devuelve
    las opciones de la pestaña Datos (columnas y tratamiento de los valores
    inexistentes), para preprocesar el CSV actualizado igual que el original.
    `obtener_horizonte` devuelve el horizonte de evaluación ("1D", "7D").
    """

    def __init__(
        self,
        contenedor: tk.Misc,
        obtener_modelo: Callable[[], Any] = lambda: None,
        obtener_descripcion: Callable[[], str] = lambda: "",
        obtener_preprocesado: Callable[[], dict[str, Any]] = lambda: {},
        obtener_horizonte: Callable[[], str] = lambda: "1D",
        avisar: Callable[[str, str], None] | None = None,
    ) -> None:
        self.contenedor = contenedor
        self.obtener_modelo = obtener_modelo
        self.obtener_descripcion = obtener_descripcion
        self.obtener_preprocesado = obtener_preprocesado
        self.obtener_horizonte = obtener_horizonte
        self.avisar = avisar
        self.incrementos: list[opt.Incremento] = []
        self.optimizacion: opt.ResultadoOptimizacion | None = None
        self.trabajando = False
        self._cola: queue.Queue = queue.Queue()
        self._construir()
        self.actualizar_modelo()

    # ------------------------------------------------------------------
    # Construcción
    # ------------------------------------------------------------------

    def _construir(self) -> None:
        superior = ttk.Frame(self.contenedor)
        superior.pack(fill=tk.X)

        marco_modelo = ttk.LabelFrame(superior, text="1. Modelo a optimizar", padding=8)
        marco_modelo.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        self.lbl_modelo = ttk.Label(marco_modelo, text="", wraplength=330, justify=tk.LEFT)
        self.lbl_modelo.pack(anchor=tk.W)
        ttk.Label(
            marco_modelo, text="Es el modelo elegido en la pestaña Modelos, entrenado o cargado.",
            foreground="gray", wraplength=330,
        ).pack(anchor=tk.W, pady=(6, 0))

        marco_ventanas = ttk.LabelFrame(superior, text="2. Ventanas incrementales", padding=8)
        marco_ventanas.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        self.entradas: dict[str, ttk.Entry] = {}
        for fila, (clave, texto) in enumerate((
            ("entrenamiento", "Entrenamiento inicial:"),
            ("validacion", "Validación:"),
            ("test", "Test:"),
            ("avance", "Avance del entrenamiento:"),
        )):
            ttk.Label(marco_ventanas, text=texto).grid(row=fila, column=0, sticky=tk.W, pady=2)
            entrada = ttk.Entry(marco_ventanas, width=8)
            entrada.insert(0, opt.VENTANAS_POR_DEFECTO[clave])
            entrada.grid(row=fila, column=1, sticky=tk.W, padx=(6, 0), pady=2)
            self.entradas[clave] = entrada
        ttk.Label(
            marco_ventanas, text="Duración (30D, 12h) o número de pasos.", foreground="gray"
        ).grid(row=4, column=0, columnspan=2, sticky=tk.W, pady=(4, 0))

        marco_busqueda = ttk.LabelFrame(superior, text="3. Optimización", padding=8)
        marco_busqueda.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(marco_busqueda, text="Búsqueda:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.combo_busqueda = ttk.Combobox(marco_busqueda, values=list(BUSQUEDAS), state="readonly", width=32)
        self.combo_busqueda.set(opt.METODOS_BUSQUEDA["rejilla"])
        self.combo_busqueda.grid(row=0, column=1, columnspan=3, sticky=tk.W, padx=(6, 0), pady=2)
        ttk.Label(marco_busqueda, text="Métrica:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.combo_metrica = ttk.Combobox(marco_busqueda, values=list(opt.METRICAS), state="readonly", width=7)
        self.combo_metrica.set("mape")
        self.combo_metrica.grid(row=1, column=1, sticky=tk.W, padx=(6, 0), pady=2)
        ttk.Label(marco_busqueda, text="Configuraciones (aleatoria):").grid(row=1, column=2, sticky=tk.W, padx=(12, 0))
        self.entrada_aleatorios = ttk.Entry(marco_busqueda, width=5)
        self.entrada_aleatorios.insert(0, str(opt.N_ALEATORIOS))
        self.entrada_aleatorios.grid(row=1, column=3, sticky=tk.W, padx=(6, 0))
        self.btn_optimizar = ttk.Button(
            marco_busqueda, text="Optimizar con un CSV actualizado", command=self.accion_optimizar
        )
        self.btn_optimizar.grid(row=2, column=0, columnspan=4, sticky=tk.EW, pady=(8, 0))
        self.barra_progreso = ttk.Progressbar(marco_busqueda, mode="determinate", maximum=100)
        self.barra_progreso.grid(row=3, column=0, columnspan=4, sticky=tk.EW, pady=(6, 0))
        self.lbl_progreso = ttk.Label(marco_busqueda, text="", foreground="gray", wraplength=420)
        self.lbl_progreso.grid(row=4, column=0, columnspan=4, sticky=tk.W)

        marco_incrementos = ttk.LabelFrame(self.contenedor, text="Separación en incrementos", padding=8)
        marco_incrementos.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        self.lbl_separacion = ttk.Label(
            marco_incrementos, text="Todavía no se han separado los datos.", wraplength=1000, justify=tk.LEFT
        )
        self.lbl_separacion.pack(anchor=tk.W, pady=(0, 6))
        marco_tabla = ttk.Frame(marco_incrementos)
        marco_tabla.pack(fill=tk.BOTH, expand=True)
        self.tabla_incrementos = ttk.Treeview(marco_tabla, height=7, show="headings")
        barra = ttk.Scrollbar(marco_tabla, orient=tk.VERTICAL, command=self.tabla_incrementos.yview)
        self.tabla_incrementos.configure(yscrollcommand=barra.set)
        self.tabla_incrementos.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        barra.pack(side=tk.RIGHT, fill=tk.Y)

        marco_resultado = ttk.LabelFrame(self.contenedor, text="Modelo optimizado", padding=8)
        marco_resultado.pack(fill=tk.X, pady=(10, 0))
        self.lbl_resultado = ttk.Label(marco_resultado, text=SIN_OPTIMIZAR, wraplength=700, justify=tk.LEFT)
        self.lbl_resultado.pack(side=tk.LEFT, fill=tk.X, expand=True, anchor=tk.NW)
        botones = ttk.Frame(marco_resultado)
        botones.pack(side=tk.RIGHT)
        self.botones_resultado: list[ttk.Button] = []
        for texto, accion in (
            ("Descripción", self.accion_info_descripcion),
            ("Método e hiperparámetros optimizados", self.accion_info_metodo),
            ("Métrica general", self.accion_info_metrica),
            ("Guardar modelo optimizado", self.accion_guardar),
        ):
            boton = ttk.Button(botones, text=texto, command=accion)
            boton.pack(fill=tk.X, pady=2)
            boton.state(["disabled"])
            self.botones_resultado.append(boton)

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------

    def _estado(self, texto: str, tipo: str = "info") -> None:
        if self.avisar is not None:
            self.avisar(texto, tipo)

    def _error(self, titulo: str, texto: str) -> None:
        self._estado(texto, "error")
        messagebox.showerror(titulo, texto)

    def actualizar_modelo(self) -> None:
        """Refresca el modelo que se va a optimizar (por ejemplo, al volver a la pestaña)."""
        if self.obtener_modelo() is None:
            self.lbl_modelo.config(text=SIN_MODELO)
        else:
            self.lbl_modelo.config(text=self.obtener_descripcion())

    def leer_ventanas(self) -> dict[str, str]:
        return {clave: entrada.get().strip() for clave, entrada in self.entradas.items()}

    def _leer_aleatorios(self) -> int:
        texto = self.entrada_aleatorios.get().strip()
        if not texto.isdigit() or int(texto) < 1:
            raise ValueError(
                f"El número de configuraciones de la búsqueda aleatoria tiene que ser un entero mayor que 0 "
                f"y has escrito '{texto}'."
            )
        return int(texto)

    def _bloquear(self, bloquear: bool) -> None:
        self.trabajando = bloquear
        self.btn_optimizar.state(["disabled"] if bloquear else ["!disabled"])
        if bloquear:
            for boton in self.botones_resultado:
                boton.state(["disabled"])

    # ------------------------------------------------------------------
    # Tarea #47: optimizar
    # ------------------------------------------------------------------

    def accion_optimizar(self) -> None:
        """Pide el CSV actualizado y lanza todo el proceso en segundo plano."""
        if self.trabajando:
            return
        modelo = self.obtener_modelo()
        if modelo is None:
            messagebox.showwarning("Sin modelo", SIN_MODELO)
            self._estado(SIN_MODELO, "error")
            return
        try:
            ventanas = self.leer_ventanas()
            metodo = BUSQUEDAS[self.combo_busqueda.get()]
            n_aleatorios = self._leer_aleatorios() if metodo == "aleatoria" else opt.N_ALEATORIOS
            preprocesado = dict(self.obtener_preprocesado())
        except ValueError as exc:
            self._error("Opciones no válidas", str(exc))
            return
        ruta = filedialog.askopenfilename(
            title="CSV con los datos de demanda actualizados",
            initialdir="data",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if not ruta:
            return
        self.lanzar(
            modelo, ruta, ventanas, metodo, self.combo_metrica.get() or "mape", n_aleatorios, preprocesado
        )

    def lanzar(
        self,
        modelo: Any,
        ruta: str | Path,
        ventanas: dict[str, str],
        metodo: str = "rejilla",
        metrica: str = "mape",
        n_aleatorios: int = opt.N_ALEATORIOS,
        preprocesado: dict[str, Any] | None = None,
    ) -> None:
        """Carga, preprocesa, separa y optimiza en otro hilo."""
        preprocesado = dict(self.obtener_preprocesado() if preprocesado is None else preprocesado)
        # La variable observada es la del modelo: se optimiza con la misma columna.
        if getattr(modelo, "variable", ""):
            preprocesado["col_objetivo"] = modelo.variable
        horizonte = self.obtener_horizonte() or "1D"

        self.optimizacion = None
        self.incrementos = []
        self.tabla_incrementos.delete(*self.tabla_incrementos.get_children())
        self.lbl_separacion.config(text="Cargando y preprocesando el CSV...", foreground="")
        self.lbl_resultado.config(text=SIN_OPTIMIZAR)
        self.barra_progreso.config(value=0)
        self._bloquear(True)
        self._estado(f"Optimizando con {Path(ruta).name}...")

        def trabajo() -> None:
            try:
                serie, informe = opt.preparar_dataset(ruta, **preprocesado)
                incrementos = opt.separar_incremental(
                    serie, ventanas["entrenamiento"], ventanas["validacion"], ventanas["test"], ventanas["avance"]
                )
                self._cola.put(("separacion", (incrementos, informe, Path(ruta).name)))
                resultado = opt.optimizar_modelo(
                    modelo, incrementos, metodo, metrica, horizonte, n_aleatorios,
                    progreso=lambda h, t, texto: self._cola.put(("progreso", (h, t, texto))),
                )
                self._cola.put(("ok", resultado))
            except Exception as exc:  # se muestra al usuario en el hilo de la interfaz
                self._cola.put(("error", exc))

        threading.Thread(target=trabajo, daemon=True).start()
        self.contenedor.after(100, self._esperar)

    def _esperar(self) -> None:
        try:
            while True:
                tipo, valor = self._cola.get_nowait()
                if tipo == "separacion":
                    self._mostrar_separacion(*valor)
                elif tipo == "progreso":
                    hechos, total, texto = valor
                    self.barra_progreso.config(value=100 * hechos / max(total, 1))
                    self.lbl_progreso.config(text=texto)
                else:
                    self._terminar(tipo, valor)
                    return
        except queue.Empty:
            self.contenedor.after(100, self._esperar)

    def _mostrar_separacion(self, incrementos: list[opt.Incremento], informe, nombre: str) -> None:
        """Número de incrementos, filas de cada conjunto y confirmación (criterios de #5)."""
        self.incrementos = incrementos
        _rellenar(self.tabla_incrementos, opt.tabla_incrementos(incrementos))
        texto = opt.texto_separacion(incrementos)
        self.lbl_separacion.config(
            text=f"{nombre}: {informe.filas_finales} filas preprocesadas "
            f"({informe.inexistentes_totales} valores inexistentes tratados con '{informe.metodo_inexistentes}').\n"
            f"{texto}",
            foreground="#1a7f37",
        )
        self._estado(
            f"Separación realizada correctamente ({len(incrementos)} incrementos). Optimizando el modelo...", "ok"
        )

    def _terminar(self, tipo: str, valor: Any) -> None:
        self._bloquear(False)
        if tipo == "error":
            self.barra_progreso.config(value=0)
            self.lbl_progreso.config(text="")
            if not self.incrementos:
                self.lbl_separacion.config(text=f"No se ha podido separar: {valor}", foreground="#c62828")
            self._error("Error en la optimización", f"{valor}\n\nSe cancela el proceso.")
            return
        self.optimizacion = valor
        _rellenar(self.tabla_incrementos, valor.por_incremento)
        self.lbl_resultado.config(text=opt.resumen_optimizacion(valor))
        for boton in self.botones_resultado:
            boton.state(["!disabled"])
        self._estado("Optimización terminada. Puedes ver la información del modelo o guardarlo.", "ok")
        messagebox.showinfo("Optimización terminada", opt.resumen_optimizacion(valor))

    # ------------------------------------------------------------------
    # Tarea #48: ver y guardar el modelo optimizado
    # ------------------------------------------------------------------

    def _mostrar_info(self, titulo: str, componer: Callable[[dict[str, Any]], str]) -> None:
        if self.optimizacion is None:
            messagebox.showwarning("Sin modelo optimizado", SIN_OPTIMIZAR)
            return
        messagebox.showinfo(titulo, componer(informacion_modelo(self.optimizacion.resultado)))

    def accion_info_descripcion(self) -> None:
        self._mostrar_info("Descripción del modelo optimizado", texto_descripcion)

    def accion_info_metodo(self) -> None:
        self._mostrar_info("Método e hiperparámetros optimizados", texto_metodo)

    def accion_info_metrica(self) -> None:
        self._mostrar_info("Métrica general del modelo optimizado", texto_metrica)

    def accion_guardar(self) -> None:
        if self.optimizacion is None:
            messagebox.showwarning("Sin modelo optimizado", SIN_OPTIMIZAR)
            return
        ruta = filedialog.asksaveasfilename(
            title="Guardar modelo optimizado",
            defaultextension=".joblib",
            initialdir="models",
            initialfile="modelo_optimizado.joblib",
            filetypes=[("Modelo Joblib", "*.joblib"), ("Modelo Pickle", "*.pkl")],
        )
        if not ruta:
            return
        try:
            destino = guardar_modelo(self.optimizacion.resultado, ruta)
        except Exception as exc:
            self._error("Error al guardar", str(exc))
            return
        self._estado(f"Modelo optimizado guardado en {destino}.", "ok")
        messagebox.showinfo(
            "Guardado",
            f"Modelo optimizado guardado en:\n{destino}\n\n"
            "Se puede volver a cargar desde la pestaña Modelos con 'Cargar modelo guardado'.",
        )
