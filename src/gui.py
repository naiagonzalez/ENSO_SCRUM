"""Interfaz gráfica para predecir la demanda eléctrica.

Los botones siguen el orden de uso: cargar el CSV (con vista previa y
purificación), aplicar el tratamiento de los valores inexistentes, separar
en entrenamiento y test, comparar los modelos, guardar, cargar, reentrenar
y predecir. La lógica está
en `purificacion.py` y `prediccion.py`; aquí solo se recogen las opciones del
usuario y se muestran los resultados. El mensaje sobre si el error cumple el
objetivo del cliente sale de `feedback.py`.
"""
from __future__ import annotations

import copy
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import pandas as pd

from src.data_loader import cargar_csv
from src.feedback import comparar_con_anterior, interpretar_metricas
from src.prediccion import (
    ResultadoEvaluacion,
    cargar_modelo,
    crear_y_evaluar_modelos,
    describir_modelo,
    evaluar_modelo,
    guardar_modelo,
    pronosticar,
    separar_train_test,
    tabla_resultados,
)
from src.purificacion import (
    METODOS_INEXISTENTES,
    contar_inexistentes,
    purificar_serie,
    tratar_inexistentes,
    vista_previa,
)


class VentanaPrediccionDemanda:
    """Ventana principal: purificar datos, comparar modelos, guardarlos y predecir."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ENSO_SCRUM - Predicción de Demanda Eléctrica")
        self.root.geometry("980x700")

        self.serie_sin_tratar: pd.Series | None = None
        self.serie: pd.Series | None = None  # serie ya preprocesada
        self.train: pd.Series | None = None
        self.test: pd.Series | None = None
        self.resultados: list[ResultadoEvaluacion] = []
        self.resultado_activo: ResultadoEvaluacion | None = None
        self.paquete_cargado: dict[str, Any] | None = None
        self.ruta_modelo_actual: str | None = None

        self._construir_ui()

    # ------------------------------------------------------------------
    # Construcción de la ventana
    # ------------------------------------------------------------------

    def _construir_ui(self) -> None:
        barra_archivo = ttk.Frame(self.root, padding=(10, 10, 10, 4))
        barra_archivo.pack(fill=tk.X)

        ttk.Button(
            barra_archivo,
            text="1. Cargar CSV",
            command=self.accion_cargar_csv,
        ).pack(side=tk.LEFT)

        self.lbl_csv = ttk.Label(barra_archivo, text="CSV: ninguno cargado")
        self.lbl_csv.pack(side=tk.LEFT, padx=(12, 0))

        panel_prepro = ttk.LabelFrame(self.root, text="Preprocesado de valores inexistentes", padding=10)
        panel_prepro.pack(fill=tk.X, padx=10, pady=(6, 0))

        ttk.Label(panel_prepro, text="Tratamiento:").pack(side=tk.LEFT)
        self.combo_inexistentes = ttk.Combobox(
            panel_prepro, values=list(METODOS_INEXISTENTES), state="readonly", width=11
        )
        self.combo_inexistentes.set("interpolar")
        self.combo_inexistentes.pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(panel_prepro, text="Ventana (pasos, media/mediana):").pack(side=tk.LEFT)
        self.entrada_ventana = ttk.Entry(panel_prepro, width=6)
        self.entrada_ventana.insert(0, "12")
        self.entrada_ventana.pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(panel_prepro, text="Constante:").pack(side=tk.LEFT)
        self.entrada_constante = ttk.Entry(panel_prepro, width=8)
        self.entrada_constante.pack(side=tk.LEFT, padx=(4, 12))

        ttk.Button(
            panel_prepro,
            text="Aplicar preprocesado",
            command=self.accion_aplicar_preprocesado,
        ).pack(side=tk.LEFT)

        panel_config = ttk.LabelFrame(
            self.root, text="Ventanas temporales, métrica y horizonte", padding=10
        )
        panel_config.pack(fill=tk.X, padx=10, pady=6)

        ttk.Label(panel_config, text="Ventana test:").grid(row=0, column=0, sticky=tk.W)
        self.entrada_test = ttk.Entry(panel_config, width=10)
        self.entrada_test.insert(0, "30D")
        self.entrada_test.grid(row=0, column=1, padx=(4, 10))

        ttk.Label(panel_config, text="Ventana train (vacío = todo lo anterior):").grid(
            row=0, column=2, sticky=tk.W
        )
        self.entrada_train = ttk.Entry(panel_config, width=10)
        self.entrada_train.grid(row=0, column=3, padx=(4, 10))

        ttk.Label(panel_config, text="Métrica:").grid(row=0, column=4, sticky=tk.W)
        self.combo_metrica = ttk.Combobox(
            panel_config, values=["mape", "mae", "rmse"], state="readonly", width=8
        )
        self.combo_metrica.set("mape")
        self.combo_metrica.grid(row=0, column=5, padx=(4, 12))


        ttk.Label(panel_config, text="Horizonte de predicción:").grid(
            row=1, column=0, sticky=tk.W, pady=(8, 0)
        )
        self.entrada_horizonte = ttk.Entry(panel_config, width=10)
        self.entrada_horizonte.insert(0, "1D")
        self.entrada_horizonte.grid(row=1, column=1, padx=(4, 10), pady=(8, 0))
        ttk.Label(
            panel_config,
            text="Tamaños como duración (30D, 12h) o número de pasos (288).",
        ).grid(row=1, column=2, columnspan=2, sticky=tk.W, pady=(8, 0))
        ttk.Button(
            panel_config,
            text="2. Separar, entrenar y comparar modelos",
            command=self.accion_entrenar,
        ).grid(row=1, column=4, columnspan=2, sticky=tk.E, pady=(8, 0))

        barra_modelos = ttk.Frame(self.root, padding=(10, 4))
        barra_modelos.pack(fill=tk.X)

        for texto, accion in (
            ("3. Guardar modelo", self.accion_guardar_modelo),
            ("4. Cargar modelo", self.accion_cargar_modelo),
            ("5. Reentrenar modelo", self.accion_reentrenar_modelo),
            ("6. Predecir demanda", self.accion_predecir_demanda),
        ):
            ttk.Button(barra_modelos, text=texto, command=accion).pack(side=tk.LEFT, padx=(0, 6))

        panel_log = ttk.LabelFrame(self.root, text="Salida, métricas y predicciones", padding=10)
        panel_log.pack(fill=tk.BOTH, expand=True, padx=10, pady=(6, 10))

        self.area_texto = tk.Text(panel_log, wrap=tk.NONE, font=("Courier", 11))
        self.area_texto.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------

    def _log(self, texto: str) -> None:
        self.area_texto.insert(tk.END, texto + "\n")
        self.area_texto.see(tk.END)

    def _ocupado(self, mensaje: str) -> None:
        """Avisa de que empieza una tarea larga (entrenar tarda unos segundos)."""
        self._log(mensaje)
        self.root.update_idletasks()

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

    def _modelo_activo(self):
        if self.resultado_activo is not None:
            return self.resultado_activo.modelo
        if self.paquete_cargado is not None:
            return self.paquete_cargado["modelo"]
        return None

    def _mostrar_feedback(self, metricas: dict[str, float]) -> None:
        self._log(interpretar_metricas(metricas)["mensaje"])

    # ------------------------------------------------------------------
    # Acciones de los botones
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
            serie, informe = purificar_serie(datos, metodo_inexistentes=None)
        except Exception as exc:
            messagebox.showerror("Error al cargar el CSV", f"{exc}\n\nRevisa el archivo y vuelve a intentarlo.")
            return

        self.serie_sin_tratar = serie
        self.serie = None
        self.train = self.test = None
        self.resultados = []
        self.resultado_activo = None

        self.lbl_csv.config(text=f"CSV: {Path(ruta).name}")
        self.area_texto.delete("1.0", tk.END)
        self._log(f"--- Archivo cargado: {Path(ruta).name} ---")
        self._log(vista_previa(datos))
        self._log("\n--- Purificación de los datos ---")
        self._log(informe.resumen())

        faltan = contar_inexistentes(serie)
        if faltan == 0:
            self.serie = serie
            self._log("\n[OK] No hay valores inexistentes. Preprocesado completado.")
            messagebox.showinfo("Preprocesado completado", "No hay valores inexistentes: los datos están listos.")
            return
        self._log(
            f"\n[Aviso] Hay {faltan} valores inexistentes. Elige el tratamiento y pulsa "
            "'Aplicar preprocesado'."
        )
        messagebox.showwarning(
            "Valores inexistentes",
            f"Se han detectado {faltan} valores inexistentes.\n\n"
            "Elige qué hacer con ellos y pulsa 'Aplicar preprocesado'.",
        )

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
            self._log("Preprocesado cancelado. Puedes cambiar las opciones y volver a aplicarlo.")
            return

        try:
            ventana = int(self.entrada_ventana.get().strip() or "12")
            constante = None
            if metodo == "constante":
                texto = self.entrada_constante.get().strip().replace(",", ".")
                if not texto:
                    raise ValueError("Has elegido rellenar con una constante: escribe el valor.")
                constante = float(texto)
            serie = tratar_inexistentes(self.serie_sin_tratar, metodo, ventana, constante)
            if serie.dropna().empty:
                raise ValueError("Después del preprocesado no queda ningún dato.")
        except ValueError as exc:
            messagebox.showerror(
                "Error en el preprocesado",
                f"{exc}\n\nCambia las opciones y vuelve a pulsar 'Aplicar preprocesado'.",
            )
            return

        self.serie = serie
        self.train = self.test = None
        self._log(f"\n[OK] Preprocesado completado con '{metodo}'. Valores resultantes: {len(serie)}")
        messagebox.showinfo("Preprocesado completado", f"Preprocesado aplicado correctamente ({metodo}).")

    def accion_entrenar(self) -> None:
        if self.serie is None:
            messagebox.showwarning(
                "Aviso", "Primero carga el CSV y termina el preprocesado de los valores inexistentes."
            )
            return

        try:
            tam_test = self._leer_tamano(self.entrada_test.get())
            texto_train = self.entrada_train.get().strip()
            tam_train = self._leer_tamano(texto_train) if texto_train else None
            metrica = self.combo_metrica.get().strip() or "mape"
            horizonte = self.entrada_horizonte.get().strip() or "1D"
            pd.Timedelta(horizonte)

            try:
                self.train, self.test = separar_train_test(self.serie, tam_test, tam_train)
            except ValueError as exc:
                messagebox.showerror("Error en la separación", f"{exc}\n\nSe cancela la separación.")
                return
            self._log(
                f"\nEntrenamiento: {len(self.train)} filas ({self.train.index.min()} - {self.train.index.max()})"
                f"\nTest: {len(self.test)} filas ({self.test.index.min()} - {self.test.index.max()})"
                "\n[OK] Separación realizada correctamente."
            )
            self._ocupado("Creando y evaluando los modelos, puede tardar unos segundos...")
            self.resultados = crear_y_evaluar_modelos(
                self.train, self.test, horizonte=horizonte, metrica=metrica
            )
        except Exception as exc:
            messagebox.showerror("Error en el entrenamiento", str(exc))
            return

        self.resultado_activo = self.resultados[0]
        self.paquete_cargado = None
        tabla = tabla_resultados(self.resultados).drop(columns="error").round(2)
        self._log(f"\n--- Comparación de modelos (predicción a {self.resultado_activo.horizonte} vista) ---")
        self._log(tabla.to_string(index=False))
        for fallido in (r for r in self.resultados if r.errores):
            self._log(f"No se pudo entrenar {fallido.nombre}: {fallido.errores[0]}")
        self._log(f"\nModelo elegido: {self.resultado_activo.nombre}")
        self._log(f"Hiperparámetros: {self.resultado_activo.modelo.hiperparametros()}")
        self._mostrar_feedback(self.resultado_activo.metricas_test)
        messagebox.showinfo(
            "Modelos creados",
            f"Modelos creados y evaluados correctamente.\n\nMejor modelo: {self.resultado_activo.nombre}\n"
            f"MAPE en test: {self.resultado_activo.metricas_test['mape']:.2f} %",
        )

    def accion_guardar_modelo(self) -> None:
        if self.resultado_activo is None:
            messagebox.showwarning("Aviso", "Primero entrena o reentrena un modelo para poder guardarlo.")
            return

        ruta = filedialog.asksaveasfilename(
            title="Guardar modelo",
            defaultextension=".joblib",
            initialdir="models",
            filetypes=[("Modelo Joblib", "*.joblib")],
        )
        if not ruta:
            return

        try:
            destino = guardar_modelo(self.resultado_activo, ruta)
        except Exception as exc:
            messagebox.showerror("Error al guardar", str(exc))
            return
        self.ruta_modelo_actual = str(destino)
        self._log(f"\nModelo guardado en: {destino}")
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
            messagebox.showerror(
                "Error al cargar el modelo",
                f"{exc}\n\nElige otro archivo con el botón '4. Cargar modelo'.",
            )
            return

        self.paquete_cargado = paquete
        self.resultado_activo = None
        self.ruta_modelo_actual = ruta
        self._log(f"\n--- {Path(ruta).name} ---")
        self._log(describir_modelo(paquete))

    def accion_reentrenar_modelo(self) -> None:
        """Vuelve a entrenar el modelo activo con los datos cargados ahora.

        Se usa la misma configuración (método e hiperparámetros) y se compara
        el error con el que tenía antes. El modelo original no se toca: el
        nuevo se queda como modelo activo y se puede guardar con el botón 3.
        """
        modelo = self._modelo_activo()
        if modelo is None:
            messagebox.showwarning("Aviso", "Primero entrena o carga un modelo.")
            return
        if self.serie is None:
            messagebox.showwarning("Aviso", "Primero carga el CSV con los datos nuevos y termina el preprocesado.")
            return

        if self.paquete_cargado is not None:
            metricas_anteriores = self.paquete_cargado.get("metricas_test", {})
            periodo_anterior = [str(f) for f in self.paquete_cargado.get("periodo_test", [])]
        else:
            metricas_anteriores = self.resultado_activo.metricas_test
            periodo_anterior = [str(f) for f in self.resultado_activo.periodo_test]
        horizonte = self.entrada_horizonte.get().strip() or "1D"

        try:
            tam_test = self._leer_tamano(self.entrada_test.get())
            texto_train = self.entrada_train.get().strip()
            tam_train = self._leer_tamano(texto_train) if texto_train else None
            self.train, self.test = separar_train_test(self.serie, tam_test, tam_train)
            self._ocupado("\nReentrenando con los datos cargados, puede tardar unos segundos...")
            nuevo = evaluar_modelo(copy.deepcopy(modelo), self.train, self.test, horizonte=horizonte)
        except Exception as exc:
            messagebox.showerror("Error al reentrenar", str(exc))
            return

        self.resultado_activo = nuevo
        self.paquete_cargado = None
        self._log(f"Reentrenado: {nuevo.nombre}")
        self._log(
            f"Datos de entrenamiento: {nuevo.periodo_train[0]} - {nuevo.periodo_train[1]} | "
            f"MAPE test: {nuevo.metricas_test['mape']:.2f} %"
        )
        self._log(comparar_con_anterior(nuevo.metricas_test, metricas_anteriores))
        if periodo_anterior != [str(f) for f in nuevo.periodo_test]:
            self._log(
                "Ojo: el modelo anterior se evaluó con otro periodo de test, "
                "así que la comparación es solo orientativa."
            )
        self._mostrar_feedback(nuevo.metricas_test)
        self._log("Si quieres conservarlo, guárdalo con el botón '3. Guardar modelo'.")

    def accion_predecir_demanda(self) -> None:
        if self.serie is None:
            messagebox.showwarning("Aviso", "Primero carga el CSV y termina el preprocesado.")
            return
        modelo = self._modelo_activo()
        if modelo is None:
            messagebox.showwarning("Aviso", "Primero entrena o carga un modelo para predecir.")
            return

        try:
            horizonte = self._leer_tamano(self.entrada_horizonte.get() or "1D")
            tabla = pronosticar(modelo, self.serie, horizonte)
        except Exception as exc:
            messagebox.showerror("Error al predecir", str(exc))
            return

        self._log(
            f"\n--- Predicción de demanda desde {tabla['Hora'].iloc[0]} "
            f"hasta {tabla['Hora'].iloc[-1]} ({len(tabla)} valores) ---"
        )
        # Para que se pueda leer, se muestra un valor por hora.
        por_hora = tabla[tabla["Hora"].dt.minute == 0].copy()
        por_hora["Demanda_Predicha_MW"] = por_hora["Demanda_Predicha_MW"].round(0)
        self._log(por_hora.to_string(index=False))
        self._log(
            f"Mínimo: {tabla['Demanda_Predicha_MW'].min():.0f} MW | "
            f"Máximo: {tabla['Demanda_Predicha_MW'].max():.0f} MW"
        )


def ejecutar_gui() -> None:
    root = tk.Tk()
    VentanaPrediccionDemanda(root)
    root.mainloop()


if __name__ == "__main__":
    ejecutar_gui()
