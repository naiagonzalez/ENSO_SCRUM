from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import pandas as pd

from src.data_loader import (
    cargar_csv,
    contar_valores_inexistentes,
    crear_variables_temporales,
    dividir_ventanas_temporales,
    limpiar_columnas_numericas,
    preparar_fechas,
    separar_x_y,
)
from src.models import seleccionar_mejor_modelo
from src.persistence import (
    cargar_paquete_modelo,
    guardar_paquete_modelo,
    reentrenar_modelo,
)


class VentanaPrediccionDemanda:
    """Interfaz gráfica para preprocesar CSV, evaluar modelos, persistir/reentrenar y predecir demanda."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ENSO_SCRUM - Predicción de Demanda Eléctrica")
        self.root.geometry("900x680")

        self.df_procesado: pd.DataFrame | None = None
        self.df_train: pd.DataFrame | None = None
        self.df_test: pd.DataFrame | None = None
        self.ultimo_resultado: dict[str, Any] | None = None
        self.ruta_modelo_actual: str | None = None

        self._construir_ui()

    def _construir_ui(self) -> None:
        barra_archivo = ttk.Frame(self.root, padding=(10, 10, 10, 4))
        barra_archivo.pack(fill=tk.X)

        self.lbl_csv = ttk.Label(barra_archivo, text="CSV: ninguno cargado")
        self.lbl_csv.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Button(
            barra_archivo,
            text="1. Cargar y preprocesar CSV",
            command=self.accion_cargar_csv,
        ).pack(side=tk.LEFT)

        panel_config = ttk.LabelFrame(
            self.root, text="Ventanas temporales, métrica y horizonte IA", padding=10
        )
        panel_config.pack(fill=tk.X, padx=10, pady=6)

        ttk.Label(panel_config, text="Ventana train:").grid(row=0, column=0, sticky=tk.W)
        self.entrada_train = ttk.Entry(panel_config, width=10)
        self.entrada_train.insert(0, "200")
        self.entrada_train.grid(row=0, column=1, padx=(4, 10))

        ttk.Label(panel_config, text="Ventana test:").grid(row=0, column=2, sticky=tk.W)
        self.entrada_test = ttk.Entry(panel_config, width=10)
        self.entrada_test.insert(0, "50")
        self.entrada_test.grid(row=0, column=3, padx=(4, 10))

        ttk.Label(panel_config, text="Métrica:").grid(row=0, column=4, sticky=tk.W)
        self.combo_metrica = ttk.Combobox(
            panel_config,
            values=["rmse", "mae", "mape"],
            state="readonly",
            width=8,
        )
        self.combo_metrica.set("rmse")
        self.combo_metrica.grid(row=0, column=5, padx=(4, 12))

        ttk.Button(
            panel_config,
            text="2. Entrenar y evaluar",
            command=self.accion_entrenar,
        ).grid(row=0, column=6)

        ttk.Label(panel_config, text="Horizonte futuro (pasos):").grid(
            row=1, column=0, columnspan=2, sticky=tk.W, pady=(8, 0)
        )
        self.entrada_horizonte = ttk.Entry(panel_config, width=10)
        self.entrada_horizonte.insert(0, "24")
        self.entrada_horizonte.grid(row=1, column=2, padx=(4, 10), pady=(8, 0))

        barra_modelos = ttk.Frame(self.root, padding=(10, 4))
        barra_modelos.pack(fill=tk.X)

        ttk.Button(
            barra_modelos,
            text="3. Guardar modelo",
            command=self.accion_guardar_modelo,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            barra_modelos,
            text="4. Cargar modelo",
            command=self.accion_cargar_modelo,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            barra_modelos,
            text="5. Reentrenar modelo",
            command=self.accion_reentrenar_modelo,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            barra_modelos,
            text="6. Predecir demanda (IA)",
            command=self.accion_predecir_demanda,
        ).pack(side=tk.LEFT)

        panel_log = ttk.LabelFrame(self.root, text="Salida, métricas y predicciones", padding=10)
        panel_log.pack(fill=tk.BOTH, expand=True, padx=10, pady=(6, 10))

        self.area_texto = tk.Text(panel_log, wrap=tk.WORD)
        self.area_texto.pack(fill=tk.BOTH, expand=True)

    def _log(self, texto: str) -> None:
        self.area_texto.insert(tk.END, texto + "\n")
        self.area_texto.see(tk.END)

    def _obtener_modelo_activo(self) -> Any | None:
        if self.ultimo_resultado and "modelo_optimizado" in self.ultimo_resultado:
            return self.ultimo_resultado["modelo_optimizado"]
        if self.ruta_modelo_actual:
            paquete = cargar_paquete_modelo(self.ruta_modelo_actual)
            return paquete.get("modelo")
        return None

    def _predecir_horizonte_futuro(
        self,
        modelo: Any,
        df_base: pd.DataFrame,
        pasos: int = 24,
        col_fecha: str = "Hora",
        col_objetivo: str = "Real",
    ) -> pd.DataFrame:
        """Genera predicciones para los próximos 'pasos' registros usando calendario y retardos."""
        if pasos < 1:
            raise ValueError("El horizonte de predicción debe ser al menos de 1 paso.")

        df_hist = df_base.copy()
        df_hist[col_fecha] = pd.to_datetime(df_hist[col_fecha])
        df_hist = df_hist.sort_values(col_fecha).reset_index(drop=True)

        if len(df_hist) >= 2:
            delta = df_hist[col_fecha].iloc[-1] - df_hist[col_fecha].iloc[-2]
            if delta <= pd.Timedelta(0):
                delta = pd.Timedelta(hours=1)
        else:
            delta = pd.Timedelta(hours=1)

        excluir = {col_fecha, col_objetivo, "Prevista", "Programada"}
        cols_x = [
            c
            for c in df_hist.columns
            if c not in excluir and pd.api.types.is_numeric_dtype(df_hist[c])
        ]
        if not cols_x:
            raise ValueError("No hay columnas numéricas de entrada disponibles para predecir.")

        serie_real = list(
            pd.to_numeric(df_hist[col_objetivo], errors="coerce").dropna().astype(float)
        )
        if not serie_real:
            raise ValueError("No hay valores históricos válidos en la columna objetivo.")

        # Referencia estable de retardos desde el tramo histórico reciente
        ultimo_real = serie_real[-1]
        lag_24_base = serie_real[-24] if len(serie_real) >= 24 else ultimo_real
        ventana_24 = serie_real[-24:] if len(serie_real) >= 24 else serie_real
        rolling_24_base = float(sum(ventana_24) / len(ventana_24))

        ultima_fecha = df_hist[col_fecha].iloc[-1]
        filas_pred: list[dict[str, Any]] = []

        for paso in range(1, pasos + 1):
            fecha_sig = ultima_fecha + delta * paso
            # Mezcla suave entre el último valor real y la referencia reciente para evitar deriva lineal
            factor_suave = 0.25
            lag_1 = (1.0 - factor_suave) * ultimo_real + factor_suave * rolling_24_base

            candidata: dict[str, Any] = {
                col_fecha: fecha_sig,
                "hora_dia": fecha_sig.hour,
                "dia_semana": fecha_sig.dayofweek,
                "dia_mes": fecha_sig.day,
                "mes": fecha_sig.month,
                "lag_1": lag_1,
                "lag_24": lag_24_base,
                "rolling_mean_24": rolling_24_base,
            }

            for c in cols_x:
                if c not in candidata:
                    ultimo_val = pd.to_numeric(df_hist[c], errors="coerce").dropna()
                    candidata[c] = float(ultimo_val.iloc[-1]) if not ultimo_val.empty else 0.0

            x_fila = pd.DataFrame([[candidata[c] for c in cols_x]], columns=cols_x)
            pred_val = float(modelo.predict(x_fila)[0])
            filas_pred.append({col_fecha: fecha_sig, "Demanda_Predicha_MW": pred_val})

        return pd.DataFrame(filas_pred)

    def accion_cargar_csv(self) -> None:
        ruta = filedialog.askopenfilename(
            title="Seleccionar archivo CSV",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if not ruta:
            return

        try:
            df = cargar_csv(ruta)
            df = preparar_fechas(df, col_fecha="Hora")
            nulos_previos = contar_valores_inexistentes(df, columnas=["Real"]).get("Real", 0)
            df_limpio = limpiar_columnas_numericas(
                df,
                columnas=["Real"],
                metodo_nulos="eliminar",
                col_fecha="Hora",
            )
            self.df_procesado = crear_variables_temporales(
                df_limpio,
                col_fecha="Hora",
                col_objetivo="Real",
            )
            self.df_train = None
            self.df_test = None
            self.ultimo_resultado = None

            self.lbl_csv.config(text=f"CSV: {Path(ruta).name}")
            self.area_texto.delete("1.0", tk.END)
            self._log(
                f"Cargado '{Path(ruta).name}' | Nulos detectados en 'Real': {nulos_previos} "
                f"| Filas finales disponibles: {len(self.df_procesado)}"
            )
            self._log(self.df_procesado[["Hora", "Real", "lag_1", "lag_24"]].head(5).to_string())
        except Exception as exc:
            messagebox.showerror("Error al cargar CSV", str(exc))

    def accion_entrenar(self) -> None:
        if self.df_procesado is None:
            messagebox.showwarning("Aviso", "Primero carga y preprocesa un archivo CSV.")
            return

        try:
            tam_train = int(self.entrada_train.get().strip())
            tam_test = int(self.entrada_test.get().strip())
            metrica = self.combo_metrica.get().strip() or "rmse"

            self.df_train, self.df_test = dividir_ventanas_temporales(
                self.df_procesado,
                tam_train=tam_train,
                tam_test=tam_test,
                col_fecha="Hora",
            )
            x_train, y_train = separar_x_y(
                self.df_train,
                col_objetivo="Real",
                excluir_cols=("Hora", "Prevista", "Programada"),
            )
            x_test, y_test = separar_x_y(
                self.df_test,
                col_objetivo="Real",
                excluir_cols=("Hora", "Prevista", "Programada"),
            )

            resultado = seleccionar_mejor_modelo(
                x_train=x_train,
                y_train=y_train,
                x_val=x_test,
                y_val=y_test,
                metrica_principal=metrica,
            )
            self.ultimo_resultado = resultado

            self._log(
                f"\n--- Evaluación (train={len(self.df_train)}, test={len(self.df_test)}, "
                f"métrica={metrica}) ---"
            )
            for item in resultado["resultados"]:
                self._log(
                    f"  • {item['modelo']}: general={item['metrica_general']:.4f} | "
                    f"MAE={item['mae']:.4f} | RMSE={item['rmse']:.4f} | MAPE={item['mape']:.2f}%"
                )
            self._log(
                f"Modelo optimizado: {resultado['nombre_mejor_modelo']} "
                f"({metrica}={resultado['metrica_general']:.4f})"
            )
        except Exception as exc:
            messagebox.showerror("Error en entrenamiento", str(exc))

    def accion_guardar_modelo(self) -> None:
        if not self.ultimo_resultado:
            messagebox.showwarning("Aviso", "Primero entrena un modelo para poder guardarlo.")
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
            destino = guardar_paquete_modelo(
                modelo=self.ultimo_resultado["modelo_optimizado"],
                ruta_archivo=ruta,
                metrica_general=self.ultimo_resultado["metrica_general"],
                metricas=self.ultimo_resultado["metricas"],
                nombre_modelo=self.ultimo_resultado["nombre_mejor_modelo"],
            )
            self.ruta_modelo_actual = str(destino)
            self._log(f"\nModelo guardado en: {destino}")
            messagebox.showinfo("Guardado", f"Modelo guardado en:\n{destino}")
        except Exception as exc:
            messagebox.showerror("Error al guardar", str(exc))

    def accion_cargar_modelo(self) -> None:
        ruta = filedialog.askopenfilename(
            title="Cargar modelo guardado",
            initialdir="models",
            filetypes=[("Modelo Joblib", "*.joblib")],
        )
        if not ruta:
            return

        try:
            paquete = cargar_paquete_modelo(ruta)
            self.ruta_modelo_actual = ruta
            self._log(
                f"\nModelo cargado ({Path(ruta).name}): {paquete.get('nombre_modelo')} | "
                f"métrica general={paquete.get('metrica_general')}"
            )
        except Exception as exc:
            messagebox.showerror("Error al cargar modelo", str(exc))

    def accion_reentrenar_modelo(self) -> None:
        if not self.ruta_modelo_actual:
            messagebox.showwarning("Aviso", "Primero carga o guarda un archivo de modelo (.joblib).")
            return
        if self.df_train is None or self.df_test is None:
            messagebox.showwarning("Aviso", "Primero carga un CSV y ejecuta el entrenamiento/separación.")
            return

        try:
            x_train, y_train = separar_x_y(
                self.df_train,
                col_objetivo="Real",
                excluir_cols=("Hora", "Prevista", "Programada"),
            )
            x_test, y_test = separar_x_y(
                self.df_test,
                col_objetivo="Real",
                excluir_cols=("Hora", "Prevista", "Programada"),
            )
            metrica = self.combo_metrica.get().strip() or "rmse"

            res = reentrenar_modelo(
                ruta_modelo_entrada=self.ruta_modelo_actual,
                x_nuevo_train=x_train,
                y_nuevo_train=y_train,
                x_val=x_test,
                y_val=y_test,
                metrica_principal=metrica,
            )
            self._log(
                f"\nReentrenamiento completado -> seleccionado: {res['seleccionado']} | "
                f"métrica general: {res['metrica_general']:.4f} | guardado en: {res['ruta_guardado']}"
            )
            messagebox.showinfo(
                "Reentrenamiento",
                f"Modelo seleccionado: {res['seleccionado']}\n"
                f"Métrica general: {res['metrica_general']:.4f}",
            )
        except Exception as exc:
            messagebox.showerror("Error al reentrenar", str(exc))

    def accion_predecir_demanda(self) -> None:
        if self.df_procesado is None:
            messagebox.showwarning("Aviso", "Primero carga y preprocesa un archivo CSV.")
            return

        try:
            modelo_activo = self._obtener_modelo_activo()
            if modelo_activo is None:
                messagebox.showwarning("Aviso", "Primero entrena o carga un modelo para predecir.")
                return

            pasos = int(self.entrada_horizonte.get().strip())
            df_pred = self._predecir_horizonte_futuro(
                modelo=modelo_activo,
                df_base=self.df_procesado,
                pasos=pasos,
            )
            self._log(f"\n--- Predicción de demanda eléctrica ({pasos} pasos futuros) ---")
            self._log(df_pred.to_string(index=False))
        except Exception as exc:
            messagebox.showerror("Error al predecir", str(exc))


def ejecutar_gui() -> None:
    root = tk.Tk()
    VentanaPrediccionDemanda(root)
    root.mainloop()


if __name__ == "__main__":
    ejecutar_gui()