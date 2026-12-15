"""Pruebas de la ventana principal (src/gui.py) que abren tkinter de verdad.

Cubren la historia #3: la selección de columnas de entrada y salida y la
zona de la gráfica (tarea #30), la gráfica del modelo (#34), las ventanas de
información (#35) y los errores (#36). Se saltan si no hay pantalla.
"""
import pytest

from tests.test_datos_demanda import escribir_csv

gui = pytest.importorskip("src.gui")


@pytest.fixture
def ventana(raiz_tk, dialogos):
    return gui.VentanaPrediccionDemanda(raiz_tk)


def cargar(ventana, dialogos, ruta):
    dialogos.archivos.append(str(ruta))
    ventana.accion_cargar_csv()


def test_al_cargar_se_proponen_hora_y_real(ventana, dialogos, tmp_path):
    cargar(ventana, dialogos, escribir_csv(tmp_path / "demanda.csv"))
    assert ventana.combo_entrada.get() == "Hora"
    assert ventana.combo_salida.get() == "Real"
    assert list(ventana.combo_salida.cget("values")) == ["Real", "Prevista", "Programada"]
    assert ventana.serie.name == "Real"


def test_cambiar_la_salida_vuelve_a_preparar_los_datos(ventana, dialogos, tmp_path):
    cargar(ventana, dialogos, escribir_csv(tmp_path / "demanda.csv"))
    ventana.resultados = ["modelo viejo"]
    ventana.combo_salida.set("Programada")
    ventana.accion_cambiar_columnas()
    assert ventana.serie.name == "Programada"
    assert ventana.resultados == []
    assert "salida 'Programada'" in ventana.lbl_estado.cget("text")


def test_csv_sin_columna_de_fechas(ventana, dialogos, tmp_path):
    ruta = tmp_path / "sin_fechas.csv"
    ruta.write_text("Real,Programada\n1,2\n3,4\n")
    cargar(ventana, dialogos, ruta)
    tipo, titulo, texto = dialogos.mensajes[-1]
    assert (tipo, titulo) == ("showerror", "Error al cargar el CSV")
    assert "ninguna columna con fechas" in texto
    assert ventana.datos is None


def test_la_grafica_del_modelo_empieza_vacia(ventana):
    textos = [t.get_text() for t in ventana.eje_modelo.texts]
    assert gui.TEXTO_GRAFICA_MODELO_VACIA in textos


# --------------------------------------------------------------------------
# Historia #3, tareas #34 a #36: gráfica, ventanas de información y errores
# --------------------------------------------------------------------------

def entrenar(ventana, raiz_tk, dialogos, ruta, test="2D"):
    cargar(ventana, dialogos, ruta)
    ventana.entrada_test.delete(0, "end")
    ventana.entrada_test.insert(0, test)
    ventana.accion_entrenar()
    import time

    limite = time.monotonic() + 60
    while ventana.trabajando and time.monotonic() < limite:
        raiz_tk.update()
        time.sleep(0.01)
    raiz_tk.update()
    assert not ventana.trabajando


@pytest.mark.parametrize(
    "accion", ["accion_info_descripcion", "accion_info_metodo", "accion_info_metrica"]
)
def test_ventanas_de_informacion_sin_modelo(ventana, dialogos, accion):
    getattr(ventana, accion)()
    assert dialogos.mensajes[-1] == ("showwarning", "Sin modelo", gui.SIN_MODELO)


def test_tras_entrenar_se_ve_la_grafica_y_la_informacion(ventana, raiz_tk, dialogos, tmp_path):
    entrenar(ventana, raiz_tk, dialogos, escribir_csv(tmp_path / "demanda.csv"))
    assert dialogos.mensajes[-1][:2] == ("showinfo", "Modelos creados")
    assert "Separación realizada correctamente. Entrenamiento: 768 filas" in dialogos.mensajes[-1][2]
    assert "Test: 192 filas" in dialogos.mensajes[-1][2]
    assert len(ventana.eje_modelo.lines) == 1 and len(ventana.eje_modelo.collections) == 1

    ventana.accion_info_descripcion()
    ventana.accion_info_metodo()
    ventana.accion_info_metrica()
    titulos = [m[1] for m in dialogos.mensajes[-3:]]
    assert titulos == ["Descripción del modelo", "Método e hiperparámetros", "Métrica general del modelo"]
    assert "Paso temporal: 15 minutos" in dialogos.mensajes[-3][2]
    assert "Hiperparámetros:" in dialogos.mensajes[-2][2]
    assert dialogos.mensajes[-1][2].startswith("Métrica general (MAPE en test")


def test_cambiar_el_periodo_de_la_grafica(ventana, raiz_tk, dialogos, tmp_path):
    entrenar(ventana, raiz_tk, dialogos, escribir_csv(tmp_path / "demanda.csv"))
    ventana.combo_periodo_modelo.set("Último día")
    ventana._actualizar_grafica_modelo()
    assert len(ventana.eje_modelo.collections[0].get_offsets()) == 96
    ventana.combo_periodo_modelo.set("Todo el test")
    ventana._actualizar_grafica_modelo()
    assert len(ventana.eje_modelo.collections[0].get_offsets()) == 2 * 96


def test_modelos_que_no_se_pudieron_crear(ventana, raiz_tk, dialogos, tmp_path):
    entrenar(ventana, raiz_tk, dialogos, escribir_csv(tmp_path / "corto.csv", dias=6))
    tipo, titulo, texto = dialogos.mensajes[-1]
    assert (tipo, titulo) == ("showwarning", "Modelos creados con avisos")
    assert "No se pudieron crear:" in texto and "Hacen falta más datos" in texto

    fallido = next(i for i, r in enumerate(ventana.resultados) if r.errores)
    fila = ventana.tabla_modelos.get_children()[fallido]
    ventana.tabla_modelos.selection_set(fila)
    ventana._al_elegir_modelo()
    assert any(t.get_text().startswith("Este modelo no se pudo crear") for t in ventana.eje_modelo.texts)


def test_modelo_cargado_de_un_archivo(ventana, raiz_tk, dialogos, tmp_path):
    from src.prediccion import guardar_modelo

    entrenar(ventana, raiz_tk, dialogos, escribir_csv(tmp_path / "demanda.csv"))
    ruta = guardar_modelo(ventana.resultado_activo, tmp_path / "modelo.pkl")
    dialogos.archivos.append(str(ruta))
    ventana.accion_cargar_modelo()
    assert gui.grafica_modelo.TEXTO_MODELO_CARGADO in [t.get_text() for t in ventana.eje_modelo.texts]
    ventana.accion_info_metrica()
    assert dialogos.mensajes[-1][1] == "Métrica general del modelo"


def test_preprocesado_con_letras_en_la_constante(ventana, dialogos, tmp_path):
    ruta = escribir_csv(tmp_path / "huecos.csv")
    texto = ruta.read_text().splitlines()
    texto[5] = texto[5].split(",")[0] + ",,1,1"
    ruta.write_text("\n".join(texto))
    cargar(ventana, dialogos, ruta)
    ventana.combo_inexistentes.set("constante")
    ventana.entrada_constante.insert(0, "abc")
    ventana.accion_aplicar_preprocesado()
    tipo, titulo, mensaje = dialogos.mensajes[-1]
    assert (tipo, titulo) == ("showerror", "Error en el preprocesado")
    assert "El valor constante tiene que ser un número y has escrito 'abc'." in mensaje


# --------------------------------------------------------------------------
# Plan de pruebas (historia #24): predicciones con valores incorrectos
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "horizonte, mensaje",
    [("abc", "'abc' no es un tamaño válido"), ("0", "tiene que ser un entero mayor que 0")],
)
def test_predecir_con_horizonte_no_valido(ventana, raiz_tk, dialogos, tmp_path, horizonte, mensaje):
    entrenar(ventana, raiz_tk, dialogos, escribir_csv(tmp_path / "demanda.csv"))
    ventana.combo_horizonte.set(horizonte)
    ventana.accion_predecir_demanda()
    tipo, titulo, texto = dialogos.mensajes[-1]
    assert (tipo, titulo) == ("showerror", "Error al predecir")
    assert mensaje in texto


def test_predecir_muestra_tabla_y_grafica(ventana, raiz_tk, dialogos, tmp_path):
    entrenar(ventana, raiz_tk, dialogos, escribir_csv(tmp_path / "demanda.csv"))
    ventana.combo_horizonte.set("12h")
    ventana.accion_predecir_demanda()
    assert len(ventana.tabla_prediccion.get_children()) == 12
    etiquetas = [linea.get_label() for linea in ventana.eje_prediccion.lines]
    assert "Real (últimos 2 días)" in etiquetas and "Prevista" in etiquetas
    assert ventana.lbl_estado.cget("text").startswith("Predicción de 48 valores")
