"""Pruebas de los datos del visualizador de demanda (src/datos_demanda.py).

Cubren las tareas #39 (cargar el CSV, crear la ventana y generar la curva
prevista), #40 (agregar las curvas a la granularidad de cada gráfica), #41
(valores y desvíos de demanda) y #42 (ausencia de datos). No necesitan tkinter. La de integración usa
el dataset real del campus virtual.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import datos_demanda as dd
from src.prediccion import ModeloIngenuoEstacional, ModeloRegresion

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data" / "raw"


def escribir_csv(ruta: Path, dias: int = 10, paso: str = "15min", columnas=("Hora", "Real", "Prevista", "Programada")) -> Path:
    """CSV como los de REE, con ciclo diario, para `dias` días."""
    indice = pd.date_range("2025-03-03", periods=dias * int(pd.Timedelta("1D") / pd.Timedelta(paso)), freq=paso)
    minuto = indice.hour * 60 + indice.minute
    real = 28000 + 5000 * np.sin(2 * np.pi * (minuto - 360) / 1440)
    tabla = pd.DataFrame({
        "Hora": indice.strftime("%Y-%m-%d %H:%M"),
        "Real": real.round(),
        "Prevista": (real + 100).round(),
        "Programada": (real - 200).round(),
    })
    tabla[list(columnas)].to_csv(ruta, index=False)
    return ruta


@pytest.fixture
def datos(tmp_path):
    return dd.cargar_demanda(escribir_csv(tmp_path / "demanda.csv"))


@pytest.fixture
def modelo(datos):
    return ModeloIngenuoEstacional(temporada="1D").ajustar(datos.historia)


# --------------------------------------------------------------------------
# Tarea #39: obtención de datos
# --------------------------------------------------------------------------

class TestCargarDemanda:
    def test_lee_real_y_programada(self, datos):
        assert len(datos.real) == len(datos.programada) == 10 * 96
        assert datos.paso == pd.Timedelta("15min")
        assert datos.real.iloc[0] == pytest.approx(23000)
        assert (datos.real - datos.programada).dropna().eq(200).all()

    def test_resumen(self, datos):
        assert "demanda.csv" in datos.resumen()
        assert "960 pasos de 15 minutos" in datos.resumen()
        assert datos.texto_sin_dato() == ""

    def test_sin_programada_se_carga_con_aviso(self, tmp_path):
        ruta = escribir_csv(tmp_path / "sin_programada.csv", columnas=("Hora", "Real"))
        datos = dd.cargar_demanda(ruta)
        assert not datos.tiene_programada
        assert datos.programada.isna().all()
        assert "no tiene la columna Programada" in datos.texto_sin_dato()

    def test_falta_la_real(self, tmp_path):
        ruta = escribir_csv(tmp_path / "sin_real.csv", columnas=("Hora", "Programada"))
        with pytest.raises(ValueError, match="faltan las columnas Real"):
            dd.cargar_demanda(ruta)

    def test_archivo_que_no_existe(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            dd.cargar_demanda(tmp_path / "no_existe.csv")

    def test_extension_no_valida(self, tmp_path):
        ruta = tmp_path / "datos.txt"
        ruta.write_text("Hora,Real,Programada\n")
        with pytest.raises(ValueError, match="Formato de archivo inválido"):
            dd.cargar_demanda(ruta)

    def test_ceros_y_huecos_quedan_sin_dato(self, tmp_path):
        ruta = escribir_csv(tmp_path / "demanda.csv")
        tabla = pd.read_csv(ruta)
        tabla.loc[5, "Programada"] = 0  # como en el cambio de hora
        tabla.loc[7, "Real"] = None
        tabla.to_csv(ruta, index=False)
        datos = dd.cargar_demanda(ruta)
        assert np.isnan(datos.programada.iloc[5])
        assert np.isnan(datos.real.iloc[7])
        assert not datos.historia.isna().any()  # el modelo recibe la real sin huecos
        assert "1 de la real y 1 de la programada" in datos.texto_sin_dato()


class TestVentana:
    def test_historia_necesaria_segun_el_modelo(self):
        assert dd.historia_necesaria(None) == pd.Timedelta(days=7)
        assert dd.historia_necesaria(ModeloRegresion()) == pd.Timedelta(days=7)
        assert dd.historia_necesaria(ModeloIngenuoEstacional(temporada="1D")) == pd.Timedelta(days=1)

    def test_por_defecto_son_los_ultimos_7_dias(self, datos, modelo):
        desde, hasta = dd.ventana_por_defecto(datos, modelo)
        assert hasta == datos.hasta
        assert hasta - desde == pd.Timedelta(days=7) - datos.paso

    def test_por_defecto_respeta_la_historia(self, datos):
        desde, _ = dd.ventana_por_defecto(datos, ModeloRegresion())
        assert desde == datos.desde + pd.Timedelta(days=7)

    def test_csv_demasiado_corto(self, tmp_path):
        datos = dd.cargar_demanda(escribir_csv(tmp_path / "corto.csv", dias=3))
        with pytest.raises(ValueError, match="Carga un CSV con más días"):
            dd.ventana_por_defecto(datos, ModeloRegresion())

    def test_se_ajusta_a_los_pasos_del_csv(self, datos, modelo):
        desde, hasta = dd.validar_ventana(
            datos, modelo, pd.Timestamp("2025-03-08 10:07"), pd.Timestamp("2025-03-09 10:07")
        )
        assert desde == pd.Timestamp("2025-03-08 10:15")
        assert hasta == pd.Timestamp("2025-03-09 10:00")

    @pytest.mark.parametrize(
        "desde, hasta, mensaje",
        [
            ("2025-03-09", "2025-03-08", "posterior"),
            ("2025-03-08", "2025-03-20", "dentro de los datos"),
            ("2025-03-03 12:00", "2025-03-05", "como pronto el 04/03/2025 00:00"),
        ],
    )
    def test_ventanas_no_validas(self, datos, modelo, desde, hasta, mensaje):
        with pytest.raises(ValueError, match=mensaje):
            dd.validar_ventana(datos, modelo, pd.Timestamp(desde), pd.Timestamp(hasta))

    def test_modelo_con_otro_paso(self, datos):
        horario = ModeloIngenuoEstacional(temporada="1D").ajustar(datos.historia.resample("1h").mean())
        with pytest.raises(ValueError, match="mismo paso temporal"):
            dd.validar_ventana(datos, horario, datos.hasta - pd.Timedelta(days=1), datos.hasta)

    def test_leer_fecha(self):
        assert dd.leer_fecha(" 2025-03-08 10:00 ", "Desde") == pd.Timestamp("2025-03-08 10:00")
        with pytest.raises(ValueError, match="no es válida"):
            dd.leer_fecha("ayer", "Desde")
        with pytest.raises(ValueError, match="Falta la fecha 'Hasta'"):
            dd.leer_fecha("", "Hasta")


class TestCurvaPrevista:
    def test_cubre_toda_la_ventana(self, datos, modelo):
        desde, hasta = dd.ventana_por_defecto(datos, modelo)
        prevista = dd.generar_prevista(modelo, datos, desde, hasta)
        esperado = pd.date_range(desde, hasta, freq=datos.paso)
        assert prevista.index.equals(esperado)
        assert not prevista.isna().any()
        assert prevista.name == "Prevista"

    def test_con_ciclo_diario_el_ingenuo_acierta(self, datos, modelo):
        desde, hasta = dd.ventana_por_defecto(datos, modelo)
        prevista = dd.generar_prevista(modelo, datos, desde, hasta)
        assert dd.desvio(dd.recortar(datos.real, desde, hasta), prevista)["mae"] == pytest.approx(0)

    def test_sin_modelo(self, datos):
        with pytest.raises(ValueError, match="elige un modelo"):
            dd.generar_prevista(None, datos, datos.desde, datos.hasta)


# --------------------------------------------------------------------------
# Tarea #40: granularidad
# --------------------------------------------------------------------------

class TestAgregar:
    def test_media_por_hora(self, datos):
        horaria = dd.agregar(datos.real, "1h")
        assert len(horaria) == 10 * 24
        assert horaria.iloc[0] == pytest.approx(datos.real.iloc[:4].mean())

    def test_mas_fina_que_los_datos_no_cambia_nada(self, datos):
        assert dd.agregar(datos.real, "5min") is datos.real

    def test_un_intervalo_sin_datos_queda_vacio(self, datos):
        serie = datos.real.copy()
        serie.iloc[:4] = np.nan
        assert np.isnan(dd.agregar(serie, "1h").iloc[0])

    def test_none(self):
        assert dd.agregar(None, "1h") is None


# --------------------------------------------------------------------------
# Tarea #41: valores de demanda
# --------------------------------------------------------------------------

class TestValores:
    def test_resumen_de_cada_curva(self, datos):
        tabla = dd.resumen_valores({"real": datos.real, "programada": datos.programada, "prevista": None})
        assert list(tabla.columns) == list(dd.COLUMNAS_VALORES)
        assert list(tabla["Curva"]) == ["Real", "Programada", "Prevista"]
        assert tabla.loc[0, "Máxima (MW)"] == "33 000"
        assert tabla.loc[0, "Hora de la máxima"] == "03/03 12:00"
        assert tabla.loc[2, "Media (MW)"] == "-"

    def test_desvio_de_la_programada(self, datos):
        resultado = dd.desvio(datos.real, datos.programada)
        assert resultado["mae"] == pytest.approx(200)
        assert resultado["desvio_maximo"] == pytest.approx(-200)
        texto = dd.texto_desvio("Programada", resultado)
        assert "error medio 200 MW" in texto and "por debajo de la real" in texto

    def test_desvio_sin_curva(self, datos):
        assert dd.desvio(datos.real, None) is None
        assert "sin datos" in dd.texto_desvio("Prevista", None)

    def test_valores_en_un_instante(self, datos):
        curvas = {"real": datos.real, "programada": datos.programada}
        momento, valores = dd.valores_en(pd.Timestamp("2025-03-03 12:04"), curvas)
        assert momento == pd.Timestamp("2025-03-03 12:00")
        assert valores == {"real": 33000.0, "programada": 32800.0}
        assert "Real: 33 000 MW" in dd.texto_valores(momento, valores)

    def test_valores_fuera_de_la_ventana(self, datos):
        assert dd.valores_en(pd.Timestamp("2030-01-01"), {"real": datos.real}) == (None, {})


# --------------------------------------------------------------------------
# Tarea #42: ausencia de datos
# --------------------------------------------------------------------------

class TestAusencias:
    def test_huecos_seguidos(self, datos):
        serie = datos.real.copy()
        serie.iloc[[3, 4, 5, 10]] = np.nan
        tramos = dd.huecos(serie)
        assert tramos == [(serie.index[3], serie.index[5]), (serie.index[10], serie.index[10])]

    def test_hueco_al_final(self, datos):
        serie = datos.real.copy()
        serie.iloc[-2:] = np.nan
        assert dd.huecos(serie) == [(serie.index[-2], serie.index[-1])]

    def test_sin_huecos(self, datos):
        assert dd.huecos(datos.real) == []
        assert dd.huecos(None) == []
        assert "Ventana completa" in dd.texto_ausencias({"real": datos.real, "programada": datos.programada})

    def test_texto_de_lo_que_falta(self, datos):
        programada = datos.programada.copy()
        programada.iloc[:4] = np.nan
        texto = dd.texto_ausencias({"real": datos.real, "programada": programada, "prevista": None})
        assert "Programada: 4 pasos sin dato (1 h) en 1 tramo" in texto
        assert "Real" not in texto

    def test_curva_entera_sin_datos_y_sin_columna(self, datos):
        vacia = datos.real * np.nan
        assert "sin ningún dato" in dd.texto_ausencias({"real": vacia})
        assert "no tiene esta columna" in dd.texto_ausencias({"programada": vacia}, tiene_programada=False)

    @pytest.mark.parametrize(
        "duracion, texto",
        [("5min", "5 min"), ("365min", "6 h 5 min"), ("1D", "1 día"), ("50h", "2 días 2 h")],
    )
    def test_duracion_de_los_huecos(self, duracion, texto):
        assert dd._texto_duracion(pd.Timedelta(duracion)) == texto

    def test_aviso_de_prevista_incompleta(self, datos):
        prevista = datos.real.copy()
        assert dd.aviso_prevista(prevista) == ""
        prevista.iloc[:2] = np.nan
        assert "2 pasos sin valor" in dd.aviso_prevista(prevista)


@pytest.mark.integration
def test_flujo_con_el_dataset_real():
    datos = dd.cargar_demanda(DATOS / "Dataset_Prevision_Demanda.csv")
    assert datos.paso == pd.Timedelta("5min")
    modelo = ModeloIngenuoEstacional(temporada="7D").ajustar(datos.historia[: "2025-12-31"])
    desde, hasta = dd.ventana_por_defecto(datos, modelo)
    assert (desde, hasta) == (pd.Timestamp("2026-01-25 00:00"), pd.Timestamp("2026-01-31 23:55"))
    prevista = dd.generar_prevista(modelo, datos, desde, hasta)
    assert len(prevista) == 7 * 288
    resultado = dd.desvio(dd.recortar(datos.real, desde, hasta), prevista)
    assert resultado["mape"] < 10
