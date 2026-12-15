"""Pruebas de la purificación de datos (src/purificacion.py)."""
import numpy as np
import pandas as pd
import pytest

from src.purificacion import (
    leer_numero,
    columnas_candidatas,
    columnas_por_defecto,
    contar_inexistentes,
    detectar_atipicos,
    inferir_paso_temporal,
    menu_consola_inexistentes,
    purificar_serie,
    tratar_inexistentes,
    vista_previa,
)


def crear_datos(dias: int = 10, paso: str = "5min") -> pd.DataFrame:
    """Demanda sintética con forma diaria, parecida a la de los datasets reales."""
    horas = pd.date_range("2025-01-01", periods=dias * int(pd.Timedelta("1D") / pd.Timedelta(paso)), freq=paso)
    minuto = horas.hour * 60 + horas.minute
    real = 28000 + 5000 * np.sin(2 * np.pi * minuto / 1440)
    return pd.DataFrame({
        "Hora": horas.strftime("%Y-%m-%d %H:%M"),
        "Real": real.round(),
        "Prevista": real.round() + 100,
        "Programada": real.round() - 100,
    })


class TestPasoTemporal:
    def test_detecta_cinco_minutos(self):
        indice = pd.date_range("2025-01-01", periods=10, freq="5min")
        assert inferir_paso_temporal(indice) == pd.Timedelta("5min")

    def test_con_una_sola_fecha_da_error(self):
        with pytest.raises(ValueError):
            inferir_paso_temporal(pd.DatetimeIndex(["2025-01-01"]))


class TestPurificarSerie:
    def test_datos_limpios_no_cambian(self):
        datos = crear_datos()
        serie, informe = purificar_serie(datos)
        assert len(serie) == len(datos)
        assert serie.name == "Real"
        assert serie.index.name == "Hora"
        assert informe.paso_temporal == "5 minutos"
        assert informe.inexistentes_totales == 0
        np.testing.assert_allclose(serie.to_numpy(), datos["Real"].to_numpy())

    def test_solo_se_queda_con_la_demanda_real(self):
        serie, _ = purificar_serie(crear_datos())
        assert isinstance(serie, pd.Series)

    def test_quita_horas_duplicadas(self):
        datos = crear_datos()
        datos = pd.concat([datos, datos.iloc[[5, 6]]], ignore_index=True)
        serie, informe = purificar_serie(datos)
        assert informe.fechas_duplicadas == 2
        assert serie.index.is_unique

    def test_ordena_las_filas(self):
        datos = crear_datos().sample(frac=1, random_state=0)
        serie, _ = purificar_serie(datos)
        assert serie.index.is_monotonic_increasing

    def test_rellena_huecos_de_la_serie(self):
        datos = crear_datos().drop(index=[100, 101, 102])
        serie, informe = purificar_serie(datos, metodo_inexistentes="interpolar")
        assert informe.huecos_rellenados == 3
        assert serie.isna().sum() == 0
        assert len(serie) == len(datos) + 3

    def test_ceros_y_negativos_son_inexistentes(self):
        datos = crear_datos()
        datos.loc[50, "Real"] = 0
        datos.loc[51, "Real"] = -10
        serie, informe = purificar_serie(datos, metodo_inexistentes="eliminar")
        assert informe.valores_imposibles == 2
        assert (serie > 0).all()
        assert len(serie) == len(datos) - 2

    def test_texto_no_numerico_es_inexistente(self):
        datos = crear_datos()
        datos["Real"] = datos["Real"].astype(object)
        datos.loc[10, "Real"] = "error"
        _, informe = purificar_serie(datos)
        assert informe.valores_no_numericos == 1

    def test_detecta_una_caida_como_la_del_apagon(self):
        datos = crear_datos(dias=10)
        dia_5 = slice(5 * 288 + 130, 5 * 288 + 200)
        datos.loc[datos.index[dia_5], "Real"] = 1800
        serie, informe = purificar_serie(datos, tratar_atipicos="inexistente")
        assert informe.atipicos_detectados == 70
        assert informe.dias_con_atipicos == ["2025-01-06"]
        assert serie.min() > 15000

    def test_mantener_atipicos(self):
        datos = crear_datos(dias=10)
        datos.loc[datos.index[1500:1510], "Real"] = 1800
        serie, informe = purificar_serie(datos, tratar_atipicos="mantener")
        assert informe.atipicos_detectados == 10
        assert serie.min() == 1800

    def test_fechas_invalidas_se_descartan(self):
        datos = crear_datos()
        datos.loc[3, "Hora"] = "no es una fecha"
        _, informe = purificar_serie(datos)
        assert informe.fechas_invalidas == 1

    def test_falta_columna_obligatoria(self):
        with pytest.raises(ValueError, match="Real"):
            purificar_serie(crear_datos().drop(columns=["Real"]))

    def test_dataframe_vacio(self):
        with pytest.raises(ValueError):
            purificar_serie(pd.DataFrame({"Hora": [], "Real": []}))

    def test_sin_tratar_deja_los_inexistentes(self):
        datos = crear_datos()
        datos.loc[[20, 21], "Real"] = np.nan
        serie, informe = purificar_serie(datos, metodo_inexistentes=None)
        assert contar_inexistentes(serie) == 2
        assert informe.inexistentes_totales == 2
        assert informe.filas_eliminadas == 0
        assert "sin tratar" in informe.resumen()

    def test_vista_previa(self):
        texto = vista_previa(crear_datos(), filas=3)
        assert texto.startswith("Primeras 3 de")
        assert "Hora" in texto and "Real" in texto and "Columnas y tipos" in texto

    def test_vista_previa_filas_no_validas(self):
        with pytest.raises(ValueError):
            vista_previa(crear_datos(), filas=0)

    def test_el_informe_se_puede_mostrar(self):
        _, informe = purificar_serie(crear_datos())
        texto = informe.resumen()
        assert "Paso temporal detectado: 5 minutos" in texto
        assert informe.como_dict()["filas_finales"] == informe.filas_finales


class TestTratarInexistentes:
    @pytest.fixture
    def serie(self):
        indice = pd.date_range("2025-01-01", periods=6, freq="5min")
        return pd.Series([10.0, np.nan, 30.0, 40.0, np.nan, 60.0], index=indice)

    def test_eliminar(self, serie):
        assert len(tratar_inexistentes(serie, "eliminar")) == 4

    def test_media_de_ventana(self, serie):
        resultado = tratar_inexistentes(serie, "media", ventana=3)
        assert resultado.iloc[1] == pytest.approx(20.0)
        assert resultado.isna().sum() == 0

    def test_mediana_de_ventana(self, serie):
        resultado = tratar_inexistentes(serie, "mediana", ventana=3)
        assert resultado.iloc[4] == pytest.approx(50.0)

    def test_constante(self, serie):
        resultado = tratar_inexistentes(serie, "constante", valor_constante=99)
        assert resultado.iloc[1] == 99 and resultado.iloc[4] == 99

    def test_constante_sin_valor_da_error(self, serie):
        with pytest.raises(ValueError):
            tratar_inexistentes(serie, "constante")

    def test_interpolar(self, serie):
        resultado = tratar_inexistentes(serie, "interpolar")
        assert resultado.iloc[1] == pytest.approx(20.0)
        assert resultado.iloc[4] == pytest.approx(50.0)

    def test_metodo_desconocido(self, serie):
        with pytest.raises(ValueError):
            tratar_inexistentes(serie, "adivinar")

    def test_ventana_no_valida(self, serie):
        with pytest.raises(ValueError):
            tratar_inexistentes(serie, "media", ventana=0)

    def test_contar_inexistentes(self, serie):
        assert contar_inexistentes(serie) == 2


class TestAtipicos:
    def test_sin_atipicos_en_una_serie_regular(self):
        serie, _ = purificar_serie(crear_datos())
        assert not detectar_atipicos(serie, pd.Timedelta("5min")).any()

    def test_umbral_no_valido(self):
        serie, _ = purificar_serie(crear_datos())
        with pytest.raises(ValueError):
            detectar_atipicos(serie, pd.Timedelta("5min"), umbral_relativo=0)


class TestMenuConsola:
    @pytest.fixture
    def serie(self):
        indice = pd.date_range("2025-01-01", periods=5, freq="5min")
        return pd.Series([1.0, np.nan, 3.0, np.nan, 5.0], index=indice)

    @staticmethod
    def respuestas(*valores):
        cola = list(valores)
        return lambda _mensaje: cola.pop(0)

    def test_elimina_tras_confirmar(self, serie):
        mensajes = []
        resultado = menu_consola_inexistentes(serie, self.respuestas("1", "s"), mensajes.append)
        assert len(resultado) == 3
        assert any("Valores inexistentes detectados: 2" in m for m in mensajes)
        assert any("[Éxito]" in m for m in mensajes)

    def test_cancelar_y_elegir_otra_opcion(self, serie):
        mensajes = []
        resultado = menu_consola_inexistentes(serie, self.respuestas("1", "n", "4", "0", "s"), mensajes.append)
        assert resultado.isna().sum() == 0
        assert any("cancelados" in m for m in mensajes)

    def test_error_y_reintento(self, serie):
        mensajes = []
        resultado = menu_consola_inexistentes(serie, self.respuestas("2", "0", "s", "5", "s"), mensajes.append)
        assert any("[Error en el preprocesado]" in m for m in mensajes)
        assert resultado.iloc[1] == pytest.approx(2.0)

    def test_opcion_no_valida(self, serie):
        mensajes = []
        menu_consola_inexistentes(serie, self.respuestas("9", "1", "s"), mensajes.append)
        assert any("Opción no válida" in m for m in mensajes)

    def test_sin_inexistentes_no_pregunta(self):
        serie = pd.Series([1.0, 2.0], index=pd.date_range("2025-01-01", periods=2, freq="5min"))
        mensajes = []
        resultado = menu_consola_inexistentes(serie, self.respuestas(), mensajes.append)
        assert resultado.equals(serie)


class TestColumnas:
    """Columnas de entrada y salida que se ofrecen en la interfaz (historia #3)."""

    def test_detecta_fechas_y_numericas(self):
        temporales, numericas = columnas_candidatas(crear_datos(dias=1))
        assert temporales == ["Hora"]
        assert numericas == ["Real", "Prevista", "Programada"]

    def test_ignora_texto_y_columnas_vacias(self):
        datos = crear_datos(dias=1).assign(Comentario="hola", Vacia=np.nan)
        temporales, numericas = columnas_candidatas(datos)
        assert "Comentario" not in temporales + numericas
        assert "Vacia" not in temporales + numericas

    def test_por_defecto_hora_y_real(self):
        assert columnas_por_defecto(["Fecha", "Hora"], ["Prevista", "Real"]) == ("Hora", "Real")
        assert columnas_por_defecto(["Fecha"], ["Consumo"]) == ("Fecha", "Consumo")

    @pytest.mark.parametrize(
        "temporales, numericas, mensaje",
        [([], ["Real"], "ninguna columna con fechas"), (["Hora"], [], "ninguna columna numérica")],
    )
    def test_sin_columnas_validas(self, temporales, numericas, mensaje):
        with pytest.raises(ValueError, match=mensaje):
            columnas_por_defecto(temporales, numericas)

    def test_otra_columna_de_salida(self):
        serie, _ = purificar_serie(crear_datos(dias=2), col_objetivo="Programada")
        assert serie.name == "Programada"


class TestLeerNumero:
    def test_numeros_validos(self):
        assert leer_numero(" 12 ", "La ventana", entero=True) == 12
        assert leer_numero("12,5", "El valor") == 12.5

    @pytest.mark.parametrize("texto, entero, mensaje", [
        ("abc", False, "El valor tiene que ser un número y has escrito 'abc'."),
        ("1.5", True, "El valor tiene que ser un número entero y has escrito '1.5'."),
    ])
    def test_error_claro(self, texto, entero, mensaje):
        with pytest.raises(ValueError) as error:
            leer_numero(texto, "El valor", entero=entero)
        assert str(error.value) == mensaje


def test_menu_consola_con_letras_en_la_constante():
    serie = pd.Series([1.0, np.nan, 3.0], index=pd.date_range("2025-01-01", periods=3, freq="5min"))
    respuestas = iter(["4", "abc", "4", "0", "s"])
    mensajes = []
    resultado = menu_consola_inexistentes(serie, lambda _p: next(respuestas), mensajes.append)
    assert any("El valor constante tiene que ser un número y has escrito 'abc'" in m for m in mensajes)
    assert resultado.iloc[1] == 0
