"""Pruebas de los modelos de predicción (src/prediccion.py).

Las pruebas unitarias usan una demanda sintética pequeña con forma diaria y
semanal. Las de integración, marcadas con `integration`, usan los datasets
reales del campus virtual (data/raw) y tardan más.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.prediccion import (
    ModeloHoltWinters,
    ModeloIngenuoEstacional,
    ModeloRegresion,
    calcular_metricas,
    cargar_modelo,
    cargar_modelo_desde_consola,
    crear_y_evaluar_modelos,
    describir_modelo,
    evaluar_modelo,
    generar_curva_prevista,
    guardar_modelo,
    paso_de,
    pronosticar,
    separar_desde_consola,
    separar_train_test,
    tabla_resultados,
)

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data" / "raw"


def demanda_sintetica(dias: int = 28, paso: str = "15min", ruido: float = 0.0) -> pd.Series:
    """Serie con ciclo diario y fines de semana más bajos."""
    indice = pd.date_range("2025-03-03", periods=dias * int(pd.Timedelta("1D") / pd.Timedelta(paso)), freq=paso)
    minuto = indice.hour * 60 + indice.minute
    valor = 28000 + 5000 * np.sin(2 * np.pi * (minuto - 360) / 1440)
    valor = valor - 3000 * (indice.day_of_week >= 5)
    if ruido:
        valor = valor + np.random.default_rng(0).normal(0, ruido, len(indice))
    return pd.Series(valor, index=indice, name="Real")


@pytest.fixture(scope="module")
def serie():
    return demanda_sintetica()


@pytest.fixture(scope="module")
def particion(serie):
    return separar_train_test(serie, "7D")


class TestMetricas:
    def test_prediccion_perfecta(self):
        metricas = calcular_metricas([10, 20, 30], [10, 20, 30])
        assert metricas["mae"] == 0 and metricas["rmse"] == 0 and metricas["mape"] == 0

    def test_valores_conocidos(self):
        metricas = calcular_metricas([100, 200], [110, 180])
        assert metricas["mae"] == pytest.approx(15)
        assert metricas["rmse"] == pytest.approx(np.sqrt((100 + 400) / 2))
        assert metricas["mape"] == pytest.approx(10)

    def test_mape_ignora_ceros(self):
        assert calcular_metricas([0, 100], [5, 90])["mape"] == pytest.approx(10)

    def test_longitudes_distintas(self):
        with pytest.raises(ValueError):
            calcular_metricas([1, 2], [1])

    def test_sin_pares_validos(self):
        with pytest.raises(ValueError):
            calcular_metricas([np.nan], [1])


class TestSeparacion:
    def test_ventanas_ordenadas_y_disjuntas(self, serie):
        train, test = separar_train_test(serie, "7D")
        assert train.index.max() < test.index.min()
        assert len(test) == 7 * 96
        assert len(train) + len(test) == len(serie)

    def test_tamano_de_entrenamiento(self, serie):
        train, test = separar_train_test(serie, 96, tam_train=192)
        assert len(train) == 192 and len(test) == 96
        assert train.index[-1] + pd.Timedelta("15min") == test.index[0]

    def test_datos_insuficientes(self, serie):
        with pytest.raises(ValueError, match="No hay datos suficientes"):
            separar_train_test(serie, "20D", tam_train="20D")

    def test_tamano_no_valido(self, serie):
        with pytest.raises(ValueError):
            separar_train_test(serie, 0)

    def test_paso_temporal(self, serie):
        assert paso_de(serie) == pd.Timedelta("15min")


class TestModelos:
    def test_ingenuo_repite_la_semana_anterior(self, serie):
        modelo = ModeloIngenuoEstacional("7D").ajustar(serie)
        prediccion = modelo.predecir(serie, 96)
        esperado = serie.reindex(prediccion.index - pd.Timedelta("7D")).to_numpy()
        np.testing.assert_allclose(prediccion.to_numpy(), esperado)

    def test_ingenuo_mas_alla_de_una_temporada(self, serie):
        modelo = ModeloIngenuoEstacional("1D").ajustar(serie)
        prediccion = modelo.predecir(serie, 3 * 96)
        assert len(prediccion) == 3 * 96 and prediccion.notna().all()

    @pytest.mark.parametrize("estimador", ["gradient_boosting", "ridge"])
    def test_regresion_aprende_el_ciclo(self, particion, estimador):
        train, test = particion
        modelo = ModeloRegresion(estimador=estimador).ajustar(train)
        prediccion = modelo.predecir(train, len(test))
        assert prediccion.index.equals(test.index)
        assert calcular_metricas(test, prediccion)["mape"] < 3

    def test_regresion_varios_dias(self, serie):
        modelo = ModeloRegresion().ajustar(serie)
        prediccion = modelo.predecir(serie, 3 * 96)
        assert len(prediccion) == 3 * 96 and prediccion.notna().all()

    def test_regresion_sin_historia_suficiente(self):
        corta = demanda_sintetica(dias=3)
        with pytest.raises(ValueError, match="más datos"):
            ModeloRegresion(retardos_dias=(7,)).ajustar(corta)

    def test_regresion_parametros_no_validos(self):
        with pytest.raises(ValueError):
            ModeloRegresion(estimador="red_neuronal")
        with pytest.raises(ValueError):
            ModeloRegresion(retardos_dias=(0,))

    def test_holt_winters(self, particion):
        train, test = particion
        modelo = ModeloHoltWinters(dias_ajuste=14).ajustar(train)
        prediccion = modelo.predecir(train, 96)
        assert len(prediccion) == 96 and prediccion.notna().all()
        assert "smoothing_level" in modelo.hiperparametros()

    def test_predecir_sin_entrenar(self, serie):
        with pytest.raises(RuntimeError):
            ModeloRegresion().predecir(serie, 10)

    def test_pasos_no_validos(self, serie):
        modelo = ModeloIngenuoEstacional().ajustar(serie)
        with pytest.raises(ValueError):
            modelo.predecir(serie, 0)

    def test_descripcion_incluye_paso_y_variable(self, serie):
        modelo = ModeloRegresion().ajustar(serie)
        texto = modelo.descripcion()
        assert "15 minutos" in texto and "Real" in texto


class TestEvaluacion:
    def test_evaluar_modelo(self, particion):
        train, test = particion
        resultado = evaluar_modelo(ModeloRegresion(), train, test)
        assert resultado.prediccion_test.index.equals(test.index)
        assert set(resultado.metricas_test) >= {"mae", "rmse", "mape"}
        assert "mape" in resultado.metricas_entrenamiento
        assert resultado.periodo_train[1] < resultado.periodo_test[0]

    def test_no_entrena_con_datos_de_test(self, particion):
        train, test = particion
        resultado = evaluar_modelo(ModeloRegresion(), train, test)
        assert resultado.modelo.entrenado_hasta == train.index.max()

    def test_train_y_test_solapados(self, serie):
        with pytest.raises(ValueError):
            evaluar_modelo(ModeloRegresion(), serie, serie.iloc[-10:])

    def test_comparacion_ordenada(self, particion):
        train, test = particion
        resultados = crear_y_evaluar_modelos(
            train, test, [ModeloIngenuoEstacional("1D"), ModeloRegresion()]
        )
        mapes = [r.metricas_test["mape"] for r in resultados]
        assert mapes == sorted(mapes)
        assert len(tabla_resultados(resultados)) == 2

    def test_un_modelo_que_falla_no_para_la_comparacion(self, particion):
        train, test = particion
        resultados = crear_y_evaluar_modelos(
            train, test, [ModeloRegresion(), ModeloRegresion(retardos_dias=(30,))]
        )
        assert resultados[-1].errores
        assert not resultados[0].errores

    def test_metrica_no_valida(self, particion):
        with pytest.raises(ValueError):
            crear_y_evaluar_modelos(*particion, metrica="r2")


@pytest.fixture(scope="module")
def resultado(particion):
    return evaluar_modelo(ModeloRegresion(), *particion)


class TestPrevisionYPersistencia:
    def test_pronosticar(self, resultado, serie):
        tabla = pronosticar(resultado.modelo, serie, "2D")
        assert list(tabla.columns) == ["Hora", "Demanda_Predicha_MW"]
        assert len(tabla) == 2 * 96
        assert tabla["Hora"].iloc[0] == serie.index[-1] + pd.Timedelta("15min")

    # Predicciones con valores incorrectos (plan de pruebas, historia #24)
    @pytest.mark.parametrize(
        "horizonte, mensaje",
        [
            ("abc", "'abc' no es un horizonte válido"),
            (0, "tiene que ser un entero mayor que 0"),
            ("-1D", "tiene que ser un entero mayor que 0"),
        ],
    )
    def test_pronosticar_con_horizonte_no_valido(self, resultado, serie, horizonte, mensaje):
        with pytest.raises(ValueError, match=mensaje):
            pronosticar(resultado.modelo, serie, horizonte)

    def test_pronosticar_sin_entrenar(self, serie):
        with pytest.raises(RuntimeError, match="todavía no se ha entrenado"):
            pronosticar(ModeloRegresion(), serie, "1D")

    def test_pronosticar_sin_historia(self, resultado):
        vacia = pd.Series([], index=pd.DatetimeIndex([]), dtype=float)
        with pytest.raises(ValueError, match="La historia no tiene datos"):
            pronosticar(resultado.modelo, vacia, "1D")

    def test_curva_prevista_de_una_ventana(self, resultado, serie):
        curva = generar_curva_prevista(resultado.modelo, serie, "2025-03-25", "2025-03-26 23:45")
        assert len(curva) == 2 * 96 and curva.notna().all()

    def test_curva_sin_historia(self, resultado, serie):
        with pytest.raises(ValueError):
            generar_curva_prevista(resultado.modelo, serie, serie.index[0], serie.index[10])

    def test_guardar_y_cargar(self, resultado, serie, tmp_path):
        ruta = guardar_modelo(resultado, tmp_path / "modelo")
        assert ruta.suffix == ".joblib"
        paquete = cargar_modelo(ruta)
        cargado = paquete["modelo"]
        np.testing.assert_allclose(
            cargado.predecir(serie, 96).to_numpy(), resultado.modelo.predecir(serie, 96).to_numpy()
        )
        texto = describir_modelo(paquete)
        for dato in ("Variable observada: Real", "Paso temporal: 15 minutos", "Hiperparámetros", "learning_rate", "MAPE"):
            assert dato in texto
        assert texto.count("Variable observada") == 1

    def test_guardar_y_cargar_con_pickle(self, resultado, serie, tmp_path):
        ruta = guardar_modelo(resultado, tmp_path / "modelo.pkl")
        assert ruta.suffix == ".pkl"
        import pickle

        with ruta.open("rb") as archivo:
            assert isinstance(pickle.load(archivo), dict)
        cargado = cargar_modelo(ruta)["modelo"]
        np.testing.assert_allclose(
            cargado.predecir(serie, 96).to_numpy(), resultado.modelo.predecir(serie, 96).to_numpy()
        )

    def test_extension_desconocida_se_guarda_con_joblib(self, resultado, tmp_path):
        assert guardar_modelo(resultado, tmp_path / "modelo").name == "modelo.joblib"

    def test_pickle_corrupto(self, tmp_path):
        ruta = tmp_path / "roto.pkl"
        ruta.write_bytes(b"no es un pickle")
        with pytest.raises(ValueError, match="corrupto"):
            cargar_modelo(ruta)

    def test_cargar_archivo_inexistente(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            cargar_modelo(tmp_path / "no_existe.joblib")

    def test_cargar_archivo_corrupto(self, tmp_path):
        ruta = tmp_path / "roto.joblib"
        ruta.write_bytes(b"esto no es un modelo")
        with pytest.raises(ValueError, match="corrupto"):
            cargar_modelo(ruta)

    def test_cargar_archivo_de_otra_cosa(self, tmp_path):
        import joblib

        ruta = tmp_path / "otro.joblib"
        joblib.dump({"modelo": "texto"}, ruta)
        with pytest.raises(ValueError, match="no contiene"):
            cargar_modelo(ruta)


@pytest.fixture(scope="module")
def serie_real():
    from src.data_loader import cargar_csv
    from src.purificacion import purificar_serie

    ruta = DATOS / "Dataset_Optimizacion_Demanda.csv"
    if not ruta.exists():
        pytest.skip("No está el dataset en data/raw")
    serie, informe = purificar_serie(cargar_csv(ruta))
    assert informe.dias_con_atipicos == ["2025-04-28"]
    return serie


@pytest.mark.integration
class TestConDatosReales:
    """Prueba completa con el dataset de optimización del campus virtual."""

    def test_el_mejor_modelo_cumple_el_objetivo(self, serie_real):
        train, test = separar_train_test(serie_real, "30D")
        resultados = crear_y_evaluar_modelos(
            train, test, [ModeloRegresion(), ModeloIngenuoEstacional("7D")]
        )
        mejor = resultados[0]
        assert isinstance(mejor.modelo, ModeloRegresion)
        assert mejor.metricas_test["mape"] < 2.0
        assert mejor.metricas_test["mape"] < resultados[1].metricas_test["mape"]


def respuestas(*valores):
    cola = list(valores)
    return lambda _mensaje: cola.pop(0)


class TestConsola:
    def test_separar_con_duraciones(self, serie):
        mensajes = []
        train, test = separar_desde_consola(serie, respuestas("7D", ""), mensajes.append)
        assert len(test) == 7 * 96 and len(train) == len(serie) - 7 * 96
        assert any("[OK] Separación realizada correctamente." in m for m in mensajes)
        assert any(f"Test: {len(test)} filas" in m for m in mensajes)

    def test_separar_con_pasos(self, serie):
        train, test = separar_desde_consola(serie, respuestas("96", "192"), lambda _m: None)
        assert len(train) == 192 and len(test) == 96

    def test_separar_sin_datos_suficientes(self, serie):
        mensajes = []
        assert separar_desde_consola(serie, respuestas("20D", "20D"), mensajes.append) is None
        assert any("Se cancela" in m for m in mensajes)

    def test_separar_tamano_no_valido(self, serie):
        mensajes = []
        assert separar_desde_consola(serie, respuestas("mucho", ""), mensajes.append) is None

    def test_cargar_reintenta_tras_un_error(self, resultado, tmp_path):
        ruta = guardar_modelo(resultado, tmp_path / "bueno.joblib")
        mensajes = []
        paquete = cargar_modelo_desde_consola(
            respuestas(str(tmp_path / "malo.joblib"), str(ruta)), mensajes.append
        )
        assert paquete is not None
        assert any("[Error al cargar el modelo]" in m for m in mensajes)
        assert any("Modelo recuperado correctamente." in m for m in mensajes)

    def test_cargar_cancelar(self):
        assert cargar_modelo_desde_consola(respuestas(""), lambda _m: None) is None
