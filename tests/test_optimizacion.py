"""Pruebas del optimizador de modelos (src/optimizacion.py, historia #5).

Cubren la separación en ventanas incrementales (tarea #45) y la optimización
de hiperparámetros con validación cruzada incremental (tarea #46). Usan la
demanda sintética de `test_prediccion`; la prueba de integración, marcada con
`integration`, usa el dataset de optimización del campus virtual.
"""
import numpy as np
import pandas as pd
import pytest

from src import optimizacion as opt
from src.prediccion import (
    ModeloHoltWinters,
    ModeloIngenuoEstacional,
    ModeloRegresion,
    cargar_modelo,
    guardar_modelo,
)
from tests.test_datos_demanda import escribir_csv
from tests.test_prediccion import DATOS, demanda_sintetica


@pytest.fixture(scope="module")
def serie():
    return demanda_sintetica(dias=40)


@pytest.fixture(scope="module")
def incrementos(serie):
    return opt.separar_incremental(serie, "14D", "3D", "3D", "7D")


# --------------------------------------------------------------------------
# Tarea #45: separación en ventanas incrementales
# --------------------------------------------------------------------------

class TestSeparacionIncremental:
    def test_numero_de_incrementos_y_filas(self, incrementos):
        # 40 días: entrenamiento de 14, 21 y 28 días; con 35 ya no cabe el test.
        assert len(incrementos) == 3
        assert [len(i.entrenamiento) for i in incrementos] == [14 * 96, 21 * 96, 28 * 96]
        assert all(len(i.validacion) == 3 * 96 and len(i.test) == 3 * 96 for i in incrementos)
        assert [i.numero for i in incrementos] == [1, 2, 3]

    def test_conjuntos_disjuntos_y_en_orden(self, serie, incrementos):
        for inc in incrementos:
            assert inc.entrenamiento.index[0] == serie.index[0]  # el entrenamiento crece desde el principio
            assert inc.entrenamiento.index.max() < inc.validacion.index.min()
            assert inc.validacion.index.max() < inc.test.index.min()
            juntos = pd.concat([inc.entrenamiento, inc.validacion, inc.test])
            assert juntos.index.is_unique and juntos.index.is_monotonic_increasing

    def test_la_validacion_va_justo_despues_del_entrenamiento(self, serie, incrementos):
        paso = serie.index[1] - serie.index[0]
        for inc in incrementos:
            assert inc.validacion.index.min() - inc.entrenamiento.index.max() == paso
            assert inc.test.index.min() - inc.validacion.index.max() == paso

    def test_sin_avance_crece_lo_mismo_que_el_entrenamiento_inicial(self, serie):
        incrementos = opt.separar_incremental(serie, "10D", "3D", "3D")
        assert [len(i.entrenamiento) // 96 for i in incrementos] == [10, 20, 30]

    def test_tamanos_en_numero_de_pasos(self, serie):
        incrementos = opt.separar_incremental(serie, 1344, 288, 288, 672)
        assert len(incrementos) == 3 and len(incrementos[0].entrenamiento) == 1344

    def test_tabla_y_confirmacion(self, incrementos):
        tabla = opt.tabla_incrementos(incrementos)
        assert list(tabla.columns) == [
            "Incremento", "Entrenamiento (filas)", "Validación (filas)", "Test (filas)", "Periodo de test"
        ]
        assert tabla["Entrenamiento (filas)"].tolist() == [1344, 2016, 2688]
        texto = opt.texto_separacion(incrementos)
        assert texto.startswith("Separación realizada correctamente.")
        assert "Número total de incrementos: 3" in texto

    def test_ventanas_en_texto(self, incrementos):
        assert opt.describir_ventanas(incrementos) == {
            "entrenamiento_inicial": "14 días", "validacion": "3 días", "test": "3 días", "avance": "7 días",
        }

    def test_datos_insuficientes_cancela(self, serie):
        with pytest.raises(ValueError, match="No hay datos suficientes para hacer ni la separación inicial"):
            opt.separar_incremental(serie, "30D", "7D", "7D")

    def test_antes_hay_que_preprocesar(self, serie):
        con_huecos = serie.copy()
        con_huecos.iloc[100:110] = np.nan
        with pytest.raises(ValueError, match="terminar el preprocesado: quedan 10 valores inexistentes"):
            opt.separar_incremental(con_huecos, "14D", "3D", "3D")

    @pytest.mark.parametrize("tamano", ["abc", "0", -5, "0D"])
    def test_tamano_no_valido(self, serie, tamano):
        with pytest.raises(ValueError, match="tamaño|mayor que 0"):
            opt.separar_incremental(serie, tamano, "3D", "3D")

    def test_serie_sin_fechas(self):
        with pytest.raises(TypeError):
            opt.separar_incremental(pd.Series([1.0, 2.0, 3.0]), 1, 1, 1)


# --------------------------------------------------------------------------
# Tarea #46: hiperparámetros y optimización
# --------------------------------------------------------------------------

class TestCandidatos:
    def test_rejilla_con_todas_las_combinaciones(self):
        candidatos = opt.generar_candidatos(ModeloRegresion(), "rejilla")
        assert len(candidatos) == 8
        assert {"learning_rate": 0.1, "max_leaf_nodes": 31, "max_iter": 400} in candidatos

    @pytest.mark.parametrize(
        "modelo, claves",
        [
            (ModeloRegresion("ridge"), {"alpha", "correccion_horas"}),
            (ModeloHoltWinters(), {"dias_ajuste", "tendencia"}),
            (ModeloIngenuoEstacional(), {"temporada"}),
        ],
    )
    def test_cada_modelo_tiene_su_espacio(self, modelo, claves):
        assert set(opt.espacio_busqueda(modelo)) == claves
        assert set(opt.espacio_aleatorio(modelo)) == claves

    def test_aleatoria_reproducible_y_sin_repetir(self):
        primera = opt.generar_candidatos(ModeloRegresion(), "aleatoria", n_aleatorios=5, semilla=3)
        segunda = opt.generar_candidatos(ModeloRegresion(), "aleatoria", n_aleatorios=5, semilla=3)
        assert primera == segunda and len(primera) == 5
        assert all(0.02 <= c["learning_rate"] <= 0.2 and 10 <= c["max_leaf_nodes"] <= 63 for c in primera)
        assert len({tuple(c.items()) for c in primera}) == 5

    def test_metodo_no_valido(self):
        with pytest.raises(ValueError, match="Método de búsqueda no válido"):
            opt.generar_candidatos(ModeloRegresion(), "bayesiana")

    def test_aleatorios_no_validos(self):
        with pytest.raises(ValueError, match="entero mayor que 0"):
            opt.generar_candidatos(ModeloRegresion(), "aleatoria", n_aleatorios=0)

    def test_aplicar_hiperparametros_no_toca_el_original(self):
        original = ModeloRegresion("ridge")
        copia = opt.aplicar_hiperparametros(original, {"alpha": 10.0, "correccion_horas": 0.0})
        assert copia.hiperparametros()["alpha"] == 10.0 and copia.correccion_horas == 0.0
        assert original.hiperparametros()["alpha"] == 1.0 and original.correccion_horas == 6.0

    def test_aplicar_temporada(self):
        copia = opt.aplicar_hiperparametros(ModeloIngenuoEstacional("7D"), {"temporada": "1D"})
        assert copia.temporada == pd.Timedelta("1D")

    def test_hiperparametro_que_no_existe(self):
        with pytest.raises(ValueError, match="no tiene el hiperparámetro 'inventado'"):
            opt.aplicar_hiperparametros(ModeloRegresion(), {"inventado": 1})


@pytest.fixture(scope="module")
def optimizado(incrementos):
    avisos = []
    resultado = opt.optimizar_modelo(
        ModeloIngenuoEstacional("1D"), incrementos, progreso=lambda h, t, texto: avisos.append((h, t, texto))
    )
    return resultado, avisos


class TestOptimizacion:
    def test_elige_la_mejor_configuracion_en_validacion(self, optimizado):
        resultado, _ = optimizado
        # La demanda sintética baja los fines de semana: repetir la semana anterior es exacto.
        assert resultado.mejores_hiperparametros == {"temporada": "7D"}
        assert resultado.candidatos.iloc[0]["Hiperparámetros"] == "temporada=7D"
        assert resultado.metricas_generales["mape"] == pytest.approx(0.0, abs=1e-9)

    def test_metrica_general_es_la_media_del_test_de_los_incrementos(self, optimizado):
        resultado, _ = optimizado
        assert resultado.n_incrementos == 3
        media = resultado.por_incremento["MAPE test (%)"].mean()
        assert resultado.metricas_generales["mape"] == pytest.approx(media)
        assert resultado.resultado.metricas_test["mape"] == pytest.approx(media)

    def test_el_modelo_final_usa_los_datos_mas_recientes(self, optimizado, incrementos):
        final = optimizado[0].resultado
        ultimo = incrementos[-1]
        assert final.periodo_train[1] == ultimo.validacion.index.max()
        assert final.periodo_test == (ultimo.test.index.min(), ultimo.test.index.max())
        assert final.modelo.temporada == pd.Timedelta("7D")

    def test_guarda_como_se_optimizo(self, optimizado):
        info = optimizado[0].resultado.optimizacion
        assert info["metodo_busqueda"] == "Búsqueda en rejilla (Grid Search)"
        assert info["n_incrementos"] == 3 and info["n_candidatos"] == 2
        assert info["mejores_hiperparametros"] == {"temporada": "7D"}
        assert len(info["por_incremento"]) == 3

    def test_avisa_del_progreso_hasta_el_final(self, optimizado):
        _, avisos = optimizado
        assert avisos[-1][0] == avisos[-1][1] == 2 * 3 + 1
        assert avisos[-1][2] == "Optimización terminada."

    def test_regresion_ridge_con_busqueda_aleatoria(self, incrementos):
        resultado = opt.optimizar_modelo(ModeloRegresion("ridge"), incrementos, "aleatoria", n_aleatorios=2)
        assert len(resultado.candidatos) == 2
        assert resultado.resultado.modelo.hiperparametros()["alpha"] == resultado.mejores_hiperparametros["alpha"]
        assert "Búsqueda aleatoria" in opt.resumen_optimizacion(resultado)

    def test_una_configuracion_que_falla_no_para_la_busqueda(self, incrementos, monkeypatch):
        monkeypatch.setattr(opt, "espacio_busqueda", lambda _m: {"dias_ajuste": [1, 2]})
        # dias_ajuste=1 no deja ajustar la estacionalidad diaria y falla; 2 sí funciona.
        resultado = opt.optimizar_modelo(ModeloHoltWinters(), incrementos[:1])
        assert resultado.mejores_hiperparametros == {"dias_ajuste": 2}
        fila = resultado.candidatos.set_index("Hiperparámetros").loc["dias_ajuste=1"]
        assert fila["Error"] and np.isinf(fila["MAPE medio en validación"])

    def test_si_fallan_todas_se_avisa(self, incrementos, monkeypatch):
        monkeypatch.setattr(opt, "espacio_busqueda", lambda _m: {"dias_ajuste": [1]})
        with pytest.raises(RuntimeError, match="No se pudo evaluar ninguna configuración"):
            opt.optimizar_modelo(ModeloHoltWinters(), incrementos[:1])

    @pytest.mark.parametrize(
        "argumentos, mensaje",
        [
            ({"metodo": "bayesiana"}, "Método de búsqueda no válido"),
            ({"metrica": "r2"}, "La métrica tiene que ser"),
        ],
    )
    def test_opciones_no_validas(self, incrementos, argumentos, mensaje):
        with pytest.raises(ValueError, match=mensaje):
            opt.optimizar_modelo(ModeloIngenuoEstacional(), incrementos, **argumentos)

    def test_sin_incrementos(self):
        with pytest.raises(ValueError, match="primero hay que separar"):
            opt.optimizar_modelo(ModeloIngenuoEstacional(), [])

    def test_guardar_y_cargar_el_modelo_optimizado(self, optimizado, tmp_path):
        resultado = optimizado[0].resultado
        for extension in (".joblib", ".pkl"):
            paquete = cargar_modelo(guardar_modelo(resultado, tmp_path / f"optimizado{extension}"))
            assert paquete["optimizacion"]["mejores_hiperparametros"] == {"temporada": "7D"}
            assert paquete["metrica_general"] == pytest.approx(resultado.metricas_test["mape"])
            assert paquete["modelo"].temporada == pd.Timedelta("7D")


class TestPrepararDataset:
    def test_carga_y_preprocesa_con_las_funciones_de_siempre(self, tmp_path):
        ruta = escribir_csv(tmp_path / "actualizado.csv", dias=12)
        texto = ruta.read_text().splitlines()
        texto[5] = texto[5].split(",")[0] + ",,1,1"  # un valor de Real vacío
        ruta.write_text("\n".join(texto) + "\n")
        serie, informe = opt.preparar_dataset(ruta, metodo_inexistentes="mediana")
        assert informe.inexistentes_totales == 1 and informe.metodo_inexistentes == "mediana"
        assert serie.isna().sum() == 0 and len(serie) == 12 * 96

    def test_archivo_que_no_es_csv(self, tmp_path):
        ruta = tmp_path / "datos.txt"
        ruta.write_text("Hora,Real\n")
        with pytest.raises(ValueError, match="extensión .csv"):
            opt.preparar_dataset(ruta)

    def test_columna_que_no_existe(self, tmp_path):
        with pytest.raises(ValueError, match="Falta la columna obligatoria 'Demanda'"):
            opt.preparar_dataset(escribir_csv(tmp_path / "d.csv"), col_objetivo="Demanda")


@pytest.mark.integration
def test_optimizacion_con_el_dataset_del_campus():
    """Separación por defecto y búsqueda en rejilla del Ridge con el dataset de optimización."""
    ruta = DATOS / "Dataset_Optimizacion_Demanda.csv"
    if not ruta.exists():
        pytest.skip("No está el dataset en data/raw")
    serie, informe = opt.preparar_dataset(ruta)
    ventanas = opt.VENTANAS_POR_DEFECTO
    incrementos = opt.separar_incremental(
        serie, ventanas["entrenamiento"], ventanas["validacion"], ventanas["test"], ventanas["avance"]
    )
    assert len(incrementos) == 8 and len(incrementos[0].validacion) == 7 * 288
    resultado = opt.optimizar_modelo(ModeloRegresion("ridge"), incrementos)
    assert len(resultado.candidatos) == 8
    # La configuración elegida no puede ser peor en validación que la de partida (alpha=1, corrección 6 h).
    validacion = resultado.candidatos.set_index("Hiperparámetros")["MAPE medio en validación"]
    assert validacion.iloc[0] <= validacion.loc["alpha=1.0, correccion_horas=6.0"]
    assert resultado.metricas_generales["mape"] < 5
