# Aplicativo web del proyecto final - Introducción a la Inteligencia Artificial
# Predicción temprana del riesgo de deserción universitaria
# Autora: Mamani Arrosquipa, Naxhielly Paola - UNA Puno

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from entrenar_modelo import cargar_datos, comparar_modelos, VARIABLES, ARCHIVO

st.set_page_config(page_title="Riesgo de deserción", page_icon="🎓")


@st.cache_resource
def preparar():
    datos = cargar_datos()
    tabla, modelos, X_prueba, y_prueba = comparar_modelos(datos)
    return datos, tabla, modelos, X_prueba, y_prueba


datos, tabla, modelos, X_prueba, y_prueba = preparar()

# Se usa el modelo con mejor F1 macro en validación cruzada
mejor = tabla.sort_values("F1 macro (validación cruzada)", ascending=False).iloc[0]["Modelo"]

st.title("🎓 Predicción temprana del riesgo de deserción")
if "SIMULADO" in ARCHIVO.upper():
    st.warning("Estás usando un archivo de datos SIMULADOS, solo para pruebas. Los resultados no son reales.")
st.write("Prototipo académico de Introducción a la Inteligencia Artificial (UNA Puno). "
         "Ingresa los valores de las cuatro variables y el modelo estima si el "
         "estudiante tiene riesgo bajo o alto de abandonar sus estudios.")

pestana1, pestana2, pestana3 = st.tabs(["Predicción", "Rendimiento del modelo", "Acerca del proyecto"])

with pestana1:
    st.subheader("Datos del estudiante")
    valores = {}
    for var in VARIABLES:
        minimo = float(datos[var].min())
        maximo = float(datos[var].max())
        promedio = float(datos[var].mean())
        valores[var] = st.slider(var, minimo, maximo, round(promedio, 1), 0.1)

    if st.button("Calcular riesgo"):
        entrada = pd.DataFrame([valores])
        prob = modelos[mejor].predict_proba(entrada)[0][1]
        if prob >= 0.5:
            st.error(f"Riesgo ALTO de deserción (probabilidad estimada: {prob:.1%})")
        else:
            st.success(f"Riesgo BAJO de deserción (probabilidad de riesgo alto: {prob:.1%})")
        st.progress(float(prob))
        st.caption("Este resultado es una ayuda para tutores y orientadores. "
                   "No reemplaza la evaluación de una persona.")

with pestana2:
    st.subheader("Comparación de modelos")
    st.write(f"Modelo usado en el aplicativo: **{mejor}**")
    st.dataframe(tabla.set_index("Modelo").round(3))

    st.subheader("Matriz de confusión (datos de prueba)")
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_estimator(
        modelos[mejor], X_prueba, y_prueba,
        display_labels=["Riesgo bajo", "Riesgo alto"], cmap="Purples", ax=ax)
    st.pyplot(fig)

    st.subheader("Influencia de cada variable (Regresión Logística)")
    regresion = modelos["Regresión Logística"][-1]
    coef = pd.Series(regresion.coef_[0], index=VARIABLES)
    st.bar_chart(coef)
    st.caption("Coeficientes sobre variables estandarizadas: si es positivo, al subir la variable "
               "aumenta el riesgo; si es negativo, disminuye.")

with pestana3:
    st.write(f"Registros válidos utilizados: **{len(datos)}**")
    st.write("Riesgo bajo: valores 1 y 2 de la variable *desercion*. "
             "Riesgo alto: valores de 3 a 7.")
    st.write("No se guardan ni se piden datos personales: solo se usan las cuatro variables numéricas.")
