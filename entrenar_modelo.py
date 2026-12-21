# Proyecto final - Introducción a la Inteligencia Artificial (IACD202)
# Predicción temprana del riesgo de deserción universitaria
# Autora: Mamani Arrosquipa, Naxhielly Paola - UNA Puno

import glob
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score



def buscar_archivo():
    # Busca en la carpeta cualquier archivo .csv o .xlsx que tenga "dropout" en el nombre
    # (funciona con "Dropout intentions data.xlsx" o "Dropout_intentions_data.csv")
    for ruta in sorted(glob.glob("*.csv") + glob.glob("*.xlsx")):
        if "dropout" in ruta.lower():
            return ruta
    raise FileNotFoundError("No se encontró el archivo de Dropout (.csv o .xlsx) en la carpeta del proyecto")


ARCHIVO = buscar_archivo()
HOJA = "clean_data"
VARIABLES = ["expectance", "commitment", "value", "internal_control"]
OBJETIVO = "desercion"


def cargar_datos():
    # Se leen las columnas necesarias y se quitan los registros incompletos
    if ARCHIVO.lower().endswith(".csv"):
        datos = pd.read_csv(ARCHIVO)
    else:
        datos = pd.read_excel(ARCHIVO, sheet_name=HOJA)
    datos = datos[VARIABLES + [OBJETIVO]].dropna()
    # Riesgo bajo = 0 (valores 1 y 2), riesgo alto = 1 (valores de 3 a 7)
    datos["riesgo"] = (datos[OBJETIVO] >= 3).astype(int)
    return datos


def crear_modelos():
    modelos = {
        "Regresión Logística": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "Regresión Logística balanceada": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Árbol de Decisión": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=42),
    }
    return modelos


def comparar_modelos(datos):
    X = datos[VARIABLES]
    y = datos["riesgo"]

    # 80 % entrenamiento y 20 % prueba, manteniendo la proporción de cada clase
    X_ent, X_prueba, y_ent, y_prueba = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    filas = []
    entrenados = {}

    for nombre, modelo in crear_modelos().items():
        # Validación cruzada de 5 partes sobre el 80 % de entrenamiento
        cv = cross_validate(modelo, X_ent, y_ent, cv=validacion,
                            scoring=["accuracy", "f1_macro"])
        modelo.fit(X_ent, y_ent)
        pred = modelo.predict(X_prueba)
        prob = modelo.predict_proba(X_prueba)[:, 1]
        filas.append({
            "Modelo": nombre,
            "Exactitud (validación cruzada)": cv["test_accuracy"].mean(),
            "F1 macro (validación cruzada)": cv["test_f1_macro"].mean(),
            "Exactitud (prueba)": accuracy_score(y_prueba, pred),
            "F1 macro (prueba)": f1_score(y_prueba, pred, average="macro"),
            "Recall riesgo alto (prueba)": recall_score(y_prueba, pred, pos_label=1),
            "AUC-ROC (prueba)": roc_auc_score(y_prueba, prob),
        })
        entrenados[nombre] = modelo

    tabla = pd.DataFrame(filas)
    return tabla, entrenados, X_prueba, y_prueba


if __name__ == "__main__":
    datos = cargar_datos()
    print("Registros válidos:", len(datos))
    print(datos["riesgo"].value_counts())
    tabla, modelos, X_prueba, y_prueba = comparar_modelos(datos)
    print(tabla.round(3).to_string(index=False))
