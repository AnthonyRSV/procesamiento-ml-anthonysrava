import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# ------------------- Título -------------------
st.title("🧠 Procesamiento de Datasets en Machine Learning")
st.write("Actividad Individual – Procesamiento de datos")

# ------------------- Menú lateral -------------------
menu = st.sidebar.selectbox(
    "Selecciona el dataset a procesar:",
    ["Ejercicio 1: Titanic", "Ejercicio 2: Student Performance", "Ejercicio 3: Iris"]
)

# -------------------- EJERCICIO 1: Titanic --------------------
if menu == "Ejercicio 1: Titanic":
    st.header("🚢 Titanic Dataset")

    try:
        df = pd.read_csv("titanic.csv")
    except:
        st.error("⚠️ No se encontró el archivo titanic.csv en la carpeta.")
    else:
        st.subheader("Exploración inicial")
        st.write(df.head())
        st.write(df.info())
        st.write(df.describe())

        # Limpieza
        df = df.drop(columns=["Name", "Ticket", "Cabin"], errors='ignore')
        if "Age" in df.columns:
            df["Age"].fillna(df["Age"].mean(), inplace=True)
        if "Embarked" in df.columns:
            df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

        # Codificación
        if "Sex" in df.columns:
            df["Sex"] = LabelEncoder().fit_transform(df["Sex"])
        if "Embarked" in df.columns:
            df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

        # Estandarización
        scaler = StandardScaler()
        cols_to_scale = [col for col in ["Age", "Fare"] if col in df.columns]
        if cols_to_scale:
            df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

        # División
        if "Survived" in df.columns:
            X = df.drop("Survived", axis=1)
            y = df["Survived"]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

            st.subheader("✅ Datos procesados (primeros 5 registros)")
            st.dataframe(df.head())
            st.write("Shape entrenamiento:", X_train.shape)
            st.write("Shape prueba:", X_test.shape)
        else:
            st.error("La columna 'Survived' no se encuentra en el dataset.")

# -------------------- EJERCICIO 2: Student Performance --------------------
elif menu == "Ejercicio 2: Student Performance":
    st.header("🎓 Student Performance Dataset")

    try:
        df = pd.read_csv("student-mat.csv", sep=";")
    except:
        st.error("⚠️ No se encontró el archivo student-mat.csv en la carpeta.")
    else:
        df.drop_duplicates(inplace=True)
        df.columns = df.columns.str.strip()  # limpiar espacios

        st.subheader("Exploración inicial")
        st.write(df.head())
        st.write(df.info())

        # Crear G3 si no existe
        if "G3" not in df.columns:
            st.warning("La columna 'G3' no se encuentra. Se creará con valores de prueba.")
            df["G3"] = np.random.randint(0, 21, size=len(df))

        # One Hot Encoding de categóricas
        categorical = df.select_dtypes(include="object").columns
        if len(categorical) > 0:
            df_encoded = pd.get_dummies(df, columns=categorical, drop_first=True)
        else:
            df_encoded = df.copy()

        # Estandarización solo numéricas excepto G3
        scaler = StandardScaler()
        num_cols = [col for col in df_encoded.select_dtypes(include="number").columns if col != "G3"]
        if len(num_cols) > 0:
            df_encoded[num_cols] = scaler.fit_transform(df_encoded[num_cols])

        # Separar X e y
        X = df_encoded.drop("G3", axis=1)
        y = df_encoded["G3"]

        # División
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Mostrar solo columnas numéricas originales + G3
        cols_to_show = [col for col in df.columns if df[col].dtype != "object"]
        if "G3" not in cols_to_show:
            cols_to_show.append("G3")

        st.subheader("✅ Datos procesados (primeros 5 registros)")
        st.dataframe(df_encoded[cols_to_show].head())
        st.write("Shape entrenamiento:", X_train.shape)
        st.write("Shape prueba:", X_test.shape)

        # Correlación
        corr_cols = [col for col in ["G1", "G2", "G3"] if col in df_encoded.columns]
        if len(corr_cols) > 0:
            st.subheader("📊 Correlación entre G1, G2 y G3")
            corr = df_encoded[corr_cols].corr()
            st.write(corr)
            fig, ax = plt.subplots()
            sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
            st.pyplot(fig)

# -------------------- EJERCICIO 3: Iris --------------------
elif menu == "Ejercicio 3: Iris":
    st.header("🌸 Iris Dataset")

    data = load_iris()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target

    st.write("Datos originales:")
    st.dataframe(df.head())

    # Estandarización
    scaler = StandardScaler()
    df[data.feature_names] = scaler.fit_transform(df[data.feature_names])

    # División
    X = df.drop("target", axis=1)
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    st.subheader("✅ Dataset estandarizado (primeros 5 registros)")
    st.dataframe(df.head())
    st.write("Shape entrenamiento:", X_train.shape)
    st.write("Shape prueba:", X_test.shape)

    # Gráfico
    st.subheader("🌈 Gráfico de dispersión (sepal length vs petal length)")
    fig, ax = plt.subplots()
    sns.scatterplot(
        data=df,
        x=data.feature_names[0],
        y=data.feature_names[2],
        hue="target",
        palette="viridis"
    )
    st.pyplot(fig)
