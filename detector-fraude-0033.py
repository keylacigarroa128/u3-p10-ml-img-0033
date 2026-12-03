
## Keyla Paola NC = 0033 | Fecha 3/dic/2026
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

print("--- Paso 2: Simulación del Dataset de Calidad de Manzanas ---")
os.makedirs("datos", exist_ok=True)
np.random.seed(42)
# Datos originales de las manzanas
datos_manzanas_cv = {
    "Fruta_ID": [f"FRU-{i:03d}" for i in range(1, 13)],
    "Porcentaje_Color_Rojo": [88, 92, 25, 30, 85, 90, 87, 94, 22, 28, 20, 32],
    "Manchas_Oscuras_Px": [10, 15, 450, 520, 12, 8, 18, 14, 480, 550, 420, 500],
    "Etiqueta": [1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1]
}
df = pd.DataFrame(datos_manzanas_cv)
# Guardamos el dataset
df.to_csv("datos/manzanas.csv", index=False)

print("\n--- RESUMEN DE ETIQUETAS INICIALES ---")
print(
    df["Etiqueta"].value_counts().rename({
        -1: "Sin Etiquetar (-1)",
        0: "Rechazo (0)",
        1: "Exportación (1)"
    })
)
print("\n--- Paso 3: Escalado de Características ---")

# Seleccionamos las características de las manzanas
X = df[["Porcentaje_Color_Rojo", "Manchas_Oscuras_Px"]]
y_semi = df["Etiqueta"]

# Aplicamos escalado
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

print("Características escaladas correctamente.")

print("\n--- Paso 4: Configuración y Entrenamiento Semisupervisado ---")

# 1. Definimos el algoritmo base
modelo_base = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 2. Configuramos el modelo semisupervisado
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 3. Entrenamos con las 4 manzanas etiquetadas
# y las 8 manzanas sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# 4. Obtenemos las predicciones finales
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)

# 5. Convertimos los resultados a nombres
df["Estado_Final"] = df["Prediccion_Final"].map({
    0: "RECHAZO",
    1: "EXPORTACIÓN"
})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")

print(df["Estado_Final"].value_counts())

print("\n--- MANZANAS CLASIFICADAS AUTOMÁTICAMENTE ---")

print(
    df[df["Etiqueta"] == -1][
        ["Fruta_ID", "Porcentaje_Color_Rojo",
         "Manchas_Oscuras_Px", "Estado_Final"]
    ]
)

print("\n--- TABLA COMPLETA DE RESULTADOS ---")
print(df)

# Guardamos los resultados
df.to_csv("datos/resultados_manzanas.csv", index=False)

print("\nArchivos guardados correctamente en la carpeta datos.")

print("\n--- Paso 5: Visualización de Resultados (Antes vs. Después) ---")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Gráfica 1: Datos iniciales
sns.scatterplot(
    data=df,
    x="Porcentaje_Color_Rojo",
    y="Manchas_Oscuras_Px",
    hue="Etiqueta",
    palette={
        -1: "lightgray",
        0: "crimson",
        1: "limegreen"
    },
    s=130,
    ax=axes[0]
)

axes[0].set_title(
    "1. Datos Iniciales (Manzanas Etiquetadas y Sin Etiquetar) 0033"
)
axes[0].set_xlabel("Porcentaje de Color Rojo (%)")
axes[0].set_ylabel("Manchas Oscuras (Píxeles)")
axes[0].legend(
    title="Etiqueta",
    labels=["Sin etiquetar", "Rechazo", "Exportación"]
)

# Gráfica 2: Resultados del modelo semisupervisado
sns.scatterplot(
    data=df,
    x="Porcentaje_Color_Rojo",
    y="Manchas_Oscuras_Px",
    hue="Estado_Final",
    palette={
        "EXPORTACIÓN": "limegreen",
        "RECHAZO": "crimson"
    },
    s=130,
    ax=axes[1]
)

axes[1].set_title(
    "2. Resultado Semisupervisado (Clasificación de Manzanas) 0033"
)
axes[1].set_xlabel("Porcentaje de Color Rojo (%)")
axes[1].set_ylabel("Manchas Oscuras (Píxeles)")

plt.tight_layout()
plt.show()

print("\nKeyla Paola NC = 0033 | Fecha 3/dic/2026")
print("--- FIN DEL EJERCICIO No. 12 ---")
