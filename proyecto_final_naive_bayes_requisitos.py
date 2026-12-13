# -*- coding: utf-8 -*-
"""
Proyecto Final: Clasificación Automática de Requisitos de Software con Naive Bayes

## 1. Importación de bibliotecas y semilla aleatoria

Bibliotecas importadas que usaremos:
- pandas: sirve para el manejo de tablas.
- numpy: sirve para los cálculos matemáticos.
- matplotlib: sirve para la generación de gráficas.
- nltk: lista de palabras vacías (stop words) y lematizador para inglés.
- scikit-learn: vectorización Bag of Words (CountVectorizer), modelo MultinomialNB,
  Pipeline, partición estratificada, validación cruzada y métricas de evaluación.
- gradio: interfaz gráfica web para clasificar nuevos requisitos.

Dependencias: instalar previamente con `pip install -r requirements.txt`
(pandas, numpy, matplotlib, scikit-learn, nltk, gradio).

El RANDOM_STATE = 42 se fija para que los experimentos sean reproducibles en un futuro.
"""

# Carga el módulo del sistema operativo, nos servirá para algunas operaciones más
# adelante.
import os
# Sirve para cargar el módulo de expresiones regulares, nos sirve para borrar
# signos de puntuación en la limpieza de requisitos
import re
# Es un manejador de tablas como Excel en Python
import pandas as pd
# Carga numpy que nos sirve para operaciones matemáticas y arreglos.
import numpy as np
# Carga el módulo de gráficas
import matplotlib.pyplot as plt

# Carga una biblioteca encargada de trabajar con lenguaje humano
import nltk
# Importa una lista de "palabras vacías" con tal de quitarlas más adelante
from nltk.corpus import stopwords
# Importa un lematizador basado en diccionario de WordNet, nos sirve para reducir
# las palabras a su forma base más adelante
from nltk.stem import WordNetLemmatizer

# Trae tres herramientas de partición y validación
# train_test_split: Divide los datos en 80% entrenamiento y 20% prueba
# StratifiedKFold: Divide el entrenamiento en 5 bloques iguales manteniendo proporciones
# cross_validate: Ejecuta automáticamente la validación cruzada y calcula varias métricas a la vez
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate

# Importa el vectorizador de conteo de palabras (Bag of Words), convierte cada
# requisito de texto a una fila de números para que el Naive Bayes lo pueda procesar
from sklearn.feature_extraction.text import CountVectorizer
# Importa el algoritmo Naive Bayes
from sklearn.naive_bayes import MultinomialNB
# Importa el contenedor que encadena pasos en orden
from sklearn.pipeline import Pipeline
# Importa las funciones de calificación y visualización de errores
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)

# Importa la librería para la interfaz gráfica (instalar con: pip install gradio)
import gradio as gr

# Es la semilla fija para garantizar reproducibilidad en particiones y experimentos
RANDOM_STATE = 42

# Descarga silenciosa de recursos de NLTK (para stop words y lematización en inglés)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# Extrae la lista de stop words y las convierte en un set para que sea más rápido consultarlo
STOP_WORDS_EN = set(stopwords.words('english'))
# Instancia un objeto lematizador en memoria para poder llamarlo después
lemmatizer = WordNetLemmatizer()

print("Bibliotecas cargadas correctamente.")


"""## 2. Carga del conjunto de datos y Análisis Exploratorio (EDA)

En este bloque cargamos el conjunto de datos descargado de Kaggle, este tiene 2 archivos llamados nfr.txt (556 registros) y test.txt (70 registros).

Lo que hacemos primero es unir estos dos archivos para que ambos tengan una consistencia en sus tipos de requisitos, teniendo al final 626 registros en total, luego limpiamos duplicados e inconsistencias, para ya por último hacer la partición necesaria de entrenamiento 80% y prueba 20%.
"""

# Crea una lista con el nombre de los archivos obtenidos de la página de Kaggle
archivos_requeridos = ['nfr.txt', 'test.txt']
# Recorre cada nombre de la lista para verificar que estos realmente existan en
# la carpeta del proyecto
faltantes = [a for a in archivos_requeridos if not os.path.exists(a)]

# En caso de que haga falta al menos un archivo, muestra un error claro
if faltantes:
    raise FileNotFoundError(
        f"No se encontraron {faltantes} en la carpeta actual. "
        "Coloca 'nfr.txt' y 'test.txt' junto a este script."
    )


def cargar_requisitos(ruta_archivo):
    """Lee un archivo con formato 'ETIQUETA:Texto' separando únicamente en el primer ':'."""
    registros = []
    lineas_vacias = 0
    lineas_invalidas = 0

    # Abre el archivo en modo lectura, reemplaza cualquier carácter dañado en
    # vez de pararse
    with open(ruta_archivo, 'r', encoding='utf-8', errors='replace') as f:
        # Recorre el archivo renglón por renglón, quita espacios en blanco y saltos de línea
        for linea in f:
            linea = linea.strip()
            if not linea:
                lineas_vacias += 1
                continue
            if ':' not in linea:
                lineas_invalidas += 1
                continue
            # split(':', 1) asegura cortar SOLO en el primer ':'
            etiqueta_orig, texto = linea.split(':', 1)
            # Agrega un nuevo elemento al final de la lista de registros y ese
            # elemento es un diccionario que representa una fila con 3 columnas
            registros.append({
                'archivo_origen': ruta_archivo,
                'etiqueta_original': etiqueta_orig.strip(),
                'texto_original': texto.strip()
            })
    # Transforma la lista de diccionarios en una tabla de pandas y
    # devuelve 3 cosas: la tabla y 2 contadores.
    return pd.DataFrame(registros), lineas_vacias, lineas_invalidas


# Ejecuta la función cargar_requisitos y asigna los datos a las 3 variables
# definidas aquí
df_nfr, vac_nfr, inv_nfr = cargar_requisitos('nfr.txt')
df_test_orig, vac_test, inv_test = cargar_requisitos('test.txt')

# Unimos ambos archivos en un solo DataFrame
df = pd.concat([df_nfr, df_test_orig], ignore_index=True)

# Creamos la etiqueta binaria: Funcional (1) si etiqueta_original == 'F', No Funcional (0) en caso contrario
# Crea columnas para la tabla y poder identificarlas por un humano fácilmente.
df['clase'] = np.where(df['etiqueta_original'] == 'F', 'Funcional', 'No Funcional')
df['etiqueta'] = np.where(df['etiqueta_original'] == 'F', 1, 0)
df['num_palabras'] = df['texto_original'].apply(lambda x: len(x.split()))

# Cuenta cuántas veces aparece un carácter corrupto en cada fila
num_corruptos = int(df['texto_original'].str.count('\ufffd').sum())

# Imprime en pantalla información importante
print(f"Registros en nfr.txt  : {len(df_nfr)} (vacías: {vac_nfr}, inválidas: {inv_nfr})")
print(f"Registros en test.txt : {len(df_test_orig)} (vacías: {vac_test}, inválidas: {inv_test})")
print(f"Total combinado       : {len(df)} registros")
print("Valores nulos         :", df[['etiqueta_original', 'texto_original']].isnull().sum().to_dict())
print(f"Caracteres corruptos (U+FFFD) detectados: {num_corruptos}")
print("\nLongitud de los requisitos (en palabras):")
print(df['num_palabras'].describe().round(2))

print("\nDistribución de las 12 categorías originales:")
# Cuenta cuántas veces aparece cada una de las 12 categorías originales y luego arma una mini tabla
dist_orig = df['etiqueta_original'].value_counts()
print(pd.DataFrame({
    'Registros': dist_orig,
    'Porcentaje (%)': (dist_orig / len(df) * 100).round(2)
}))

print("\nDistribución binaria (Funcional vs. No Funcional):")
# Cuenta cuántas veces aparece cada una de las 2 clases binarias seleccionadas
# (Funcional y No Funcional) y las plasma en una tabla
dist_bin = df['clase'].value_counts()
print(pd.DataFrame({
    'Registros': dist_bin,
    'Porcentaje (%)': (dist_bin / len(df) * 100).round(2)
}))

# Selecciona 4 columnas y muestra las primeras 8 filas de la tabla
print("\nPrimeros 8 registros cargados:")
print(df[['archivo_origen', 'etiqueta_original', 'clase', 'texto_original']].head(8))

# Crea una figura completa dividida en 1 fila y 2 columnas de gráfica
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# Gráfica 1: 12 categorías originales
colores_orig = ['#2b6cb0' if c == 'F' else '#718096' for c in dist_orig.index]
axes[0].barh(dist_orig.index[::-1], dist_orig.values[::-1], color=colores_orig[::-1])
axes[0].set_title('Distribución de las 12 categorías originales')
axes[0].set_xlabel('Número de requisitos')
axes[0].set_ylabel('Etiqueta original')
for i, v in enumerate(dist_orig.values[::-1]):
    axes[0].text(v + 3, i, str(v), va='center', fontsize=9)

# Gráfica 2: Clases binarias
barras = axes[1].bar(dist_bin.index, dist_bin.values, color=['#4a5568', '#2b6cb0'], width=0.5)
axes[1].set_title('Distribución binaria (Funcional vs. No Funcional)')
axes[1].set_ylabel('Número de requisitos')
axes[1].set_ylim(0, dist_bin.max() * 1.18)
for barra in barras:
    h = barra.get_height()
    pct = h / len(df) * 100
    axes[1].text(barra.get_x() + barra.get_width() / 2, h + 8,
                 f'{int(h)} ({pct:.1f}%)', ha='center', fontweight='bold')

plt.tight_layout()
# Muestra la imagen final en una ventana gráfica
plt.show()


"""## 3. Limpieza de texto, eliminación de duplicados e inconsistencias

Antes de dividir los datos, aplicamos una limpieza básica:
1. Eliminar caracteres corruptos de codificación (U+FFFD, el símbolo de reemplazo de apóstrofes/comillas dañados).
2. Convertir todo a minúsculas.
3. Quitar signos de puntuación (conservando letras y números, ya que cifras como 5 seconds o 99% son pistas valiosas para requisitos no funcionales).
4. Normalizar espacios múltiples.
5. Detectar y eliminar inconsistencias (el mismo texto etiquetado a la vez como Funcional y No Funcional) y duplicados exactos.
"""


# Es una función de limpieza que se le debe aplicar a cada requisito individualmente
def limpiar_texto(texto):
    """Normaliza un requisito: quita caracteres corruptos, pasa a minúsculas y limpia puntuación."""
    texto = texto.replace('\ufffd', ' ')
    texto = texto.lower()
    texto = re.sub(r'[^a-z0-9\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto


# Aplica la función anterior a cada uno de los registros y guarda el resultado en "texto_limpio"
df['texto_limpio'] = df['texto_original'].apply(limpiar_texto)

# 1. Detectar inconsistencias: mismo texto limpio con más de una clase binaria distinta
# Se encarga de verificar que los requisitos no aparezcan en las 2 categorías, solo en una
clases_por_texto = df.groupby('texto_limpio')['etiqueta'].nunique()
# Guarda esos textos repetidos en una lista
textos_inconsistentes = clases_por_texto[clases_por_texto > 1].index.tolist()

# Imprime cuántas inconsistencias se encontraron y las muestra en una tabla si es que hay
print(f"\nTextos con etiquetas contradictorias (inconsistencias): {len(textos_inconsistentes)}")
if textos_inconsistentes:
    print(df[df['texto_limpio'].isin(textos_inconsistentes)][
        ['archivo_origen', 'etiqueta_original', 'clase', 'texto_original']
    ])

# Eliminamos todos los registros contradictorios para evitar ruido en entrenamiento y prueba
df_sin_inconsistencias = df[~df['texto_limpio'].isin(textos_inconsistentes)].copy()

# 2. Detectar y eliminar duplicados exactos (conservando la primera aparición)
# Busca los requisitos repetidos y marca las copias encontradas con keep=False
duplicados = df_sin_inconsistencias[df_sin_inconsistencias.duplicated(subset=['texto_limpio'], keep=False)]
# Con base en lo anterior, marca la primera como la que se debe dejar y valida cuántas se van a borrar
num_dup_eliminar = int(df_sin_inconsistencias.duplicated(subset=['texto_limpio'], keep='first').sum())
# Muestra cuántos duplicados se van a eliminar
print(f"\nFilas duplicadas exactas que se eliminarán: {num_dup_eliminar}")
if len(duplicados) > 0:
    print(duplicados[['archivo_origen', 'etiqueta_original', 'clase', 'texto_original']])

df_limpio = df_sin_inconsistencias.drop_duplicates(subset=['texto_limpio'], keep='first').reset_index(drop=True)

# Imprime el comparativo entre el total original contra el total limpio
print(f"\nTotal original : {len(df)}")
print(f"Total limpio   : {len(df_limpio)} registros únicos y consistentes")
print("Distribución final tras limpieza:")
dist_final = df_limpio['clase'].value_counts()
print(pd.DataFrame({
    'Registros': dist_final,
    'Porcentaje (%)': (dist_final / len(df_limpio) * 100).round(2)
}))

# Muestra las primeras 5 filas comparando lado a lado el texto original y el limpio
print("\nEjemplos de antes y después de la limpieza:")
print(df_limpio[['clase', 'texto_original', 'texto_limpio']].head(5))


# Es una función que recibe un requisito ya limpio y devuelve una lista de palabras clave ya normalizadas
def tokenizar_y_lematizar(texto):
    """Tokeniza, elimina stop words en inglés y aplica lematización con WordNet."""
    # Convierte las palabras normales de una oración en palabras individuales
    tokens = re.findall(r'\b[a-z0-9]{2,}\b', texto)
    # Si la palabra está en la lista de palabras vacías, la descarta y las
    # palabras que sobrevivieron a eso se transforman a su forma base
    return [lemmatizer.lemmatize(tok) for tok in tokens if tok not in STOP_WORDS_EN]


# Prueba rápida de la función sobre el primer requisito
ejemplo = df_limpio.loc[0, 'texto_limpio']
print("\nTexto limpio :", ejemplo)
print("Lematizado   :", tokenizar_y_lematizar(ejemplo))


"""## 4. Separación en Entrenamiento (80 %) y Prueba (20 %)

Dividimos los 622 requisitos limpios de forma estratificada para mantener exactamente la misma proporción de requisitos Funcionales (más o menos 40.7 %) y No Funcionales (más o menos 59.3 %) en ambas particiones.

Realizamos una prevención de fuga de información ya que el conjunto de prueba (X_test, y_test) no se utilizará para construir el vocabulario ni para elegir hiperparámetros; queda reservado exclusivamente para la evaluación final en la Sección 6.
"""

# Llama a train_test_split para partir la tabla df_limpio en dos tablas nuevas:
# train_df y test_df
train_df, test_df = train_test_split(
    df_limpio,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=df_limpio['etiqueta']
)

# Las mayúsculas son los datos de entrada y las minúsculas son los datos de salida
X_train = train_df['texto_limpio']
y_train = train_df['etiqueta']
X_test = test_df['texto_limpio']
y_test = test_df['etiqueta']

# Imprime cuántos requisitos quedaron en cada conjunto y su porcentaje
print(f"\nEntrenamiento : {len(X_train)} requisitos ({len(X_train)/len(df_limpio)*100:.1f} %)")
print(f"Prueba        : {len(X_test)} requisitos ({len(X_test)/len(df_limpio)*100:.1f} %)")
# Imprime y comprueba que stratify funcionó bien y ambas particiones tienen prácticamente la misma proporción de clases
print("\nDistribución en entrenamiento:", y_train.map({0: 'No Funcional', 1: 'Funcional'}).value_counts().to_dict())
print("Distribución en prueba       :", y_test.map({0: 'No Funcional', 1: 'Funcional'}).value_counts().to_dict())


"""## 5. Diseño y ejecución de experimentos (Validación Cruzada Estratificada 5-Fold)

Para analizar cómo influyen el preprocesamiento, la representación Bag of Words y el suavizado alpha de Naive Bayes, ejecutamos 8 configuraciones experimentales (E1–E8) bajo las mismas 5 particiones estratificadas aplicadas únicamente sobre el conjunto de entrenamiento X_train.

Cada experimento está encapsulado en un Pipeline, lo que garantiza que el vocabulario de CountVectorizer se ajuste por separado en cada fold de entrenamiento sin fuga de datos.

También guardamos el puntaje en entrenamiento en F1_macro_train para compararlo con validación F1_macro_val y analizar si existen indicios de sobreajuste.
"""

# Crea una regla de validación cruzada estratificada de 5 bloques y baraja los
# 497 requisitos de X_train con la semilla fija y los divide en 5 partes iguales
# conservando la proporción de clases
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Realizamos diferentes experimentos que se nos pide en la especificación del proyecto
experimentos = {
    # Del experimento E1 al E4 cambiamos el valor de alpha por diferentes valores
    'E1: BoW básico | alpha=1.0 (Baseline)': Pipeline([
        ('vectorizador', CountVectorizer(ngram_range=(1, 1))),
        ('clasificador', MultinomialNB(alpha=1.0))
    ]),
    'E2: BoW básico | alpha=0.5': Pipeline([
        ('vectorizador', CountVectorizer(ngram_range=(1, 1))),
        ('clasificador', MultinomialNB(alpha=0.5))
    ]),
    'E3: BoW básico | alpha=0.1': Pipeline([
        ('vectorizador', CountVectorizer(ngram_range=(1, 1))),
        ('clasificador', MultinomialNB(alpha=0.1))
    ]),
    'E4: BoW básico | alpha=2.0': Pipeline([
        ('vectorizador', CountVectorizer(ngram_range=(1, 1))),
        ('clasificador', MultinomialNB(alpha=2.0))
    ]),
    # Del E5 al E6 eliminamos palabras vacías en inglés
    'E5: BoW sin stop words | alpha=1.0': Pipeline([
        ('vectorizador', CountVectorizer(ngram_range=(1, 1), stop_words='english')),
        ('clasificador', MultinomialNB(alpha=1.0))
    ]),
    'E6: BoW sin stop words | alpha=0.5': Pipeline([
        ('vectorizador', CountVectorizer(ngram_range=(1, 1), stop_words='english')),
        ('clasificador', MultinomialNB(alpha=0.5))
    ]),
    # En E7 probamos la función "tokenizar_y_lematizar" para
    # ver si al unificar los plurales y singulares mejora el desempeño
    'E7: BoW sin stop words + Lematización | alpha=1.0': Pipeline([
        ('vectorizador', CountVectorizer(tokenizer=tokenizar_y_lematizar, token_pattern=None)),
        ('clasificador', MultinomialNB(alpha=1.0))
    ]),
    # Para el E8 usamos unigramas y bigramas "ngram_range=(1,2)" para incluir
    # palabras sueltas y pares de palabras consecutivas a diferencia de las otras pruebas (1,1)
    'E8: BoW (1,2)-gramas sin stop words | alpha=0.5': Pipeline([
        ('vectorizador', CountVectorizer(ngram_range=(1, 2), stop_words='english')),
        ('clasificador', MultinomialNB(alpha=0.5))
    ]),
}

# Indica a cross_validate las 4 calificaciones que queremos calcular en cada prueba
metricas_cv = {
    'accuracy': 'accuracy',
    'precision_macro': 'precision_macro',
    'recall_macro': 'recall_macro',
    'f1_macro': 'f1_macro'
}

# Crea una lista vacía filas_exp y recorre 1 por 1 cada uno de los 8 experimentos
filas_exp = []
for nombre, pipe in experimentos.items():
    res = cross_validate(
        pipe, X_train, y_train,
        cv=cv,
        scoring=metricas_cv,
        return_train_score=True
    )
    # Para cada experimento guarda una fila resumen con la información calculada
    filas_exp.append({
        'Experimento': nombre,
        'Accuracy_val': res['test_accuracy'].mean(),
        'Accuracy_std': res['test_accuracy'].std(),
        'Precision_macro_val': res['test_precision_macro'].mean(),
        'Recall_macro_val': res['test_recall_macro'].mean(),
        'F1_macro_val': res['test_f1_macro'].mean(),
        'F1_macro_std': res['test_f1_macro'].std(),
        'F1_macro_train': res['train_f1_macro'].mean(),
        'Brecha_overfit': res['train_f1_macro'].mean() - res['test_f1_macro'].mean()
    })

# Convierte la lista de resultados en un DataFrame y la ordena de mayor a menor
tabla_exp = pd.DataFrame(filas_exp).sort_values('F1_macro_val', ascending=False).reset_index(drop=True)
# Muestra la tabla formateada a 4 decimales en consola
print("\nResultados comparativos de los experimentos (Validación Cruzada 5-Fold):")
print(tabla_exp.round(4).to_string(index=False))

# Toma el nombre del experimento de la primera fila y lo toma como modelo
# seleccionado para entrenar en la siguiente sección
mejor_nombre = tabla_exp.loc[0, 'Experimento']
print(f"\nConfiguración seleccionada por mejor F1-macro en validación cruzada:\n>>> {mejor_nombre}")

# Gráfica comparativa de los experimentos (para la sección de Resultados del artículo)
# Crea una copia ordenada de tabla_exp de menor a mayor
tabla_plot = tabla_exp.sort_values('F1_macro_val', ascending=True)
# Genera las 8 coordenadas numéricas verticales y así tenemos un carril
# horizontal por cada experimento
y_pos = np.arange(len(tabla_plot))

# Se dibujan los pares de barras Accuracy y F1-macro
fig, ax = plt.subplots(figsize=(10, 5))
# Por cada experimento realizado se dibujan 2 barras horizontales
ax.barh(y_pos - 0.18, tabla_plot['Accuracy_val'], height=0.35, label='Accuracy (CV)', color='#63b3ed')
ax.barh(y_pos + 0.18, tabla_plot['F1_macro_val'], height=0.35, label='F1-macro (CV)', color='#2b6cb0')

# Reemplaza los números del eje vertical para que muestren texto
ax.set_yticks(y_pos)
ax.set_yticklabels(tabla_plot['Experimento'])
# Coloca el nombre de la gráfica
ax.set_xlabel('Puntaje promedio (Validación Cruzada 5-Fold)')
ax.set_title('Comparación de configuraciones experimentales con Naive Bayes')
# Busca la calificación más baja de toda la tabla y ajusta el inicio del eje horizontal un poco antes
min_val = min(tabla_plot['Accuracy_val'].min(), tabla_plot['F1_macro_val'].min())
ax.set_xlim(max(0.0, min_val - 0.08), 1.02)
# Muestra el cuadro de leyenda en la parte inferior derecha
ax.legend(loc='lower right')

# Recorre los 8 experimentos sincronizados
for i, (acc, f1) in enumerate(zip(tabla_plot['Accuracy_val'], tabla_plot['F1_macro_val'])):
    # Escribe el número exacto con 3 decimales a la derecha de cada barra
    ax.text(acc + 0.004, i - 0.18, f'{acc:.3f}', va='center', fontsize=8.5)
    ax.text(f1 + 0.004, i + 0.18, f'{f1:.3f}', va='center', fontsize=8.5, fontweight='bold')
# Acomoda los márgenes
plt.tight_layout()
# Muestra la gráfica
plt.show()


"""## 6. Entrenamiento del modelo ganador y evaluación final en Prueba

Entrenamos la configuración ganadora usando todo el conjunto de entrenamiento X_train, y_train y la evaluamos una única vez sobre el conjunto de prueba independiente X_test, y_test.

Al final reporto:
- Accuracy (métrica global)
- F1-macro
- Precision
- Recall
- F1-score
- Support
- Matriz de confusión identificando TN, FP, FN y TP.
"""

# Recupera del diccionario el pipeline que ganó la validación cruzada
modelo_final = experimentos[mejor_nombre]
# Entrena al pipeline usando los requisitos de entrenamiento
modelo_final.fit(X_train, y_train)

# Pasa los requisitos de prueba al pipeline y predice qué requisito es
# funcional y cuál no funcional
y_pred = modelo_final.predict(X_test)
# Devuelve la probabilidad estimada para cada uno de los requisitos de prueba
y_prob = modelo_final.predict_proba(X_test)

# Entra a la primera pieza del pipeline y vocabulary_ que contiene todos los términos aprendidos.
vocab_size = len(modelo_final.named_steps['vectorizador'].vocabulary_)
print(f"\nModelo final : {mejor_nombre}")
print(f"Vocabulario aprendido (solo de entrenamiento): {vocab_size} términos\n")

# Tabla de métricas globales
# Compara las respuestas reales contra las predicciones del modelo y calcula las 4 métricas globales
metricas_globales = pd.DataFrame({
    'Métrica': ['Accuracy', 'F1-macro', 'Precision-macro', 'Recall-macro'],
    'Valor': [
        accuracy_score(y_test, y_pred),
        f1_score(y_test, y_pred, average='macro', zero_division=0),
        precision_score(y_test, y_pred, average='macro', zero_division=0),
        recall_score(y_test, y_pred, average='macro', zero_division=0)
    ]
})
# Muestra la minitabla formateada con 4 decimales en consola
print(metricas_globales.round(4).to_string(index=False))

# Reporte completo por clase (Precision, Recall, F1-score, Support)
# Imprime la tabla exacta que contiene todas las métricas
print("\nReporte de clasificación por clase (conjunto de prueba):")
print(classification_report(
    y_test, y_pred,
    target_names=['No Funcional', 'Funcional'],
    digits=4,
    zero_division=0
))

# Matriz de confusión
# Calcula la matriz 2x2 de aciertos y errores fijados en orden
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
# Dibuja la matriz de confusión como una gráfica de colores y coloca nombres legibles
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ConfusionMatrixDisplay(cm, display_labels=['No Funcional', 'Funcional']).plot(
    cmap='Blues', values_format='d', ax=ax
)
# Agrega el título
plt.title('Matriz de confusión — Conjunto de prueba')
plt.show()

# Acomoda la matriz 2x2 en 4 números con un orden de lectura de
# arriba hacia abajo y de izquierda a derecha
tn, fp, fn, tp = cm.ravel()
print(f"TN (No Funcional correcto)                  : {tn}")
print(f"FP (No Funcional predicho como Funcional)   : {fp}")
print(f"FN (Funcional predicho como No Funcional)   : {fn}")
print(f"TP (Funcional correcto)                     : {tp}")


"""## 7. Análisis de errores

Esta sección nos ayuda a generar evidencia para las secciones de resultados y discusión del artículo:
1. Muestra qué requisitos del conjunto de prueba fueron clasificados incorrectamente y a qué subcategoría original (US, O, SE, PE, F, etc.) pertenecían.
2. Muestra ejemplos de requisitos clasificados correctamente.
"""

# Construye una nueva tabla con 125 filas juntando 6 columnas lado a lado
resultados_prueba = pd.DataFrame({
    'requisito': test_df['texto_original'].to_numpy(),
    'etiqueta_original': test_df['etiqueta_original'].to_numpy(),
    'real': np.where(y_test.to_numpy() == 1, 'Funcional', 'No Funcional'),
    'prediccion': np.where(y_pred == 1, 'Funcional', 'No Funcional'),
    'prob_no_funcional': np.round(y_prob[:, 0], 4),
    'prob_funcional': np.round(y_prob[:, 1], 4)
})
# Compara fila por fila si la clase coincide con la predicha guardando True o
# False en la columna llamada correcto
resultados_prueba['correcto'] = resultados_prueba['real'] == resultados_prueba['prediccion']

# Selecciona solo las filas donde "correcto" es falso
errores = resultados_prueba[~resultados_prueba['correcto']].reset_index(drop=True)
# Selecciona las filas donde "correcto" es verdad
aciertos = resultados_prueba[resultados_prueba['correcto']].reset_index(drop=True)

# Imprime un resumen rápido de la salida
print(f"\nTotal en prueba : {len(resultados_prueba)}")
print(f"Aciertos        : {len(aciertos)}")
print(f"Errores         : {len(errores)}")

print("\nSubcategorías originales que presentaron errores de clasificación:")
print(errores['etiqueta_original'].value_counts().to_frame('Cantidad de errores'))

print("\nRequisitos clasificados INCORRECTAMENTE:")
# Muestra la tabla completa de los requisitos donde falló el modelo
print(errores.to_string())

print("\nEjemplos de requisitos clasificados CORRECTAMENTE:")
# Muestra los primeros 8 requisitos clasificados correctamente
print(aciertos.head(8).to_string())


"""## 8. Prototipo interactivo con Gradio

Usando esta interfaz de usuario web podemos ingresar requisitos (únicamente en inglés) y ver a qué categoría pertenece y las probabilidades que el Naive Bayes estima para ellas.
"""


# Función para predecir requisito, recibe el texto que el usuario escribió
def predecir_requisito_ui(texto_requisito):
    # Esta parte verifica que el usuario escribió algo antes de presionar el botón
    # de submit y le manda un aviso
    if not texto_requisito or not texto_requisito.strip():
        return "Por favor escribe un requisito.", {"No Funcional": 0.0, "Funcional": 0.0}
    # Pasa el texto que el usuario escribió para limpiarlo
    texto_proc = limpiar_texto(texto_requisito)
    # Le pide al modelo ganador la clase y las probabilidades
    pred = modelo_final.predict([texto_proc])[0]
    probs = modelo_final.predict_proba([texto_proc])[0]
    # Traduce 1 o 0 a un texto claro al usuario
    categoria = "Funcional (F)" if pred == 1 else "No Funcional (NF)"
    # Arma un diccionario con el nombre de cada clase y su probabilidad
    probabilidades = {
        "Funcional (F)": float(probs[1]),
        "No Funcional (NF)": float(probs[0])
    }
    # Devuelve 2 cosas, una para cada caja de salida de la interfaz
    return categoria, probabilidades


# Ensambla la aplicación web conectando cada parte
interfaz = gr.Interface(
    # Indica qué función correr al presionar submit
    fn=predecir_requisito_ui,
    # Crea la caja de texto de entrada
    inputs=gr.Textbox(
        lines=3,
        label="Requisito de software (en inglés)",
        placeholder="Ejemplo: The system shall allow students to register for courses online."
    ),
    # Define las 2 salidas en el mismo orden que el return
    outputs=[
        gr.Textbox(label="Categoría predicha"),
        gr.Label(label="Probabilidades estimadas por categoría")
    ],
    title="Clasificador Automático de Requisitos de Software (Naive Bayes)",
    description="Introduce un requisito de software en lenguaje natural (inglés) para clasificarlo como Funcional o No Funcional."
)

if __name__ == '__main__':
    interfaz.launch()
