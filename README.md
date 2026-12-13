Este es nuestro proyecto final de la experiencia educativa Inteligencia Artificial. Implementa un clasificador de requisitos de software usando el algoritmo Naive Bayes Multinomial, con validación cruzada estratificada.

Acceso al conjunto de datos:

Se utilizó el Software Requirements Dataset, que descargamos y está disponible públicamente en Kaggle:
https://www.kaggle.com/datasets/iamsouvik/software-requirements-dataset

Para facilitar el uso, los archivos nfr.txt y test.txt ya están incluidos en este repositorio. 

Instrucciones para la ejecución en Google Colab con el archivo .ipynb

No requiere instalar nada:

1. Entra a Google Colab desde el navegador.
2. Abre el notebook presionando en la parte de arriba a la izquierda "Archivo"
3. Luego presionas "Subir cuaderno" 
4. Luego otra vez en la barra lateral izquierda de Google Colab, abre el panel "Archivos y sube los archivos "nfr.txt" y "test.txt".
5. En el menú superior selecciona "Entorno de ejecución" y después "Ejecutar todas".
6. Al finalizar, las tablas, gráficas y la matriz de confusión aparecerán debajo de cada celda, y la última sección instalará "gradio" y lanzará el "prototipo interactivo" directamente en el cuaderno.

Instrucciones para la ejecución local en Python puro usando Visual Studio Code

Requisitos previos:
1. Python 3.10 o superior instalado en el sistema.
2. Tener Visual Studio Code con la extensión oficial Python.
3. Conexión a internet la primera vez para instalar las dependencias.

Pasos de ejecución:

1. Primero hay que descargar el repositorio desde GitHub haciendo clic en "Code" y luego "Download ZIP", luego descomprimes la carpeta.
2. Como segundo parao hay que abrir la carpeta completa en VS Code, para esto ve a "Archivo" luego a "Abrir carpeta" y selecciona la carpeta que acabas de descomprimir (es importante que se abra toda la carpeta y no solo el archivo, esto ya que se necesita de los archivos .txt que están en la carpeta).
3. Como tercer paro debes abrir la terminal integrada de VS Code, vas al menú superior "Terminal" y luego a "Nueva terminal".
5. Ahora instalamos las dependencias con el siguiente comando "pip install -r requirements.txt"
6. Ahora vamos con la ejecutar el programa, para esto debes hacer clic en el botón de arriba a la derecha que dice "Run python file" o ejecutando este comando desde la terminal "python proyecto_final_naive_bayes_requisitos.py"
7. Para la visualización de los resultados:
   - Las tablas de análisis exploratorio, los resultados de los 8 experimentos, el reporte de clasificación por clase y el análisis de errores se imprimirán en la terminal de VS Code.
   - Las 3 gráficas se abrirán en ventanas emergentes. Recuerda que se debe cerrar cada ventana de gráfica para que el script continúe con la siguiente sección.
   - Al finalizar, Gradio mostrará una dirección local en la terminal. Mantén presionada la tecla "Ctrl" y haz clic sobre el enlace para abrir el prototipo interactivo en tu navegador.
   - Para cerrar el servidor de Gradio cuando termines, presiona "Ctrl + C" en la terminal.
