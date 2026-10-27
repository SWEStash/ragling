"""Sample content: transfer learning (Spanish, TXT)."""

TOPIC = "transfer_learning"
TITLE = "Aprendizaje por transferencia: reutilizar modelos preentrenados"
LANGUAGE = "Spanish"

METADATA = {
    "authors": ["José Núñez Example"],
    "tags": ["transferencia", "ajuste fino", "modelos preentrenados"],
    "published_at": "2020-07-30",
}

BM25_ANCHOR_PHRASES = [
    "aprendizaje por transferencia",
    "congelación de capas",
    "olvido catastrófico",
    "adaptadores de bajo rango",
    "transferencia negativa",
]

SMALL = """El aprendizaje por transferencia aprovecha lo que un modelo aprendió en una tarea para resolver otra. En lugar de empezar con pesos al azar, se parte de una red ya entrenada con muchos datos y se la adapta con pocos. Es la razón por la que un equipo pequeño puede construir un clasificador útil con unos cientos de ejemplos propios.

## Por qué funciona

Las primeras capas de una red de imágenes detectan bordes, texturas y manchas de color. Esos patrones sirven igual para reconocer hojas enfermas que para clasificar piezas de una fábrica. Las últimas capas, en cambio, están atadas a las clases originales y se reemplazan. En texto ocurre algo parecido: un modelo que leyó millones de frases ya distingue sujeto y verbo, sinónimos y tono, aunque nunca haya visto los reclamos de una empresa concreta.

La tarea de partida se llama origen y la nueva se llama destino. Cuanto más se parecen, más se aprovecha lo aprendido.

## Dos maneras de adaptar

La primera es la extracción de características. Se deja fija toda la red y se entrena solo una capa nueva encima. Si la red entrega 2.048 valores por imagen y hay 5 clases, la capa final tiene 2.048 × 5 + 5 = 10.245 parámetros. Con tan pocos pesos, el riesgo de sobreajuste es bajo y el entrenamiento puede hacerse sin una tarjeta gráfica, sobre todo si las características se calculan una vez y se guardan.

La segunda es el ajuste fino. Se actualizan también los pesos originales, con una tasa de aprendizaje pequeña para no borrar lo que ya saben. En modelos de texto son frecuentes valores cercanos a 0,00002, muy por debajo de los que se usan al entrenar desde cero.

Una combinación habitual es la congelación de capas: las primeras quedan fijas y las últimas se ajustan. Primero se entrena la capa nueva y, cuando se estabiliza, se liberan de a poco las anteriores. Si se liberara todo desde el inicio, los errores grandes de la capa nueva, todavía aleatoria, dañarían los pesos preentrenados.

## Cuál conviene

Dos preguntas orientan la decisión: cuántos datos propios hay y cuánto se parecen al origen.

Con pocos datos y tareas parecidas, suele bastar la extracción de características. Con muchos datos y tareas parecidas, el ajuste fino completo da los mejores resultados. Con pocos datos y tareas distintas, es preferible usar capas intermedias, que son menos específicas. Con muchos datos y tareas distintas, vale la pena ajustar toda la red y compararla con una entrenada desde cero.

## Un detalle que se olvida

Los datos nuevos deben prepararse igual que los del origen. Si el modelo recibió imágenes de 224 × 224 con cierta normalización de color, hay que repetir esa normalización. Si recibió texto dividido por un tokenizador concreto, hay que usar el mismo. Un error aquí no produce ningún aviso: el sistema funciona, pero rinde peor de lo que debería.

Antes de invertir en un ajuste costoso, conviene medir una referencia simple, como palabras contadas con un clasificador lineal."""

_MEDIUM_EXTRA = """## Riesgos conocidos

El primero es el olvido catastrófico. Al ajustar un modelo con datos nuevos, puede perder habilidades que tenía. Un modelo bilingüe ajustado solo con textos en inglés puede empeorar en español. Algunas defensas son usar una tasa pequeña, mezclar ejemplos de la tarea anterior o penalizar los cambios en los pesos más importantes para ella, como propone el método EWC, de 2017.

El segundo es la transferencia negativa: el modelo adaptado rinde peor que uno entrenado desde cero con los mismos datos. Aparece cuando origen y destino comparten poco, por ejemplo al pasar de fotografías cotidianas a señales de radar. La única forma de detectarla es entrenar también la referencia sin transferencia y comparar.

El tercero es heredar sesgos. Si los datos de origen representan mal a un grupo, el modelo ajustado puede conservar ese defecto aunque los datos propios sean equilibrados.

## Ajustar pocos parámetros

Un modelo grande ocupa mucha memoria durante el ajuste, porque hay que guardar gradientes y estadísticas de cada peso. Los adaptadores de bajo rango, conocidos por la sigla LoRA y publicados en 2021, dejan fija la matriz original y aprenden una corrección formada por el producto de dos matrices delgadas.

El ahorro es fácil de calcular. Una matriz de 768 × 768 tiene 589.824 pesos. Con rango 8, la corrección usa 2 × 768 × 8 = 12.288, cerca del 2,1 %. Además, los adaptadores se guardan en archivos pequeños: una organización puede mantener un solo modelo base y un adaptador por tarea.

La actualización sigue siendo descenso de gradiente, pero solo sobre esas matrices delgadas. Al terminar, la corrección puede sumarse a la matriz original para que la inferencia no tenga costo adicional.

## Tasas distintas según la profundidad

Como las primeras capas son más generales, necesitan menos cambios. Una estrategia es asignar tasas decrecientes desde la salida hacia la entrada. En un ejemplo ilustrativo con tres bloques, el último usa 0,001, el del medio 0,0001 y el primero 0,00001. La capa nueva, que empieza sin conocimiento, recibe la tasa más alta.

También ayuda detener el proceso a tiempo. Con pocos datos, un ajuste fino suele alcanzar su mejor punto en menos de cinco épocas. Seguir después de ese momento mejora la pérdida de entrenamiento y empeora la de validación.

## Cómo se preentrena un modelo de texto

El preentrenamiento usa señales que ya están en los datos, sin etiquetas humanas. BERT, de 2018, selecciona el 15 % de las piezas de texto para predecirlas. De ellas, el 80 % se cambia por una marca especial, el 10 % por otra pieza al azar y el 10 % queda igual. Los modelos generativos usan otra señal: predecir la pieza que sigue a partir de las anteriores.

En imágenes se puede enseñar al modelo que dos recortes de una misma foto deben tener representaciones cercanas. En todos los casos, la etapa cara se hace una vez y muchos proyectos la reutilizan.

## Evaluar la transferencia

Una comparación justa incluye tres alternativas: una referencia simple, el modelo con capas fijas y el modelo con ajuste fino. Las tres deben usar la misma partición de datos. Además, conviene repetir con distintas cantidades de ejemplos, digamos 100, 300 y 1.000. Si la ventaja del ajuste desaparece al llegar a 1.000, quizás un modelo más barato sea suficiente."""

_LARGE_EXTRA = """## Adaptar el dominio antes de la tarea

Cuando el vocabulario del destino es muy particular, como el de informes médicos o contratos, puede añadirse una etapa intermedia. Se continúa el preentrenamiento con textos sin etiquetar de ese dominio y después se realiza el ajuste con los ejemplos etiquetados. Es útil porque los textos sin etiquetar abundan y las etiquetas escasean.

La etapa intermedia tiene un costo y no siempre se justifica. Una prueba rápida consiste en medir cuántas piezas necesita el tokenizador para las palabras del dominio. Si un término frecuente se divide en seis fragmentos, es probable que el modelo lo conozca poco.

## Cambio de distribución

Puede suceder que la tarea sea la misma y cambien los datos. Un detector entrenado con fotos de día falla de noche; un clasificador de reseñas de hoteles se equivoca con reseñas de herramientas. Esta situación se llama cambio de dominio. Entre las respuestas posibles están reunir unos pocos ejemplos del nuevo entorno, aumentar los datos con variaciones realistas o dar más peso a los ejemplos de origen que se parecen al destino.

La validación debe reflejar el destino. Medir con datos del origen produce una cifra alta y engañosa. Aunque sean pocos, 200 ejemplos reales del entorno final valen más que 10.000 del entorno anterior para decidir si el sistema está listo.

## Destilar un modelo grande

La destilación, difundida en 2015, entrena un modelo pequeño para imitar a uno grande. El pequeño aprende de las probabilidades completas y no solo de la clase correcta. Que un gato se confunda a veces con un zorro, y casi nunca con un camión, es información valiosa.

Una temperatura suaviza esas probabilidades. Con puntajes ilustrativos de 4, 2 y 0, la temperatura 1 da 0,87, 0,12 y 0,02 tras redondear. Con temperatura 4, los valores pasan a 0,51, 0,31 y 0,19, y las diferencias entre las clases minoritarias se vuelven visibles para el modelo pequeño.

El resultado puede funcionar en un teléfono o en un servidor sin tarjeta gráfica. La pérdida de calidad depende de cuánto se reduzca el tamaño y de la variedad de los datos usados para imitar. También hay que revisar las condiciones de uso del modelo grande, porque algunas restringen el empleo de sus respuestas para entrenar otros modelos.

## Reducir la memoria

La precisión numérica define buena parte del costo. Un modelo de 7.000 millones de parámetros en 16 bits ocupa unos 14 GB solo en pesos. En 4 bits ocupa cerca de 3,5 GB. QLoRA, presentado en 2023, combina las dos ideas: guarda el modelo base en 4 bits y entrena adaptadores pequeños en mayor precisión. De esa manera, el ajuste cabe en una sola tarjeta de gama media.

La cuantización puede afectar más a unas tareas que a otras. Conviene medir la calidad después de cuantizar, con los mismos casos que se usarán para aprobar el despliegue.

## Aprender sin ajustar pesos

Los modelos de lenguaje grandes permiten otra forma de reutilización: describir la tarea en la instrucción. Sin ejemplos se habla de cero muestras; con unos pocos ejemplos dentro de la instrucción, de pocas muestras. No hay entrenamiento, los cambios son inmediatos y no se modifica ningún parámetro.

El costo aparece en cada consulta. Si los ejemplos ocupan 800 piezas y se atienden 10.000 consultas diarias, son 8 millones de piezas adicionales por día. A partir de cierto volumen, un modelo pequeño con ajuste fino puede resultar más económico que una instrucción larga.

Tampoco conviene usar el ajuste fino para enseñar datos que cambian con frecuencia. Precios, horarios o reglamentos se actualizan mejor en una base de documentos que el sistema consulta antes de responder. El ajuste es más apropiado para fijar un formato, un tono o un criterio de clasificación.

## Aprender varias tareas a la vez

En el aprendizaje multitarea, una misma red comparte sus capas iniciales y tiene una salida por tarea. Detectar el idioma, el tema y el tono de un mensaje son tareas relacionadas que se ayudan entre sí. Hay que equilibrar las pérdidas: si una tarea produce valores diez veces mayores, dominará el entrenamiento y las otras apenas aprenderán.

A diferencia de la transferencia clásica, aquí no existe un orden entre origen y destino. Todas las tareas aprenden al mismo tiempo y se evalúan por separado.

## Lista de control

Antes de publicar un modelo adaptado conviene comprobar algunos puntos. La licencia del modelo base debe permitir el uso previsto, incluido el comercial si corresponde. La versión exacta del modelo base tiene que quedar registrada, ya que un adaptador no sirve con otra versión. Los datos propios no deben contener información personal innecesaria, porque una red puede memorizar fragmentos.

También hay que comprobar que el conjunto de prueba no formara parte del preentrenamiento. Los conjuntos públicos muy conocidos suelen estar en la web y, por lo tanto, en los datos de origen. Una colección propia y reciente ofrece una medida más creíble.

Por último, se recomienda guardar la referencia simple junto al modelo final. Si dentro de un año el entorno cambia, esa referencia mostrará si el modelo complejo todavía se gana su lugar."""

MEDIUM = SMALL + "\n\n" + _MEDIUM_EXTRA
LARGE = MEDIUM + "\n\n" + _LARGE_EXTRA
