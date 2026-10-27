"""Sample content: gradient descent and optimizers (Spanish, HTML)."""

TOPIC = "gradient_descent"
TITLE = "Descenso de gradiente y optimización de modelos"
LANGUAGE = "Spanish"

METADATA = {
    "authors": ["Example Author Seven", "Example Author Eight"],
    "tags": ["optimización", "redes neuronales", "entrenamiento"],
    "published_at": "2019-11-08",
}

BM25_ANCHOR_PHRASES = [
    "descenso de gradiente",
    "minilotes aleatorios",
    "momento de Nesterov",
    "recorte de gradiente",
    "learning rate warmup",
]

SMALL = """Entrenar un modelo consiste en buscar los parámetros que hacen pequeño el error. El descenso de gradiente es el método más usado para esa búsqueda: calcula en qué dirección crece la función de pérdida y da un paso en sentido contrario. Repetido miles de veces, ese gesto simple alcanza para ajustar desde una recta hasta una red con millones de pesos.

## La regla básica

La actualización se escribe w ← w − η · g, donde w es el parámetro, g es la derivada de la pérdida respecto de w y η es la tasa de aprendizaje. Tomemos un ejemplo ilustrativo: la pérdida (w − 3)², con valor inicial w = 0 y η = 0,1. La derivada es 2(w − 3), que en el inicio vale −6. El primer paso lleva w a 0,6; el segundo, a 1,08; el tercero, a 1,464. Cada paso reduce la distancia al óptimo en un 20 %, por lo que el avance es rápido al principio y lento al final.

## El tamaño del paso

La tasa de aprendizaje es el ajuste más delicado. En el mismo ejemplo, con η = 1 el parámetro salta de 0 a 6 y vuelve a 0, sin acercarse nunca a 3. Con η = 1,1 cada salto es un 20 % más largo que el anterior y el proceso diverge. Con η = 0,001 no hay peligro, pero hacen falta miles de pasos para recorrer lo que antes tomaba unas decenas.

Una curva de pérdida que sube o que se llena de valores no numéricos suele indicar pasos demasiado grandes. Una curva que baja casi en línea recta y muy despacio sugiere pasos demasiado cortos. Conviene probar valores separados por factores de 3 o de 10, por ejemplo 0,1, 0,03, 0,01 y 0,003.

## Lote completo, un ejemplo o algo intermedio

La versión por lote completo recorre todos los datos antes de cada actualización: la dirección es exacta, pero cada paso sale caro. La versión estocástica pura usa un solo ejemplo, con pasos baratos y muy ruidosos. En la práctica se trabaja con minilotes aleatorios de entre 32 y 512 ejemplos, que aprovechan bien el hardware y dan una dirección razonable.

Una época es una pasada por todo el conjunto de entrenamiento. Con 10.000 ejemplos y lotes de 100, cada época tiene 100 actualizaciones, y 20 épocas suman 2.000. Es importante mezclar los datos antes de cada época: si los ejemplos llegan ordenados por clase, el modelo oscila entre una clase y otra.

El ruido de los lotes no es solo un defecto. También puede ayudar a salir de zonas planas en las que la derivada exacta es casi nula.

## Preparar los datos

Si una columna va de 0 a 1 y otra de 0 a 100.000, la superficie de pérdida se vuelve un valle largo y estrecho, y el método avanza en zigzag. Estandarizar las columnas redondea ese valle y permite usar pasos mayores. Es una mejora casi gratuita, y debe calcularse solo con los datos de entrenamiento."""

_MEDIUM_EXTRA = """## Un paso completo con dos parámetros

Veamos una recta y = w·x + b con tres puntos ilustrativos: (1, 2), (2, 4) y (3, 6). Partimos de w = 0 y b = 0 y usamos el error cuadrático medio. Las predicciones son todas cero, así que la derivada respecto de w es −(2/3)(1·2 + 2·4 + 3·6) = −18,67 y la derivada respecto de b es −(2/3)(2 + 4 + 6) = −8. Con η = 0,05, los nuevos valores son w = 0,93 y b = 0,40. El error medio baja de 18,67 a unos 3,76 en una sola actualización.

En una red con muchas capas, la retropropagación obtiene todas las derivadas con la regla de la cadena, desde la salida hacia la entrada. Su costo es comparable a unas pocas pasadas hacia adelante, sin importar cuántos parámetros haya. Esa eficiencia es lo que hace viable el entrenamiento de modelos grandes.

## Memoria de los pasos anteriores

El método con momento guarda un promedio acumulado de los gradientes y se mueve según esa velocidad. Las componentes que cambian de signo se cancelan y las que apuntan siempre al mismo lado se refuerzan. Con un coeficiente de 0,9 y un gradiente constante, el paso efectivo termina siendo 10 veces mayor que el original.

El momento de Nesterov introduce una corrección: primero se adelanta en la dirección de la velocidad y mide el gradiente en ese punto anticipado. De ese modo puede frenar antes de pasarse del mínimo. En problemas convexos y suaves su garantía de convergencia mejora la del método simple; en redes profundas la ventaja suele ser moderada.

## Pasos distintos para cada parámetro

Los métodos adaptativos ajustan la escala de cada parámetro. RMSProp divide el gradiente por la raíz de un promedio de sus cuadrados recientes. Adam, publicado en 2014, combina esa idea con el momento. Sus valores habituales son 0,9 para el primer promedio, 0,999 para el segundo y 10⁻⁸ como constante de estabilidad. Como ambos promedios empiezan en cero, Adam corrige ese sesgo durante los primeros pasos.

Adam funciona bien con pocos ajustes y es una opción inicial sensata. El método estocástico con momento puede generalizar igual o mejor en visión por computadora, aunque exige más cuidado con la tasa.

## Cambiar la tasa durante el entrenamiento

Mantener fija la tasa casi nunca es lo mejor. Los pasos largos ayudan al comienzo y los cortos permiten asentarse al final. Dos planes comunes son dividir la tasa por 10 en momentos fijados de antemano y reducirla suavemente siguiendo media onda de coseno.

En modelos grandes se agrega un calentamiento inicial, conocido como learning rate warmup: la tasa sube desde casi cero hasta su valor máximo. Si el máximo es 0,001 y el calentamiento lineal dura 1.000 pasos, en el paso 250 la tasa vale 0,00025. Así se evitan movimientos bruscos mientras las estadísticas del optimizador todavía son poco confiables.

## Controlar gradientes explosivos

A veces un lote produce un gradiente enorme que arruina el progreso de horas. El recorte de gradiente fija una norma máxima y, cuando se supera, reduce el vector sin cambiar su dirección. Si el gradiente es (3, 4), su norma es 5; con un límite de 1 se convierte en (0,6, 0,8). Es una práctica habitual en redes recurrentes y en modelos de lenguaje.

El recorte es una red de seguridad, no una cura. Si se activa en casi todos los pasos, probablemente la tasa es excesiva o hay datos mal preparados."""

_LARGE_EXTRA = """## La forma de la superficie

En una función convexa todo mínimo local es también global, y con pasos adecuados el método llega a él. La regresión lineal y la logística están en ese grupo. Las redes neuronales no: su superficie tiene mesetas, barrancos y muchos puntos con derivada nula.

En espacios de muchas dimensiones, gran parte de esos puntos son puntos de silla, donde la pérdida sube en unas direcciones y baja en otras. Para que un punto sea mínimo, debe subir en todas a la vez, algo poco probable cuando hay miles de direcciones. El riesgo principal, entonces, no es caer en un mal mínimo sino perder tiempo en una zona casi plana.

El número de condición resume cuán alargado es el valle: compara la curvatura mayor con la menor. Si vale 1, la superficie es redonda y el avance es directo. Si vale 100, la dirección empinada obliga a usar pasos cortos y la dirección suave avanza con mucha lentitud. La estandarización, la normalización por capas y el momento atacan esa misma dificultad por caminos distintos.

## Lotes grandes y memoria limitada

El error de muestreo del gradiente disminuye con la raíz cuadrada del tamaño del lote. Pasar de 64 a 256 ejemplos cuadruplica el cálculo y solo reduce el ruido a la mitad. Por eso existe un punto a partir del cual agrandar el lote deja de ser rentable.

Cuando se aumenta el lote, una regla práctica es aumentar la tasa en la misma proporción: si el lote se duplica, también se duplica la tasa. La regla falla con lotes muy grandes y suele necesitar un calentamiento previo.

Si la memoria no alcanza para el lote deseado, se pueden acumular gradientes. Cuatro lotes de 16 ejemplos, con sus gradientes promediados antes de actualizar, equivalen a un lote de 64. La equivalencia no es exacta si hay normalización por lotes, porque sus estadísticas se calculan sobre 16 ejemplos.

## Regularizar sin confundir

La penalización L2 suma a la pérdida el cuadrado de los pesos y los empuja hacia cero. En el método estocástico simple, eso equivale a encoger los pesos un poco en cada paso. En Adam la equivalencia se rompe, porque la penalización también queda dividida por el promedio de los cuadrados. AdamW, propuesto en 2017, separa ambas operaciones: primero el ajuste adaptativo y, aparte, el encogimiento directo.

Detener el entrenamiento a tiempo es otra forma de regularizar. Se vigila la pérdida de validación y se conserva la mejor versión. Con una paciencia de 5 épocas, el proceso termina cuando pasan 5 épocas seguidas sin mejora.

## Verificar las derivadas

Quien escribe una operación propia debería comprobar su derivada con diferencias centradas: (f(w + ε) − f(w − ε)) / (2ε). Para f(w) = w² en w = 3 y con ε = 0,01, el cálculo da (9,0601 − 8,9401) / 0,02 = 6, que coincide con el valor exacto. La prueba es lenta, ya que evalúa la función dos veces por parámetro, de modo que se usa solo con redes pequeñas y con números de doble precisión.

Otra prueba barata consiste en entrenar con muy pocos ejemplos. Un modelo correcto debe llevar la pérdida casi a cero con diez datos. Si no lo logra, hay un error en el código, en las etiquetas o en la función de pérdida.

## Métodos de segundo orden

El método de Newton usa también la curvatura. En una función cuadrática llega al mínimo en un solo paso, sin elegir una tasa. El obstáculo es el tamaño: la matriz de segundas derivadas de un modelo con un millón de parámetros tiene un billón de elementos, es decir, 10¹². Variantes como L-BFGS aproximan esa información con unos pocos vectores y son útiles en problemas medianos sin ruido de muestreo.

Para redes grandes, los métodos de primer orden siguen siendo la opción dominante porque cada paso es barato y toleran bien el ruido.

## Diagnóstico rápido

Conviene registrar cuatro señales: pérdida de entrenamiento, pérdida de validación, norma del gradiente y tasa vigente. Juntas permiten reconocer los casos típicos.

Si la pérdida de entrenamiento no baja, se prueba una tasa menor, se revisan las etiquetas y se confirma que los parámetros realmente se actualizan. Si baja en entrenamiento y sube en validación, hay sobreajuste y sirven más datos o más regularización. Si aparecen saltos aislados, se buscan lotes con valores extremos. Si la norma del gradiente es casi cero en las primeras capas, la señal se está perdiendo en el camino y convienen otra inicialización, otra activación o conexiones de atajo.

También importa la semilla aleatoria. Dos ejecuciones idénticas salvo por la semilla pueden diferir en varias décimas, así que una mejora pequeña debe repetirse con al menos tres semillas antes de celebrarla.

## Presupuesto de cómputo

Buscar ajustes consume más recursos que el entrenamiento final. Una estrategia económica es probar muchas combinaciones durante pocas épocas, descartar la mitad peor y continuar con las restantes. Con 16 combinaciones, bastan cuatro rondas de descarte para quedarse con una. El orden de importancia suele ser claro: primero la tasa, después el tamaño del lote y el plan de reducción, y al final los coeficientes internos del optimizador, que rara vez justifican una búsqueda propia."""

MEDIUM = SMALL + "\n\n" + _MEDIUM_EXTRA
LARGE = MEDIUM + "\n\n" + _LARGE_EXTRA

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    body {{ font-family: sans-serif; max-width: 760px; margin: 2rem auto; padding: 0 1rem; line-height: 1.6; color: #1f2933; }}
    h1 {{ color: #12507b; }}
    h2 {{ color: #1d6f9f; margin-top: 1.6rem; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  {body}
</body>
</html>
"""
