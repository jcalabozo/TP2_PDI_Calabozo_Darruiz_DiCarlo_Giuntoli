## Problema 1: Detección y clasificación de monedas y dados

### Descripción del problema

La imagen `monedas.jpg` muestra monedas de distinto valor y tamaño y dos dados sobre un tapete de intensidad no uniforme. La consigna pide:

- **A)** Segmentar automáticamente las monedas y los dados.
- **B)** Clasificar los distintos tipos de monedas y contarlas.
- **C)** Determinar el valor de la cara superior de cada dado y contarlos.

La solución está en `src/problema1_monedas_dados.py`. El script recorre las etapas en orden, y en cada una imprime sus resultados, muestra la figura en pantalla y la guarda en `resultados/problema1/`. El informe sigue el mismo orden: las secciones 1.2 y 1.3 analizan el fondo y prueban un umbral global y el top-hat, que se descartan; las secciones 1.4 a 1.6 resuelven el ítem A; la 1.7, el B, y la 1.8, el C. El diagrama siguiente resume el camino que sí se usa: la técnica de cada paso, para qué se usa y lo que da en esta imagen.

<!--raw-typst
#let paso(titulo, detalle) = box(stroke: 0.6pt, radius: 3pt, inset: (x: 6pt, y: 3pt), width: 100%)[#strong(titulo) · #text(size: 8pt, detalle)]
#let resultado(titulo, detalle) = box(stroke: 0.6pt, radius: 3pt, inset: (x: 6pt, y: 3pt), width: 100%)[#strong(titulo) \ #text(size: 8pt, detalle)]
#let punta = polygon(fill: black, (0pt, 0pt), (6pt, 0pt), (3pt, 4.5pt))
#let flecha = block(width: 100%, height: 9pt)[#place(top + center, line(angle: 90deg, length: 5pt, stroke: 0.6pt)) #place(bottom + center, punta)]
#let rama(condicion) = box(width: 100%, height: 17pt)[#place(top + center, line(angle: 90deg, length: 13pt, stroke: 0.6pt)) #place(bottom + center, punta) #place(horizon + left, dx: 50% + 6pt, text(size: 8pt, fill: gray.darken(40%), condicion))]
#align(center, block(width: 94%, breakable: false)[
  #set par(justify: false, spacing: 2pt, leading: 0.45em)
  #set block(spacing: 2pt)
  #set text(size: 9pt)
  #set align(center)
  #show raw.where(block: false): it => text(font: ("Consolas", "DejaVu Sans Mono"), size: 7.5pt, it.text)
  #paso[Imagen en grises][`cv2.cvtColor`: los pasos siguientes trabajan con la intensidad]
  #flecha
  #paso[Suavizado gaussiano][`cv2.GaussianBlur`: atenúa el ruido para que no genere bordes]
  #flecha
  #paso[Detección de bordes][`cv2.Canny`: marca los contornos, que no dependen del gradiente del tapete]
  #flecha
  #block(stroke: (paint: gray, dash: "dashed"), radius: 4pt, inset: 5pt, width: 100%)[
    #text(size: 8pt, fill: gray.darken(40%))[Máscara de los objetos]
    #paso[Dilatación][`cv2.dilate`: cierra los cortes de los contornos]
    #flecha
    #paso[Relleno de huecos][`imfillhole`: rellena el interior de cada contorno cerrado]
    #flecha
    #paso[Erosión][`cv2.erode`: devuelve a los objetos su tamaño]
    #flecha
    #paso[Apertura][`cv2.morphologyEx`: borra las manchas del tapete y separa dos monedas que quedaban unidas]
    #text(size: 8pt)[Resultado: 19 objetos, uno por moneda o dado]
  ]
  #flecha
  #paso[Factor de forma (ítem A)][contorno, área y perímetro: #box[ρ = 4πA/P²] da 1 en un círculo y 0,785 en un cuadrado]
  #stack(spacing: 0pt,
    box(width: 0pt, height: 6pt, place(top + center, line(angle: 90deg, length: 6pt, stroke: 0.6pt))),
    line(length: 50% + 4pt, stroke: 0.6pt),
    grid(columns: (1fr, 1fr), column-gutter: 8pt, rama[ρ de 0,8 o más: 17 monedas], rama[ρ menor a 0,8: 2 dados]))
  #grid(columns: (1fr, 1fr), column-gutter: 8pt,
    resultado[Tipo de moneda (ítem B)][cada valor tiene otro tamaño: se ordenan por área y un salto de más del 10 % empieza otro tipo \ Resultado: 9 de 10 centavos, 5 de 1 peso y 3 de 50 centavos],
    resultado[Valor del dado (ítem C)][los puntos son huecos oscuros en la cara blanca (Otsu y `RETR_CCOMP`); cuenta los de más del 2 % del dado, para dejar afuera el ruido y los de las caras laterales \ Resultado: 5 y 3])
])
-->

Usa dos funciones de la cátedra: `imfillhole`, la versión con `cv2.floodFill` del rellenado de huecos de la Unidad 6, e `imshow`, de la Unidad 3. A `imshow` se le cambiaron dos cosas: por defecto dibuja en la figura actual y sin barra de color, porque las figuras tienen varios paneles, y muestra las imágenes de 8 bits con el rango completo, de 0 a 255, para que matplotlib no reescale el contraste. La única función propia es `contar_regiones`, que cuenta las regiones (componentes conexas) de una máscara con `cv2.connectedComponents`.

### Análisis de la imagen

Antes de segmentar, el script mide el nivel de gris del tapete en los bordes izquierdo y derecho de la imagen, donde no hay objetos, y prueba un umbral global con el método de Otsu, que elige el umbral que minimiza la varianza intraclase, es decir, el que mejor separa el histograma en dos grupos:

```text
Tamaño: 3871 x 2681 píxeles
Gris medio de las 100 columnas de la izquierda: 52
Gris medio de las 100 columnas de la derecha: 171
Umbral de Otsu sobre toda la imagen: 115
```

El tapete pasa de un gris medio de 52 a la izquierda a 171 a la derecha, así que ocupa casi todo el rango del histograma (Figura 1) y no forma un grupo de grises separado del de los objetos. Otsu pone el umbral en 115, y la máscara resultante separa la mitad derecha del tapete de la izquierda. Además, las monedas de la derecha quedan más oscuras que su fondo: en la máscara se ven negras sobre blanco.

![Imagen original, histograma de grises y umbral de Otsu sobre toda la imagen.](../resultados/problema1/01_fondo_y_otsu.png)

Un umbral único no sirve, porque el mismo nivel de gris es fondo de un lado de la imagen y moneda del otro.

### Intento con top-hat

Cuando el fondo no es uniforme, se lo puede emparejar con la transformación top-hat: restarle a la imagen su apertura con un elemento estructural más grande que los objetos. La apertura es una erosión seguida de una dilatación. La erosión reemplaza cada píxel por el mínimo de los píxeles que cubre el elemento, y la dilatación, por el máximo. Así, la erosión borra los objetos claros en los que el elemento no entra, es decir, los más chicos que él, y la dilatación devuelve su tamaño a lo que sobrevivió, que es el fondo.

Se usó una elipse de 401×401 píxeles, más grande que la moneda más grande: su área, de 105 186 píxeles según la tabla de la sección 1.6, equivale a un círculo de unos 366 píxeles de diámetro. Después, el top-hat se umbrala con Otsu y se rellenan los huecos:

```text
Top-hat: umbral de Otsu 72, 5763 regiones
Top-hat: la región más grande tiene 1065620 píxeles
```

En esta imagen el top-hat no alcanza, por dos motivos que se ven en la Figura 2. El primero es que el fondo estimado no es suave: donde las monedas están cerca, la elipse no entra entre ellas sin tocar zonas más oscuras, y la apertura queda por debajo del tapete real. El centro del tapete conserva brillo en el top-hat y, al umbralar, se une con las monedas: la región más grande mide 1 065 620 píxeles, diez veces una moneda grande. El segundo es que el top-hat solo resalta lo que es más claro que el fondo, y las monedas más oscuras que el tapete, como las de la derecha, quedan marcadas apenas por su borde.

![Fondo estimado con una apertura de 401×401, top-hat, y top-hat umbralado con Otsu y relleno de huecos.](../resultados/problema1/02_intento_top_hat.png)

El problema no es solo el gradiente del fondo: hay monedas con un nivel de gris parecido al del tapete que las rodea. Lo que las separa siempre es el borde, así que la segmentación se hizo a partir de los bordes.

### Bordes

Primero se suaviza la imagen con un filtro gaussiano, de desvío 2, para que el ruido no genere bordes, y después se aplica Canny con `cv2.Canny(suavizada, 20, 60)`. Canny calcula el gradiente, lo afina con la supresión de no máximos (se queda solo con los máximos locales en la dirección del gradiente) y aplica un umbralado doble con histéresis: un píxel con gradiente mayor a 60 es borde; uno entre 20 y 60 es borde solo si está conectado a un píxel de borde; y uno menor a 20 se descarta. Como responde a los cambios locales de intensidad y no al nivel absoluto, el gradiente lento del tapete no genera bordes.

La Figura 3 muestra el resultado en la zona central, donde el tapete tiene más textura. Además de los contornos de las monedas y los dados, Canny marca el relieve de las monedas y algunos tramos cortos sueltos de la textura del tapete. Esos tramos no se filtran acá: la apertura del paso siguiente elimina las regiones chicas que forman.

![Zona central de la imagen y bordes de Canny.](../resultados/problema1/03_bordes.png)

### Máscara de los objetos

Los contornos de Canny tienen cortes, así que no se pueden rellenar directamente. La Figura 4 muestra los pasos siguientes sobre toda la imagen, y la Figura 5, sobre la moneda 2. En esa moneda, aunque el borde parece completo, el relleno sin dilatar no completa nada (Figura 5, arriba a la derecha), porque la inundación del fondo entra por los cortes y alcanza también el interior, que entonces no queda como hueco. Por eso se aplica la secuencia siguiente, con operaciones morfológicas:

1. Dilatación con una elipse de 35×35 (`cv2.dilate`). Los bordes se ensanchan unos 17 píxeles hacia cada lado y se cierran los cortes de hasta unos 34 píxeles.
2. Relleno de huecos con `imfillhole`. La función inunda el fondo con `cv2.floodFill` desde la esquina (0, 0): todo lo que está conectado con esa esquina sin cruzar un píxel blanco queda inundado. Lo que no se inunda está encerrado por un contorno, y se agrega a la máscara.
3. Erosión con la misma elipse (`cv2.erode`). El borde exterior de cada objeto vuelve, aproximadamente, a donde estaba el contorno antes de la dilatación. Dilatar y después erosionar con el mismo elemento es una clausura; acá el relleno va en el medio.
4. Apertura con una elipse de 41×41 (`cv2.morphologyEx` con `cv2.MORPH_OPEN`), que elimina las regiones en las que la elipse no entra y alisa el borde de los objetos.

El script cuenta las regiones después de cada paso:

```text
Regiones después de la dilatación: 40
Regiones después del relleno: 38
Regiones después de la erosión: 41
Regiones después de la apertura: 19
```

Después de la dilatación, además de las monedas y los dados, quedan manchas chicas en el centro de la imagen: son los tramos sueltos de la textura del tapete, ensanchados (Figura 4, arriba a la izquierda). El relleno baja de 40 a 38 regiones porque algunas quedaban dentro de una moneda, como los trazos del relieve ensanchados por la dilatación, y pasan a formar parte de ella (Figura 5, abajo). La erosión sube a 41 porque, al achicar, algunas zonas angostas se cortan y una región queda dividida en varias. La apertura elimina todas las regiones en las que no entra la elipse de 41×41, que son las manchas del tapete, y además separa las monedas 6 y 12, que después de la erosión seguían unidas por un puente angosto (Figura 4, abajo). Así queda una región por objeto: 19.

![Dilatación, relleno de huecos, erosión y apertura sobre toda la imagen.](../resultados/problema1/04_mascara.png)

![Detalle de la moneda 2 en cada paso: gris, bordes de Canny, relleno sin dilatar, dilatación, dilatación y relleno, y erosión y apertura.](../resultados/problema1/05_detalle_morfologia.png)

Los umbrales de Canny y los tamaños de los elementos estructurales se ajustaron de forma empírica sobre la imagen. Para ver qué pasa al apartarse de ellos, el script repite la secuencia con umbrales de Canny más bajos y más altos, y con un elemento de cierre más grande, y cuenta las regiones que quedan después de la apertura:

```text
Canny (20, 60) y cierre 35x35: 19 regiones
Canny (10, 30) y cierre 35x35: 9 regiones
Canny (40, 120) y cierre 35x35: 17 regiones
Canny (20, 60) y cierre 45x45: 18 regiones
```

Los valores elegidos quedan entre dos problemas, que se ven en la Figura 6. Con umbrales más bajos, Canny marca también la textura del centro del tapete, y al dilatar y rellenar esa zona se une con las monedas vecinas en una sola región. Con umbrales más altos hay menos píxeles de borde y más cortes: cuatro monedas no llegan a rellenarse y la apertura las borra, y quedan dos manchas chicas. Con un elemento de cierre de 45×45, las monedas 6 y 12 siguen unidas después de la apertura.

![Máscara final con los valores elegidos y con otros parámetros de Canny y del elemento de cierre.](../resultados/problema1/06_otros_parametros.png)

### Monedas y dados (ítem A)

Para separar monedas de dados se usa el factor de forma de la pista de la cátedra, también llamado compacidad o circularidad: el área sobre el perímetro al cuadrado. Acá se multiplica por $4\pi$ para que un círculo dé 1:

$$
\rho = \frac{4 \pi A}{P^2}
$$

Un círculo de radio $r$ tiene $A = \pi r^2$ y $P = 2 \pi r$, y da $\rho = 1$. Un cuadrado de lado $L$ tiene $A = L^2$ y $P = 4L$, y da $\rho = \pi / 4$. El script imprime los dos valores y, además, el de un círculo perfecto de radio 150 píxeles, del tamaño de las monedas, dibujado en una imagen y medido con las mismas funciones que los objetos:

```text
Factor de forma de un círculo: 1.000
Factor de forma de un cuadrado: 0.785
Factor de forma de un círculo de radio 150 dibujado en píxeles: 0.894
```

El círculo dibujado da 0,894 y no 1, porque su contorno sigue el borde de los píxeles en escalones y `cv2.arcLength` mide un perímetro más largo que el de la circunferencia real.

Para cada objeto, `cv2.findContours` con `cv2.RETR_EXTERNAL` da su contorno exterior, `cv2.contourArea` su área y `cv2.arcLength` su perímetro. Los objetos se numeran de arriba hacia abajo:

```text
Objeto  Área (px)  Rho    Clase
     1      72020  0.778  dado
     2     104886  0.854  moneda
     3      60758  0.880  moneda
     4      63802  0.884  moneda
     5      92150  0.863  moneda
     6      86810  0.859  moneda
     7      58230  0.896  moneda
     8      64282  0.715  dado
     9     103962  0.877  moneda
    10      63374  0.875  moneda
    11      86090  0.892  moneda
    12      61622  0.855  moneda
    13     105186  0.832  moneda
    14      61210  0.888  moneda
    15      64693  0.875  moneda
    16      61456  0.879  moneda
    17      59356  0.876  moneda
    18      91287  0.849  moneda
    19      87954  0.875  moneda
Monedas: 17, dados: 2
```

Los dados dan 0,778 y 0,715, cerca del valor del cuadrado (0,785). El dado 8 queda más abajo porque su máscara incluye parte de una cara lateral y su borde es más irregular (Figura 7). Las monedas dan entre 0,832 y 0,896, y ninguna llega a 1 por dos motivos: el contorno en escalones, que ya en el círculo dibujado baja el factor de forma a 0,894, y las pequeñas irregularidades del borde de la máscara (Figura 5). Por eso no sirve un umbral cercano a 1: con 0,9, todas las monedas quedarían como no circulares. El umbral se eligió con los valores medidos: un objeto con $\rho < 0{,}8$ es un dado. Ese valor queda entre el dado de mayor $\rho$ y la moneda de menor $\rho$, y separa los 17 círculos de los 2 cuadrados.

![Monedas en azul y dados en rojo, con el número y el factor de forma de cada objeto.](../resultados/problema1/07_monedas_y_dados.png)

La Figura 8 muestra el área y el factor de forma de cada objeto. Los dos dados quedan a la izquierda del umbral, y las monedas, a la derecha, en tres franjas de área bien separadas, que son los tipos de moneda del ítem siguiente.

![Área y factor de forma de cada objeto. La línea discontinua es el umbral de 0,8 y la punteada, el valor del cuadrado ideal.](../resultados/problema1/08_area_y_factor_de_forma.png)

### Tipos de moneda (ítem B)

Las monedas de distinto valor tienen distinto tamaño, así que se clasifican por área. El script las ordena de menor a mayor y las recorre comparando cada una con la anterior: si es más de un 10 % mayor, empieza un tipo nuevo.

```text
Moneda  Área (px)  Área / anterior
     7      58230
    17      59356  1.019
     3      60758  1.024
    14      61210  1.007
    16      61456  1.004
    12      61622  1.003
    10      63374  1.028
     4      63802  1.007
    15      64693  1.014
    11      86090  1.331
     6      86810  1.008
    19      87954  1.013
    18      91287  1.038
     5      92150  1.009
     9     103962  1.128
     2     104886  1.009
    13     105186  1.003
```

Entre monedas consecutivas el área crece como mucho un 3,8 %, salvo en dos saltos: 33,1 % y 12,8 %. El criterio del 10 % queda entre los dos casos y arma tres grupos (Figura 9). El nombre de cada grupo sale de lo que se lee en sus monedas: «10 CENTAVOS» en la moneda 12 y «UN PESO» en la bimetálica 5 (Figura 3), y un «50», gastado, en la moneda 2 (Figura 5).

```text
Conteo de monedas:
  10 centavos: 9 (áreas de 58230 a 64693 px)
  1 peso: 5 (áreas de 86090 a 92150 px)
  50 centavos: 3 (áreas de 103962 a 105186 px)
```

![Área de cada moneda, ordenadas de menor a mayor y coloreadas por tipo.](../resultados/problema1/09_areas_monedas.png)

### Valor de los dados (ítem C)

Los puntos de un dado son huecos oscuros dentro de su cara blanca, así que el valor sale de contar huecos. Para cada dado:

1. Se recorta su rectángulo envolvente (`cv2.boundingRect`) y se umbrala el recorte con Otsu, que separa la cara blanca de lo oscuro.
2. Se conserva solo lo que está dentro de la máscara del dado, con `cv2.bitwise_and`, porque en el lado derecho de la imagen el tapete también supera el umbral.
3. Se buscan los contornos con `cv2.findContours` y `cv2.RETR_CCOMP`, que los organiza en dos niveles: los bordes exteriores de las regiones blancas y, dentro de ellos, los bordes de sus huecos. Cada contorno del segundo nivel, es decir, que tiene un contorno padre, es un hueco.
4. Se mide el área de cada hueco como fracción del área del dado.

```text
Dado 1: umbral de Otsu 125, 20 huecos
  Los 10 huecos más grandes, en % del área del dado:
  3.14, 3.10, 3.07, 3.07, 3.04, 1.26, 1.20, 1.16, 0.01, 0.01
  Valor: 5
Dado 8: umbral de Otsu 127, 3 huecos
  Los 10 huecos más grandes, en % del área del dado:
  3.79, 3.59, 3.52
  Valor: 3
```

No todos los huecos son puntos de la cara superior. Los de la cara superior ocupan entre 3,04 % y 3,79 % del área del dado. Los de la cara lateral del dado 1 ocupan entre 1,16 % y 1,26 %: se ven de costado, achatados, y por eso ocupan menos de la mitad. En el dado 8, las caras laterales quedan oscuras al umbralar, así que sus puntos no forman huecos. El resto de los huecos, como mucho de 0,01 %, son reflejos y ruido del umbralado. Por eso se cuentan como puntos los huecos que ocupan más del 2 % del área del dado: el dado 1 vale 5 y el dado 8 vale 3 (Figura 10).

![Recorte de cada dado, cara blanca umbralada con Otsu, y huecos: en verde los puntos contados, en rojo el resto.](../resultados/problema1/10_dados.png)

### Resultado y conclusiones

```text
Resultado: 17 monedas y 2 dados con valores 5, 3
```

La Figura 11 resume los tres ítems: 9 monedas de 10 centavos, 5 de 1 peso, 3 de 50 centavos, y dos dados que valen 5 y 3.

![Resultado final: monedas coloreadas por tipo y dados con su valor.](../resultados/problema1/11_resultado.png)

La principal dificultad fue el fondo: su gradiente impide umbralar la imagen directamente, y el top-hat no lo resuelve porque las monedas están cerca entre sí y algunas son más oscuras que el tapete. Los bordes, en cambio, no dependen del nivel de gris absoluto. Los contornos de Canny tienen cortes, que la dilatación cierra antes del relleno, y la apertura separa las dos monedas que quedaban unidas, así que la máscara tiene un objeto por moneda o dado. Con ella, el factor de forma separa monedas de dados y el área separa los tres tipos de moneda. En los dados, los puntos de las caras laterales también son huecos, pero ocupan menos de la mitad que los de la cara superior y se descartan por su área.

Los umbrales de Canny y los elementos estructurales se ajustaron para esta imagen. Con otra escala o iluminación habría que revisarlos, aunque los criterios de clasificación (factor de forma, saltos de área y área relativa de los puntos) son proporciones y no dependen del tamaño de la imagen. Los nombres de los tipos, en cambio, se asignan por orden de tamaño y suponen que en la imagen aparecen los tres.

## Problema 2: Detección y segmentación de patentes

### Descripción del problema

Las doce imágenes `img01.png` a `img12.png`, de 640×360 píxeles, muestran la parte delantera o trasera de distintos vehículos con su patente. La consigna pide, para cada una:

- **A)** Detectar automáticamente la placa patente y segmentarla.
- **B)** Segmentar los caracteres de la placa detectada.

La solución está en `src/problema2_patentes.py`. La placa se detecta por su contenido: se buscan seis componentes con forma de carácter, alineadas y en dos grupos de 3, y la placa es el rectángulo que las contiene, agrandado. Así, los caracteres que sirven para ubicar la placa (ítem A) son, a la vez, su segmentación (ítem B). El script primero muestra el detalle de cada paso con la imagen `img01.png` y después procesa las doce imágenes en un ciclo, con una figura por etapa. Muestra cada figura en pantalla y la guarda en `resultados/problema2/`.

El script se organiza en una función por paso. El diagrama siguiente muestra los pasos del método en orden, la función que hace cada uno y para qué. Los cuatro pasos del recuadro punteado se repiten con cada umbral, porque el umbral se elige al final, según con cuáles aparece una patente. Por eso las secciones siguientes muestran cada paso en la imagen 1 con el umbral que termina eligiéndose, y la sección 2.6 explica cómo se elige.

<!--raw-typst
#let paso(titulo, detalle) = box(stroke: 0.6pt, radius: 3pt, inset: (x: 6pt, y: 3pt), width: 100%)[#strong(titulo) · #text(size: 8pt, detalle)]
#let punta = polygon(fill: black, (0pt, 0pt), (6pt, 0pt), (3pt, 4.5pt))
#let flecha = block(width: 100%, height: 9pt)[#place(top + center, line(angle: 90deg, length: 5pt, stroke: 0.6pt)) #place(bottom + center, punta)]
#align(center, block(width: 94%, breakable: false)[
  #set par(justify: false, spacing: 2pt, leading: 0.45em)
  #set block(spacing: 2pt)
  #set text(size: 9pt)
  #set align(center)
  #show raw.where(block: false): it => text(font: ("Consolas", "DejaVu Sans Mono"), size: 7.5pt, it.text)
  #paso[Imagen en grises][`cv2.cvtColor`: los caracteres, blancos, se separan por su nivel de gris]
  #flecha
  #block(stroke: (paint: gray, dash: "dashed"), radius: 4pt, inset: 5pt, width: 100%)[
    #text(size: 8pt, fill: gray.darken(40%))[Para cada umbral de 40 a 230, porque el que separa los caracteres cambia de una imagen a otra]
    #paso[Umbralado][`umbralar` con `cv2.threshold`: deja en blanco lo que es más claro que el umbral]
    #flecha
    #paso[Candidatos a carácter][`candidatos` con `cv2.connectedComponentsWithStats`: las de forma de carácter]
    #flecha
    #paso[Cadena más larga][`cadena_mas_larga`: busca caracteres seguidos, de alto parecido, alineados y cercanos]
    #flecha
    #paso[¿Es una patente?][`es_patente`: exige 6 caracteres en dos grupos de 3, como dice la pista]
  ]
  #flecha
  #paso[Elección del umbral][`elegir_umbral`: el del medio de los válidos (si no hay, de los de cadena más larga)]
  #flecha
  #paso[Cadena elegida][la del umbral elegido: sus caracteres son los de la patente]
  #flecha
  #paso[Placa (ítem A)][`rectangulo` y `agrandar`: la caja de los caracteres, agrandada para incluir el marco y la inscripción]
  #text(size: 8pt)[Resultado: la placa (ítem A) y sus caracteres (ítem B); 11 de 12 placas completas (con el umbral de Otsu, 6)]
])
-->

Las figuras usan la misma función `imshow` que el problema 1, que además muestra cada píxel sin suavizar (interpolación al vecino más cercano), para que los recortes chicos de las placas no se vean borrosos.

### Lo que se sabe de una patente

Las placas tienen caracteres blancos sobre fondo negro, rodeados por un marco blanco. La pista de la cátedra (`info_patentes.txt`) agrega tres datos, que son la base del método: la relación alto/ancho de un carácter está entre 1,5 y 3; los caracteres forman grupos de a 3; y la patente tiene dos grupos de 3 caracteres. En la imagen 1 umbralada hay 648 componentes (sección 2.3), pero pocas tienen forma de carácter, y casi nunca hay seis seguidas, alineadas y de la misma altura, salvo en la patente.

### Umbralado

El umbralado (`umbralar`) pasa a blanco los píxeles de la imagen en grises que superan un umbral, con `cv2.threshold`. Los caracteres, que son claros, quedan blancos. Cómo se elige el umbral se explica en la sección 2.6; en la imagen 1 vale 165. Con ese umbral, la imagen umbralada tiene 648 componentes conexas (Figura 12): los caracteres y el marco de la placa, pero también la vereda, los reflejos del capó, la caja de luz y muchas manchas de los adoquines.

![Imagen 1 en grises y umbralada con el umbral elegido.](../resultados/problema2/01_detalle_umbralado.png)

### Candidatos a carácter

Las componentes conexas se obtienen con `cv2.connectedComponentsWithStats`, que da para cada una su posición, su ancho y su alto. Una componente es candidata a carácter (`candidatos`) si cumple dos filtros, que se aplican en este orden:

1. Alto entre 8 y 40 píxeles, un rango amplio que solo deja afuera lo que es claramente más chico o más grande que un carácter. El alto mediano de los caracteres que se terminan detectando va de 11 a 20 píxeles según la imagen (sección 2.8), dentro de ese rango.
2. Relación alto/ancho entre 1,5 y 3, la de la pista.

En la imagen 1, la cantidad de componentes que pasa cada filtro es:

```text
Componentes de la imagen umbralada: 648
  con alto entre 8 y 40 píxeles: 64
  y además con alto/ancho entre 1.5 y 3.0: 12 candidatos
```

De 648 componentes quedan 12 candidatos. El script los muestra con su caja, su relación alto/ancho y si forman parte de la cadena que se elige en la sección siguiente; la tabla reproduce esa salida:

| x | y | Ancho | Alto | Alto/ancho | En la cadena |
|--:|--:|--:|--:|--:|:--|
| 34 | 239 | 7 | 11 | 1,57 | |
| 50 | 106 | 4 | 10 | 2,50 | |
| 189 | 230 | 5 | 10 | 2,00 | |
| 205 | 99 | 6 | 9 | 1,50 | |
| 340 | 152 | 8 | 16 | 2,00 | sí |
| 350 | 151 | 7 | 15 | 2,14 | sí |
| 359 | 150 | 7 | 15 | 2,14 | sí |
| 378 | 147 | 7 | 16 | 2,29 | sí |
| 387 | 146 | 7 | 15 | 2,14 | sí |
| 396 | 145 | 7 | 15 | 2,14 | sí |
| 494 | 53 | 5 | 11 | 2,20 | |
| 544 | 117 | 5 | 8 | 1,60 | |

Seis candidatos son los caracteres de la patente. Los otros seis son manchas en otras partes de la imagen (en el poste, los adoquines, un faro y el borde del capó) que, sin ser caracteres, cumplen los filtros de forma (Figura 13, a la izquierda). Los filtros de forma no alcanzan solos, pero dejan pocos candidatos para el paso siguiente.

![Candidatos a carácter de la imagen 1 (amarillo) y, en la zona de la patente, la cadena elegida (verde).](../resultados/problema2/02_detalle_candidatos.png)

### Cadena de caracteres

Para armar la cadena (`cadena_mas_larga`), se prueba cada candidato como primer carácter y se recorren los siguientes hacia la derecha. Un candidato se agrega a la cadena si cumple tres condiciones respecto del último agregado:

1. Alto parecido: su alto difiere del alto del primero de la cadena en un 30 % como mucho.
2. Alineado: la distancia vertical entre su centro y el del anterior es, como mucho, 0,4 veces el alto del primero.
3. Cerca: empieza después de que termina el anterior, y el espacio entre los dos es, como mucho, 1,5 veces el alto del primero.

De todas las cadenas, se elige la más larga. En la imagen 1, la cadena empieza en el candidato de x = 340, y con su alto quedan definidas las tolerancias:

```text
Cadena más larga: 6 caracteres
Alto del primero: 16 px; se aceptan altos de 11.2 a 20.8 px,
centros a 6.4 px como mucho y espacios de hasta 24.0 px
```

Para cada carácter de la cadena, el script muestra su alto, su centro vertical y el espacio con el anterior:

```text
Carácter  alto  centro vertical  espacio con el anterior
       1    16            160.0
       2    15            158.5  2
       3    15            157.5  2
       4    16            155.0  12
       5    15            153.5  2
       6    15            152.5  2
Patente válida (6 caracteres y el espacio mayor entre el 3.° y el 4.°): True
```

Los seis caracteres miden 15 o 16 píxeles de alto, dentro del rango de 11,2 a 20,8. El centro vertical baja de 160,0 a 152,5 porque la placa está inclinada: entre el primero y el último hay 7,5 píxeles, más que los 6,4 permitidos, pero entre dos caracteres seguidos la diferencia es de 2,5 como mucho. Por eso el centro se compara con el del carácter anterior y no con el del primero: así la cadena admite placas inclinadas. Los otros seis candidatos están lejos de la patente y no se suman a ninguna cadena larga.

Por último, se verifica la pista de los dos grupos (`es_patente`): la cadena tiene que tener 6 caracteres y el espacio más grande tiene que estar entre el tercero y el cuarto. En la imagen 1, los espacios son 2, 2, 12, 2 y 2 píxeles, y el de 12 separa «BUF» de «817».

### Elección del umbral

Un único umbral no alcanza. Con el de Otsu, la cadena es una patente válida solo en 6 de las 12 imágenes (sección 2.8). En la imagen 1, Otsu da 114 y la cadena más larga tiene 4 caracteres:

```text
Umbrales que dan una patente válida: 8, de 145 a 180
Umbral de Otsu: 114, cadena más larga con ese umbral: 4
```

Por eso se prueban todos los umbrales de 40 a 230, de 5 en 5 (`elegir_umbral`), y con cada uno se busca la cadena más larga. La Figura 14 muestra el largo de esa cadena según el umbral en la imagen 1, y la zona de la patente umbralada con tres umbrales:

- Con umbral 125, por debajo del rango, la «B» queda pegada al marco blanco de la placa y forman una sola componente, que no tiene forma de carácter. La cadena tiene 5 caracteres.
- Con umbral 165, el elegido, los seis caracteres quedan separados del marco y entre sí.
- Con umbral 200, por encima del rango, los trazos de los caracteres se cortan y ya no forman componentes con forma de carácter. La cadena tiene 1.

![Largo de la cadena según el umbral en la imagen 1, y zona de la patente umbralada con 125, 165 (el elegido) y 200, con la cadena en verde.](../resultados/problema2/03_detalle_umbrales.png)

Entre esos dos extremos hay umbrales, de 145 a 180 en la imagen 1, con los que la cadena es una patente válida. Se elige el del medio de esa lista ordenada (con una cantidad par, el segundo de los dos centrales), para alejarse de los dos extremos. Si ningún umbral da una patente válida, se elige el del medio de los que dan la cadena más larga.

### Placa (ítem A) y caracteres (ítem B)

La placa (ítem A) se obtiene a partir de la cadena elegida: se calcula el rectángulo que contiene a sus caracteres (`rectangulo`) y se lo agranda en proporción al alto mediano de los caracteres, para incluir el marco y la inscripción superior (`agrandar`). Se agranda 0,4 veces ese alto a cada lado, 0,8 arriba y 0,5 abajo; los márgenes se ajustaron de forma empírica sobre las doce placas. Los caracteres de la cadena son, a la vez, los de la placa detectada (ítem B). En la imagen 1:

```text
Rectángulo de los caracteres (x, y, ancho, alto): (340, 145, 63, 23)
Alto mediano de los caracteres: 15 píxeles
Márgenes: 6.0 píxeles a cada lado, 12.0 arriba y 7.5 abajo
Placa (x, y, ancho, alto): (334, 133, 75, 42)
```

La caja no se rota para seguir la inclinación de la placa: con las inclinaciones de estas imágenes, la caja alineada con los ejes igual contiene a los caracteres y a casi todo el marco (Figura 19). La Figura 15 muestra, a la izquierda, el rectángulo de los caracteres y la placa, y a la derecha, la placa recortada con las cajas de sus seis caracteres.

![Imagen 1: rectángulo de los caracteres (azul) y placa (rojo), y placa recortada con sus caracteres (verde).](../resultados/problema2/04_detalle_placa.png)

### Las doce imágenes

El script aplica los mismos pasos a las doce imágenes con la función `procesar`, y para cada una imprime:

```text
img01: 8 umbrales válidos, de 145 a 180; umbral elegido 165
  Otsu: umbral 114, cadena de 4 (no válida)
  Caracteres: 6, alto mediano 15 px, espacios (px): [2, 2, 12, 2, 2]
  Placa (x, y, ancho, alto): (334, 133, 75, 42)
```

La tabla siguiente junta esas salidas para las doce imágenes. El alto mediano de los caracteres, que no está en la tabla, va de 11 píxeles en la imagen 12 a 20 en la imagen 6.

| Imagen | Umbrales válidos | Elegido | Caracteres | Otsu (cadena) | Espacio entre grupos (px) |
|:--|:--|--:|--:|:--|--:|
| img01 | 8, de 145 a 180 | 165 | 6 | 114 (4) | 12 |
| img02 | 7, de 90 a 120 | 105 | 6 | 116 (6) | 9 |
| img03 | ninguno | 120 | 5 | 124 (5) | no aplica |
| img04 | 15, de 125 a 195 | 160 | 6 | 115 (2) | 10 |
| img05 | 17, de 110 a 190 | 150 | 6 | 118 (6) | 13 |
| img06 | 12, de 55 a 120 | 95 | 6 | 102 (6) | 13 |
| img07 | 10, de 75 a 120 | 100 | 6 | 107 (6) | 10 |
| img08 | 13, de 130 a 190 | 160 | 6 | 119 (2) | 10 |
| img09 | 9, de 80 a 120 | 100 | 6 | 134 (4) | 13 |
| img10 | 6, de 115 a 140 | 130 | 6 | 122 (6) | 12 |
| img11 | 4, de 135 a 150 | 145 | 6 | 112 (1) | 10 |
| img12 | 7, de 80 a 110 | 95 | 6 | 92 (6) | 8 |

El rango de umbrales válidos cambia mucho de una imagen a otra, porque cada foto tiene otra iluminación y otro contraste (Figura 16). El de la imagen 1 (145 a 180) y el de la imagen 2 (90 a 120) no se superponen, así que no hay un umbral fijo que sirva para todas. En la imagen 6, los umbrales válidos no son continuos: hay 12 entre 55 y 120, con un hueco en el medio. En las 11 placas completas, el espacio entre los dos grupos mide entre 8 y 13 píxeles, y los espacios entre caracteres del mismo grupo, entre 0 y 5. Al final, el script imprime el resumen:

```text
Placas con los 6 caracteres segmentados: 11 de 12
Con un único umbral (Otsu) habrían sido: 6 de 12
```

![Largo de la cadena según el umbral en las doce imágenes. En verde, los umbrales con una patente válida; en rojo, el elegido; en línea discontinua, el de Otsu.](../resultados/problema2/05_largo_segun_umbral.png)

La Figura 17 muestra, con el umbral elegido, los candidatos y la cadena en la zona de cada patente; la Figura 18, la placa detectada en cada imagen (ítem A); y la Figura 19, los caracteres segmentados en cada placa (ítem B).

![Zona de la patente umbralada con el umbral elegido: candidatos (amarillo) y cadena (verde).](../resultados/problema2/06_candidatos_y_cadena.png)

![Placa detectada en cada imagen.](../resultados/problema2/07_placas_detectadas.png)

![Caracteres segmentados en cada placa (verde).](../resultados/problema2/08_caracteres.png)

### La imagen 3

La imagen 3 es la única incompleta: se segmentan 5 caracteres y falta la «D». La placa está inclinada y la «D» toca el marco. Con el umbral elegido, las dos forman un solo candidato (en amarillo en la Figura 17), más alto que los demás caracteres y superpuesto con el siguiente, así que no cumple las condiciones de la cadena. Ningún umbral da 6 caracteres: la curva de la imagen 3 en la Figura 16 llega como mucho a 5. Como la placa se arma a partir de los caracteres, su caja deja afuera el extremo izquierdo.

### Dificultades y conclusiones

El método se apoya en las pistas de la consigna. Los filtros de forma dejan pocos candidatos (12 de 648 componentes en la imagen 1), aunque el poste, los adoquines y partes del auto también dan componentes con forma de carácter (Figura 13), y la condición de seis caracteres alineados en dos grupos de 3 distingue a la patente del resto. La principal dificultad fue el umbral: cada imagen tiene otra iluminación y el rango que separa los caracteres cambia de una a otra. Por debajo de ese rango, el marco de la placa se pega a los caracteres; por encima, los trazos, de muy pocos píxeles de ancho, se cortan (Figura 14). Probar todos los umbrales en lugar de usar uno solo adapta el método a cada imagen: con Otsu habrían sido 6 placas completas de 12, y con el barrido son 11, con las doce placas ubicadas.

El método tiene límites. La caja de la placa sale de márgenes fijos alrededor de los caracteres, no de los bordes reales de la placa. El rango de altos y las tolerancias están pensados para patentes de este tamaño en la imagen. Y si con ningún umbral aparecen los seis caracteres, como en la imagen 3, la cadena queda incompleta.
