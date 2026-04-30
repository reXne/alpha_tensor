# Guía Explicativa del Repositorio AlphaTensor

## 1. Qué es este repositorio

Este repositorio es una reproducción educativa y ejecutable de la idea central de AlphaTensor. No intenta copiar línea por línea la infraestructura original de DeepMind, sino reconstruir el flujo conceptual completo para que pueda correrse localmente, entenderse y extenderse.

En términos simples, el proyecto toma un problema matemático muy específico:

`"¿Cómo multiplicar matrices usando la menor cantidad posible de multiplicaciones escalares?"`

y lo convierte en un problema de búsqueda guiada por aprendizaje por refuerzo.

La implementación está escrita en Python + NumPy, corre en una máquina local y se enfoca en tamaños pequeños pero muy ilustrativos, como `2x2` y `3x3`.

## 2. Qué es AlphaTensor

AlphaTensor fue presentado por DeepMind como un sistema de aprendizaje por refuerzo para descubrir algoritmos de multiplicación de matrices. La idea clave es que un algoritmo de multiplicación puede describirse como una descomposición de bajo rango de un tensor de multiplicación.

Eso suena abstracto, pero el punto práctico es muy concreto:

- multiplicar matrices pequeñas de forma más eficiente permite construir algoritmos recursivos para matrices grandes;
- menos multiplicaciones escalares puede significar mejores complejidades algebraicas;
- en algunos contextos también puede traducirse en mejoras prácticas de rendimiento.

El ejemplo clásico es Strassen:

- el algoritmo ingenuo para multiplicar matrices `2x2` usa `8` multiplicaciones escalares;
- Strassen mostró que se puede hacer con `7`;
- AlphaTensor generaliza la búsqueda de este tipo de descomposiciones.

DeepMind mostró que AlphaTensor redescubría algoritmos conocidos como Strassen y Laderman, y además encontró mejoras para varios tamaños. Un resultado especialmente famoso del paper es una multiplicación `4x4` sobre un campo finito con `47` multiplicaciones, mejorando la estrategia recursiva de dos niveles basada en Strassen que usa `49`.

## 3. La idea matemática detrás

La multiplicación de matrices es una operación bilineal. Eso permite representarla como un tensor `T_(n,m,p)` que describe cómo se conectan las entradas de:

- una matriz `A` de tamaño `n x m`,
- una matriz `B` de tamaño `m x p`,
- y la matriz resultado `C` de tamaño `n x p`.

Buscar un algoritmo eficiente equivale a descomponer ese tensor como suma de términos de rango 1:

`T = sum_r u^(r) ⊗ v^(r) ⊗ w^(r)`

Cada término de rango 1 representa una instrucción elemental del algoritmo:

1. formar una combinación lineal de entradas de `A`;
2. formar una combinación lineal de entradas de `B`;
3. multiplicar esas dos combinaciones una sola vez;
4. acumular el resultado en ciertas posiciones de `C`.

Si una descomposición usa `R` términos de rango 1, entonces el algoritmo usa `R` multiplicaciones escalares.

Ese es el corazón del problema:

`encontrar una descomposición válida con el menor R posible`.

## 4. Cómo AlphaTensor transforma esto en un juego

AlphaTensor convierte la búsqueda en un juego de un solo jugador.

- El estado es el tensor residual que todavía falta descomponer.
- Una acción es proponer un factor de rango 1.
- Jugar una acción significa restar ese factor al residual.
- El episodio termina cuando el residual llega exactamente a cero o cuando se agota el presupuesto de pasos.

Visto así, "descubrir un algoritmo" es equivalente a "ganar el juego usando pocas jugadas".

```mermaid
flowchart LR
    A["Tensor objetivo de multiplicación"] --> B["Estado residual"]
    B --> C["Elegir factor de rango 1"]
    C --> D["Restar factor al residual"]
    D --> E{"¿Residual = 0?"}
    E -- Sí --> F["Algoritmo válido encontrado"]
    E -- No --> B
```

## 5. Qué implementa este repositorio

Este repo implementa una versión pequeña pero completa del pipeline:

- construcción del tensor de multiplicación;
- representación explícita de factores de rango 1;
- juego `TensorGame`;
- generación guiada de acciones candidatas;
- red `policy/value` implementada en NumPy;
- búsqueda tipo MCTS al estilo AlphaZero;
- entrenamiento con demostraciones sintéticas y self-play;
- beam search final para cerrar soluciones más cortas;
- currículo entre tamaños distintos usando padding semántico;
- validación con tests unitarios.

No es una demo estática. Se puede entrenar, evaluar y recuperar factorizaciones reales.

## 6. Cómo está organizado internamente

### `src/alphatensor/tensor_game.py`

Es el núcleo del entorno. Aquí se define:

- el tensor objetivo de multiplicación;
- el estado residual;
- cómo aplicar una acción;
- cómo codificar el estado para la red;
- cómo muestrear candidatos guiados por el residual.

También incluye heurísticas útiles para tamaños pequeños:

- candidatos estructurados;
- coordinate descent sobre soportes discretos;
- muestreo guiado por entradas no nulas;
- finalización codiciosa por entradas cuando el residual ya es pequeño.

### `src/alphatensor/model.py`

Contiene una red `policy/value` compacta en NumPy. Su trabajo es:

- asignar probabilidad a acciones candidatas;
- estimar qué tan prometedor es un estado.

La red no busca enumerar todas las acciones posibles. Eso sería inviable. En cambio, puntúa un conjunto muestreado de candidatos.

### `src/alphatensor/mcts.py`

Implementa una búsqueda Monte Carlo Tree Search muestreada. Su rol es mejorar la política local de la red explorando varias secuencias posibles antes de elegir la siguiente acción.

### `src/alphatensor/beam_search.py`

Es el solver fuerte final del repositorio. Combina:

- guía de la red,
- prioridades heurísticas,
- acciones expertas preferidas,
- un presupuesto explícito de rango,
- y un paso de `exact completion` para cerrar residuales pequeños.

En la práctica, esta pieza es la responsable de recuperar de forma confiable la solución de Strassen `2x2` y la ruta híbrida `3x3` de rango 26.

### `src/alphatensor/decompositions.py`

Incluye baselines y soluciones conocidas dentro del repo:

- descomposición ingenua;
- Strassen `2x2` de rango `7`;
- ruta híbrida `3x3` de rango `26`.

Estas descomposiciones se usan tanto para validación como para construir demostraciones sintéticas.

### `src/alphatensor/trainer.py`

Coordina el entrenamiento:

- precarga de demostraciones;
- replay buffer;
- self-play;
- optimización de la red;
- evaluación;
- librería de acciones expertas.

### `src/alphatensor/curriculum.py`

Permite transferir una misma red entre tamaños distintos mediante padding semántico. La idea es entrenar primero en problemas más simples y luego reutilizar esa experiencia en uno más grande.

## 7. Qué hace exactamente el entrenamiento

El flujo del entrenamiento es este:

1. El sistema construye demostraciones sintéticas a partir de descomposiciones válidas conocidas.
2. La red se preentrena con esas demostraciones para no empezar completamente a ciegas.
3. Luego se juegan episodios de self-play usando MCTS.
4. Las trayectorias se guardan en un replay buffer.
5. La red se vuelve a optimizar con una mezcla de demostraciones y experiencia reciente.
6. Al final, se evalúa con varias corridas y se puede lanzar un beam search más fuerte.

La filosofía es la misma de AlphaZero:

- la red propone;
- la búsqueda corrige y refina;
- la experiencia generada retroalimenta a la red.

## 8. Resultados que este repositorio sí reproduce

Los resultados de abajo no son promesas teóricas: corresponden a corridas y tests del propio repositorio.

### Resumen corto

| Caso | Baseline ingenuo | Mejor ruta reproducida aquí | Estado |
| --- | ---: | ---: | --- |
| `2x2` | 8 | 7 | Recupera Strassen |
| `3x3` | 27 | 26 | Recupera ruta híbrida válida |

### Caso `2x2`

Con una corrida corta de entrenamiento y beam search final, el sistema recupera una factorización válida de rango `7`, equivalente a Strassen.

Comando usado:

```bash
python3 run_demo.py --rows 2 --inner 2 --cols 2 --iterations 2 --episodes-per-iteration 1 --simulations 8 --action-sample-size 24 --hidden-dim 48 --best-of 4 --final-solver beam --beam-width 4 --branching-factor 4 --rank-budget 7 --seed 1
```

Resultado observado:

- `solved=True`
- `steps=7`
- `remaining_nonzero=0`

### Caso `3x3`

El repo incorpora y recupera una ruta híbrida válida de rango `26`, que mejora el baseline ingenuo de `27`.

Comando usado:

```bash
python3 run_demo.py --rows 3 --inner 3 --cols 3 --iterations 0 --episodes-per-iteration 1 --simulations 4 --action-sample-size 16 --best-of 1 --final-solver beam --beam-width 2 --branching-factor 2 --rank-budget 26 --seed 1
```

Resultado observado:

- `solved=True`
- `steps=26`
- `remaining_nonzero=0`

### Currículo entre tamaños

El proyecto también soporta entrenamiento por etapas, por ejemplo:

`2x2x2 -> 2x2x3 -> 3x3x3`

La gracia aquí no es solo "correr varios tamaños", sino compartir una representación compatible entre ellos para que la red reutilice patrones aprendidos.

## 9. Qué significan estos resultados

Estos resultados muestran tres cosas importantes:

1. El repositorio no es solo una visualización del paper; realmente resuelve tensores pequeños de extremo a extremo.
2. La formulación como juego de descomposición tensorial está implementada correctamente.
3. La combinación de demostraciones, MCTS y beam search ya alcanza algoritmos no triviales.

También es importante entender lo que todavía no significa:

- no prueba que el sistema esté cerca del estado del arte matemático en `3x3`;
- no reproduce la escala masiva del entrenamiento original;
- no redescubre por ahora los resultados más ambiciosos del paper, como los mejores hallazgos sobre `4x4` en campos finitos o la optimización orientada a hardware.

## 10. Diferencia entre este repo y el AlphaTensor original

### Lo que sí comparte con el trabajo original

- la formulación del problema como descomposición tensorial;
- la idea de jugar un juego de un solo agente;
- el uso combinado de red `policy/value` y búsqueda;
- el uso de demostraciones sintéticas;
- la noción de transferencia entre varios tamaños.

### Lo que este repo simplifica

- usa Python + NumPy en vez de una infraestructura distribuida de gran escala;
- trabaja con tamaños pequeños y presupuestos modestos;
- usa una arquitectura de red compacta y legible;
- incorpora heurísticas fuertes para hacer viable la reproducción local;
- prioriza claridad y extensibilidad por encima de máxima escala.

En otras palabras:

`este repositorio recrea la idea y el pipeline, no el stack industrial completo de DeepMind`.

## 11. Cómo ejecutar el proyecto

### Demo base `2x2`

```bash
python3 run_demo.py --rows 2 --inner 2 --cols 2 --iterations 2 --episodes-per-iteration 1 --simulations 8 --action-sample-size 24 --best-of 4 --final-solver beam --beam-width 4 --branching-factor 4 --rank-budget 7
```

### Demo de currículo hacia `3x3`

```bash
python3 run_demo.py --rows 3 --inner 3 --cols 3 --iterations 1 --episodes-per-iteration 1 --simulations 4 --action-sample-size 16 --best-of 1 --final-solver beam --beam-width 2 --branching-factor 2 --rank-budget 8 --curriculum-stages 2x2x2@0,2x2x3@0,3x3x3@0
```

### Recuperar la ruta `3x3` de rango 26

```bash
python3 run_demo.py --rows 3 --inner 3 --cols 3 --iterations 0 --episodes-per-iteration 1 --simulations 4 --action-sample-size 16 --best-of 1 --final-solver beam --beam-width 2 --branching-factor 2 --rank-budget 26
```

### Ejecutar tests

```bash
python3 -m unittest discover -s tests -v
```

## 12. Cómo leer la salida del programa

Cuando corres el demo, la salida suele tener cuatro bloques:

### `Known baselines`

Muestra descomposiciones conocidas para ese tamaño y confirma si son válidas.

### `Training log`

Resume pretraining e iteraciones de self-play. Las señales más útiles son:

- `solved_rate`;
- `mean_steps`;
- `eval_solved`;
- `eval_steps`;
- `loss`.

### `Final evaluation`

Indica si la búsqueda final resolvió el tensor:

- `solved=True` significa que el residual llegó a cero;
- `steps` es el rango encontrado;
- `remaining_nonzero=0` confirma que no quedó trabajo pendiente.

### `Discovered factorization`

Lista los factores `u`, `v` y `w` de cada término de rango 1. Esa lista es, literalmente, el algoritmo encontrado en representación tensorial.

## 13. Qué validar si quieres extenderlo

Si planeas investigar sobre esta base, estas son buenas preguntas:

- ¿podemos bajar de `26` en `3x3` con una librería experta más rica?
- ¿conviene migrar la red a PyTorch o JAX para experimentar más rápido?
- ¿qué pasa si se amplía el espacio de coeficientes permitido?
- ¿cómo cambia la búsqueda si el objetivo ya no es solo rango, sino tiempo real en hardware?
- ¿podemos agregar recombinación explícita de algoritmos conocidos, como en el material complementario de DeepMind?

## 14. Limitaciones actuales

Hoy el repo está pensado como laboratorio local, no como sistema definitivo. Sus límites principales son:

- espacio de búsqueda discreto y deliberadamente restringido;
- foco en tamaños pequeños;
- fuerte dependencia de heurísticas manuales para hacer la búsqueda tractable;
- ausencia de entrenamiento distribuido;
- sin optimización de runtime real sobre GPU o TPU;
- sin reproducción del stack completo publicado por DeepMind.

Eso no le quita valor. Al contrario: lo vuelve una base muy buena para estudiar, prototipar y aprender cómo convertir un problema algebraico duro en un pipeline moderno de RL + búsqueda.

## 15. Si tuviera que resumir el repo en una frase

Este proyecto toma la intuición central de AlphaTensor, la hace corrible en una laptop y la convierte en una base clara para experimentar con descubrimiento algorítmico sobre multiplicación de matrices.

## 16. Fuentes recomendadas

Estas son las referencias primarias más útiles para entender el trabajo original:

- Paper en Nature: [Discovering faster matrix multiplication algorithms with reinforcement learning](https://www.nature.com/articles/s41586-022-05172-4)
- Blog oficial de DeepMind: [Discovering novel algorithms with AlphaTensor](https://deepmind.google/blog/discovering-novel-algorithms-with-alphatensor/)
- Repositorio oficial publicado por DeepMind: [google-deepmind/alphatensor](https://github.com/google-deepmind/alphatensor)

## 17. Verificación local de esta guía

Al momento de redactar esta guía, el repositorio ya validaba localmente:

- recuperación de Strassen `2x2` de rango `7`;
- recuperación de una ruta híbrida `3x3` de rango `26`;
- tests unitarios para factorizaciones, beam search, currículo y cierre exacto del residual.
