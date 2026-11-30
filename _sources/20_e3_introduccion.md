# 20. Entregable 3: introducción

Los capítulos 20 a 32 forman el Entregable 3. Los capítulos 20 a 31 siguen uno a uno la estructura pedida (capítulos 0 a 11 del enunciado); el 32 añade un segundo intento, la opción B:

| Enunciado | Capítulo del libro | Contenido |
|---|---|---|
| 0. Introducción | 20 | Objetivo, preguntas y resumen de resultados |
| 1. Correcciones | 21 | Trazabilidad de correcciones del E2, auditoría de fuga, congelamiento |
| 2. Datos | 22 | Partición de TrashNet y los tres conjuntos adicionales |
| 3. Benchmark | 23 | Configuraciones, semillas nuevas y artefactos exportados |
| 4. Literatura y novedad | 24 | Matriz de búsqueda y trabajos más cercanos |
| 5. Diseño | 25 | NAGFuse: limitación, mecanismo e hipótesis |
| 6. Implementación | 26 | Código, pruebas y demostración formal |
| 7. Protocolo y validación | 27 | Preregistro, potencia y pruebas de hipótesis |
| 8. Evaluación ampliada | 28 | Robustez, conjuntos adicionales, ablación, calibración |
| 9. Dashboard | 29 | Aplicación desplegada |
| 10. Conclusiones | 30 | Respuestas, límites y trabajo futuro |
| 11. Reproducibilidad | 31 | Entorno, artefactos, autoría y uso de herramientas |
| — | 32 | Opción B: segundo intento con otras ramas (protocolo v4) |

**Dashboard desplegado:** https://nagfuse-trashnet-le11.onrender.com

## 20.1 Objetivo

El E2 dejó una limitación medida con inferencia: con ruido gaussiano de $\sigma = 0.05$ las CNN de la familia pierden entre 0.30 y 0.67 de F1 macro, mientras ViT-B16 pierde 0.04. El E3 propone un modelo original, **NAGFuse** (*Noise-Adaptive Gated Fusion*), que combina ViT-B/16 y EfficientNet-B0 con una compuerta guiada por un estimador del nivel de ruido, y lo compara con la familia completa del E2 bajo un protocolo preregistrado.

## 20.2 Contribuciones

1. **NAGFuse**, una fusión de ViT-B/16 y EfficientNet-B0 cuyo peso de mezcla lo fija, sin parámetros entrenables, un estimador del nivel de ruido (MAD de los coeficientes diagonales de Haar), con contracción de ondícula solo en la rama sensible al ruido (capítulos 25 y 26).
2. **Dos propiedades demostradas y verificadas numéricamente:** una cota de error del estimador (Teorema 1, con la desigualdad DKW) y la garantía de que con ruido fuerte la mezcla coincide con la rama robusta (Teorema 2) (capítulo 26).
3. **Una comparación preregistrada** contra la familia completa del E2 (12 rivales, 12 a 20 semillas, tres pruebas por contraste, Holm, TOST, Friedman–Nemenyi, conformal) que identifica qué parte del mecanismo funciona y cuál no (capítulos 27 y 28).
4. **Un dashboard y un análisis reproducibles** que leen la misma tabla maestra que este libro, con prueba automática de consistencia (capítulos 29 y 31).

## 20.3 Preguntas

- **P1 (H1).** ¿NAGFuse supera en F1 macro limpio a cada uno de los 12 rivales (10 modelos y 2 baselines) por más de $\delta = 0.02$?
- **P2 (H2).** ¿Los supera con ruido $\sigma = 0.05$?
- **P3 (H3).** ¿Es no inferior al mejor rival en limpio?
- **P4 (mecanismo).** ¿Funciona por las razones previstas? Se contrasta con cinco predicciones secundarias y una ablación.
- **P5 (generalización).** ¿Se mantiene la ventaja en tres conjuntos de otra procedencia, sin reentrenar?

## 20.4 Resumen de resultados

Se entrenaron 144 corridas nuevas (19.1 h de GPU A100) y se analizaron junto con las 88 del E2: 20 semillas para NAGFuse y los cinco rivales más cercanos, 12 para el resto.

- **H1 no se cumple en su forma fuerte.** NAGFuse (F1 $0.9365 \pm 0.011$) supera a 9 de 12 rivales, pero empata con RWCNet ($-0.0004$) y ViT-B16 ($+0.0002$). La condición de superioridad sobre toda la familia (R3) no se alcanza.
- **H3 se cumple.** NAGFuse es equivalente al mejor rival, RWCNet, dentro de $\pm\delta$ (TOST $p < 0.001$).
- **H2 se cumple frente a todas las CNN** (ventajas de 0.12 a 0.76), pero no frente a ViT-B16 ($+0.012$, no significativo).
- **El mecanismo se verifica en parte.** El estimador detecta el ruido como predice el Teorema 1 y la contracción de Haar protege a la rama convolucional. Con $\sigma = 0.05$, sin embargo, la compuerta casi no aporta (P1 falla); su efecto aparece con $\sigma = 0.10$.
- **En los conjuntos adicionales NAGFuse es peor que ViT-B16** (entre $-0.06$ y $-0.07$), aunque supera a las CNN.

El trabajo se sustenta por tanto en el hallazgo alternativo declarado antes de los experimentos (`estandar.md`): robustez frente a las CNN sin pérdida en limpio, no inferioridad frente al mejor rival y una verificación del mecanismo que identifica qué parte funciona y cuál no.

## 20.5 Segundo intento: opción B

Tras conocer los resultados de A, el docente nos recomendó explorar combinaciones de modelos o metodologías y dejó a nuestro criterio contar con planes alternativos. Registramos un segundo intento (protocolo v4, capítulo 32): el mismo mecanismo con otras ramas, elegidas con un piloto en validación (Swin-S + EfficientNet-B0, NAGFuse-B), y una decisión con $\alpha_B = 0.025$ por haber usado dos veces el mismo conjunto de prueba.

- **R3 tampoco se cumple con B.** NAGFuse-B (F1 $0.9477$, 20 semillas) supera a 10 de los 12 rivales. Frente a ViT-B16 (+0.0115) y RWCNet (+0.0109) la diferencia es positiva y su IC excluye el cero, pero es menor que $\delta$.
- **B supera a A en limpio** (+0.011, exploratorio), tiene mayor media que A en los tres conjuntos adicionales y la mejor media de la familia en RealWaste y Garbage v2. Cumple el criterio de consistencia entre conjuntos, que A no cumplía. Con ruido $\sigma = 0.05$ coincide con A; con $\sigma = 0.10$ queda por debajo de A y de ViT-B16.
- **Las condiciones de B se declaran en el capítulo 32:** exposición previa del conjunto de prueba, hardware mezclado (A100 y T4) y una ejecución que empezó después de la hora de corte registrada.
