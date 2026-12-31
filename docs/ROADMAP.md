# Hoja de ruta de implementación

El orden sigue la especificación del proyecto y sus criterios A01–A22. No se declara una fase terminada hasta que sus pruebas pasen con datos reales descargados de MT5.

1. **Datos y catálogo (A01–A04):** descarga MT5, catálogo maestro, calendario y validación. El contraste MN1/D1 no bloquea la descarga ni el análisis MN1; es una comprobación opcional de integridad si se dispone de ambas periodicidades.
2. **Rendimientos y estadística (A05–A06):** transformaciones, alineación, momentos y álgebra matricial.
3. **Distribuciones elípticas (A07–A10):** densidades, mezclas normales, formas cuadráticas y caracterización. El núcleo normal/Student-t de vectores (densidad, momentos, marginales, transformaciones y condicionales) quedó iniciado en 0.2.0; faltan familias adicionales, mezclas, caracterización y pruebas completas.
4. **Estimación e inferencia (A11–A13):** estimadores, contrastes y modelos lineales.
5. **Optimización (A14–A15):** GMVP y frontera eficiente con restricciones verificadas.
6. **Configuración (A17–A19):** universos múltiples, carteras independientes y factibilidad.
7. **Asimetría (A16):** modelos skew y comparación.
8. **Validación (A20–A21):** backtesting temporal sin look-ahead y robustez.
9. **Informes (A22):** resultados reproducibles y trazables.
10. **Interfaz:** ampliación de Gradio una vez estabilizado el motor.

La entrega 0.1.0 implementa una base ejecutable para los pasos 1, 2 y una primera versión del 5–6. No certifica los criterios completos.


## Entrega 0.2.0

- Implementado: normal multivariante y Student-t multivariante; Cauchy como Student-t con df=1.
- Implementado: log-densidad/densidad, simulación, media/covarianza cuando existen, marginales, transformaciones afines y condicionales.
- Pruebas automatizadas: 9 superadas.
- Pendiente: generadores elípticos generales, catálogo ampliado de familias del libro, mezclas normales, formas cuadráticas, caracterización y estimación/inferencia.


## Entrega 0.3.0

- Capítulo 4: mezcla de escala normal con variable positiva general y mezcla finita de normales multivariantes. Se distingue explícitamente que una mezcla gaussiana arbitraria no tiene por qué ser elíptica.
- Capítulo 5: evaluación de formas cuadráticas, rango matricial, resumen descriptivo y simulación Monte Carlo de la distribución de Q bajo un modelo elíptico. La simulación no se presenta como ley exacta.
- Capítulo 6: diagnósticos muestrales de invariancia ortogonal y dependencia entre proyecciones, inspirados en los resultados de caracterización. No sustituyen los teoremas poblacionales ni constituyen por sí solos pruebas concluyentes.
- Notebook: `04_mezclas_formas_cuadraticas_caracterizacion.ipynb`.
- La entrega no declara completados todos los resultados matriciales de los capítulos 4–6; cubre una primera implementación vectorial computacional.


## Entrega 0.4.0 — Estimación (Capítulo 7)

- [x] MLE normal multivariante y covarianza muestral insesgada.
- [x] MLE Student-t con df fijo y actualización iterativa de localización/scatter.
- [x] Resultados MLE matriciales del capítulo 7 con z_h explícito.
- [x] Estimadores complementarios Ledoit-Wolf, OAS y Tyler con distinción entre covarianza, dispersión y forma.
- [x] Notebook de estimación conectado a rendimientos MN1 reales, sin datos sintéticos en el flujo del usuario.
- [ ] Estudio computacional de propiedades distribucionales de los estimadores e intervalos de confianza.
- [ ] Estimación de df y comparación formal de modelos por criterios de información/validación fuera de muestra.

Siguiente bloque: Capítulo 8 — contrastes de hipótesis, una vez revisadas las pruebas de estimación.


## Entrega 0.5.0 — Capítulo 8, primera cobertura computacional

- [x] Hotelling T² para una muestra.
- [x] Correlación simple, parcial y múltiple.
- [x] Estadístico de proporcionalidad de covarianza/dispersión.
- [x] Estadístico de independencia entre bloques.
- [x] Igualdad de medias entre grupos (Wilks con aproximación Bartlett).
- [x] Igualdad de covarianzas entre grupos (Box M con corrección Bartlett).
- [x] Estadístico conjunto de igualdad de medias y covarianzas.
- [ ] Cuantiles U y calibración completa de LRT multigrupo.
- [ ] Contrastes de una muestra dependientes del generador radial ψ.
- [ ] Regiones críticas exactas para correlación no nula y otros criterios del capítulo.

Siguiente bloque: completar las calibraciones pendientes del capítulo 8 y desarrollar el capítulo 9 (modelos lineales multivariantes).

## Entrega 0.6.0 — Capítulo 9, modelos lineales multivariantes

- [x] Estimador matricial de coeficientes `B_hat = X Z' (Z Z')^-1` y matriz residual E.
- [x] Estimador insesgado de dispersión condicionado a `psi'(0)` y existencia del segundo momento.
- [x] Fórmula MLE de dispersión condicionada al modo radial `z_hat` requerido por el capítulo.
- [x] Wilks Lambda y raíces características para contrastar un bloque de coeficientes con los demás como nuisance.
- [x] Esperanza condicional en el modelo matricial elíptico.
- [x] Predictor de media cuadrática del modelo de efectos aleatorios y covarianza condicional cuando se suministra el factor `k` del generador.
- [ ] Calibración exacta de la distribución `U_{p,q1,n-q}` para el LRT del capítulo 9.2.
- [ ] Propiedades distribucionales completas de los estimadores, resultados de optimalidad y calibración específica por generador.
- [ ] Validación de las rutinas con matrices de rendimientos reales y diseños de regresión elegidos para el caso financiero.

Siguiente bloque: Capítulo 10 — aplicación de distribuciones elípticas a teoría de carteras, con foco en la distribución de los pesos GMVP y medidas de riesgo coherentes con las hipótesis del modelo.


## Entrega 0.7.0 — Capítulo 10, teoría de carteras

- [x] GMVP poblacional a partir de la matriz de covarianza, con validación de definida positiva.
- [x] GMVP muestral usando covarianza muestral insesgada (ddof=1).
- [x] Intervalo exacto normal para la varianza poblacional GMVP y contraste unilateral contra un benchmark de riesgo.
- [x] Representación elíptica del pivote de riesgo `Q = R^2 B`, con `B ~ Beta((n-k)/2, (nk-n+k)/2)` independiente de la variable radial. Se requiere suministrar el generador radial para simulación; no se inventa una calibración genérica.
- [x] Contraste lineal general `H0: L w_GMVP = r` y regiones marginales para combinaciones lineales de pesos. El contraste F del libro es distribution-free bajo sus supuestos matriciales elípticos absolutamente continuos.
- [x] Parámetros de la frontera eficiente de Markowitz: retorno y varianza GMVP, y parámetro `s` en `(R-R_GMV)^2 = s(V-V_GMV)`.
- [x] Contraste global exacto `H0: s=0` mediante F, bajo el modelo matricial elíptico del capítulo.
- [x] Notebook `08_teoria_de_carteras_capitulo10.ipynb`, que exige rendimientos mensuales obtenidos desde MT5/archivo del usuario y no genera datos financieros ficticios.
- [ ] Distribución y propiedades completas de la frontera estimada, región de confianza conjunta y estimador insesgado de la frontera (secciones 10.4.2–10.4.4).
- [ ] Calibración radial específica y evaluación empírica de los pivotes con modelos elípticos ajustados.
- [ ] Validación fuera de muestra de estabilidad de pesos GMVP y sensibilidad a ventanas de estimación.

**Alcance:** la entrega cubre los núcleos computacionales principales de las secciones 10.2, 10.3 y 10.4.5; no declara completo todo el capítulo 10. Las inferencias normales se etiquetan como normales, y los resultados elípticos solo se aplican bajo las condiciones del libro.


## Entrega 0.8.0 — Inferencia de la frontera eficiente

- [x] Bootstrap paramétrico normal y Student-t para `(R_GMV, V_GMV, s)`.
- [x] Intervalos percentiles marginales y región conjunta aproximada mediante distancia de Mahalanobis bootstrap.
- [x] Corrección bootstrap del sesgo de los parámetros, etiquetada como tal.
- [x] Notebook 09 para trabajar con rendimientos mensuales reales importados por el usuario/MT5.
- [ ] Procedimiento exacto del Teorema 10.7: requiere implementar la inversión de la distribución no central F para `s` y la integración sobre el generador radial, además de la región geométrica completa en el plano media-varianza.
- [ ] Estimador analíticamente insesgado del Teorema 10.8, que requiere `E(r^2)` y `E(r^-2)` y validar sus condiciones de existencia.
- [ ] Prueba formal de selección del modelo elíptico de la sección 10.2.3 (Heathcote–Cheng–Rachev y momentos de Fang–Zhang); por ahora no se declara implementada.

**Advertencia metodológica:** la entrega 0.8.0 añade inferencia bootstrap aproximada. No declara terminado el capítulo 10 ni sustituye los resultados exactos del libro.


## Entrega 0.9.0 — Validación temporal del GMVP

- [x] Backtest rolling fuera de muestra: en cada periodo los pesos se estiman únicamente con observaciones anteriores.
- [x] Frecuencia de rebalanceo configurable y mantenimiento de pesos entre rebalanceos.
- [x] Turnover de una sola vía y costes explícitos en puntos básicos (sin valores de broker inventados).
- [x] Resultados por periodo: pesos, retornos brutos/netos, costes, turnover e índice de riqueza.
- [x] Notebook `10_backtest_rolling_gmvp.ipynb` basado en rendimientos MN1 reales del usuario/MT5.
- [ ] Validación integrada con series descargadas directamente de MT5 y revisión de ajustes corporativos.
- [ ] Costes de ejecución reales: spread, slippage, comisiones, financiación y fiscalidad por instrumento/broker.
- [ ] Estabilidad de pesos y sensibilidad sistemática a ventanas/rebalanceo.
- [ ] Teorema 10.7 exacto, Teorema 10.8 analíticamente insesgado y procedimiento de selección elíptica de 10.2.3. Estas piezas siguen pendientes; las ecuaciones extraídas disponibles presentan corrupción OCR que impide codificarlas con rigor sin una fuente matemática legible.

**Alcance:** 0.9.0 añade una validación temporal inicial y útil del GMVP. No declara completo el capítulo 10 ni reemplaza las inferencias exactas pendientes.


## Entrega 0.10.0 — Sensibilidad y estabilidad del GMVP

- [x] Análisis en rejilla de ventanas de estimación, frecuencia de rebalanceo y costes de transacción.
- [x] Métricas comparables: retorno y volatilidad anualizados, Sharpe, drawdown, turnover y costes.
- [x] Estabilidad de pesos por activo: media y desviación estándar de los pesos fuera de muestra.
- [x] Corrección del cálculo de drawdown para incluir el capital inicial como máximo previo.
- [x] Notebook `11_sensibilidad_gmvp_rolling.ipynb` para rendimientos reales importados.
- [ ] Validación en un periodo final reservado, separado de la selección de parámetros.
- [ ] Restricciones configurables por activo/grupo y comparación contra GMVP no restringido.

**Alcance:** análisis de sensibilidad descriptivo; no optimiza ni selecciona automáticamente parámetros. Todas las configuraciones deben compararse con criterios de riesgo y estabilidad, y validarse en datos no usados para elegirlas.


## Entrega 0.11.0 — Backtesting rolling restringido

- [x] Límites individuales por activo y grupos explícitos, incluidos grupos solapados.
- [x] Ventas en corto deshabilitadas por defecto y habilitadas solo con límites negativos explícitos.
- [x] Detección previa de restricciones incompatibles; no se relajan automáticamente.
- [x] Aplicación de restricciones en cada ventana de estimación del backtest rolling.
- [x] Análisis de sensibilidad compatible con las mismas restricciones.
- [x] Comparación de GMVP libre y restringido con idénticas fechas fuera de muestra.
- [ ] Incorporar costes de ejecución, financiación, margen y reglas específicas de MT5/broker.
- [ ] Añadir validación temporal final reservada, no utilizada en la selección de parámetros.
- [ ] Completar las inferencias exactas pendientes del capítulo 10 cuando se disponga de las fórmulas legibles de los teoremas 10.7 y 10.8.


## Entrega 0.12.0 — Capa operativa inicial

- [x] Descomposición de costos de spread, slippage, comisión y financiación.
- [x] Estimación de margen con parámetros explícitos por símbolo.
- [x] Auditoría de exposición bruta/neta/corta y límites por activo/margen.
- [x] Lectura de metadatos de símbolos desde MT5.
- [ ] Integrar los costos detallados al backtest rolling, manteniendo compatibilidad con el costo bps legado y evitando doble contabilización.
- [ ] Traducir swaps y margen MT5 a moneda de cuenta según `swap_mode`, `margin_currency`, conversión FX y reglas de contrato.
- [ ] Validar con metadatos y ejecuciones reales exportados de la cuenta MT5 del usuario.

**Alcance:** no se afirman costos ni márgenes reales de Admiral Markets. Las entradas deben proceder de la cuenta/símbolo real y conservar fecha de captura.


## 0.13.0 — Integración de costos en backtesting
- [x] Costos detallados por rebalanceo: spread, slippage y comisión.
- [x] Financiación larga/corta por periodo mantenido.
- [x] Retorno bruto, deducciones desglosadas y retorno neto.
- [x] Sensibilidad rolling con costos detallados.
- [ ] Conversión de divisas y reglas específicas de swaps/margen del broker.
- [ ] Ejecución basada en ticks Bid/Ask y tamaños/steps de volumen MT5.


## Entrega 0.14.0 — Estimación de covarianza
- [x] Covarianza muestral insesgada, Ledoit–Wolf, OAS y MCD robusto.
- [x] Diagnósticos de condición numérica, autovalores y definida positiva.
- [x] Selección del estimador dentro de cada ventana del backtest rolling y análisis de sensibilidad.
- [x] Notebook de comparación con rendimientos reales importados desde MT5.
- [ ] Evaluar estimadores en un periodo final reservado y comparar estabilidad de pesos y resultados netos.
- [ ] Investigar estimadores robustos alternativos y tratamiento de colas/regímenes sin introducir look-ahead.

**Alcance:** los estimadores shrinkage pueden estabilizar matrices mal condicionadas, pero no garantizan por sí solos mejores resultados fuera de muestra. MCD es una alternativa robusta opcional, no un reemplazo universal.


## 0.15.0 — Comparación OOS de estimadores
- [x] Backtests pareados con fechas fuera de muestra idénticas.
- [x] Métricas de rendimiento neto, riesgo, drawdown, turnover y estabilidad de pesos.
- [x] Distancia entre asignaciones y diferencias de retorno por pares.
- [x] Notebook conectado a CSV exportado desde MT5; sin datos de mercado sintéticos.
- [ ] Validación final en un periodo temporal reservado, no usado para elegir estimador.


## 0.18.0 — Selección fundamental y cuantitativa
- [x] Clasificación por sector e industria como dimensiones centrales del universo.
- [x] Filtros configurables para valoración, rentabilidad, crecimiento, calidad, solvencia y liquidez.
- [x] Estadísticos MN1 por instrumento: retorno geométrico, volatilidad, downside deviation, drawdown, asimetría, curtosis y extremos.
- [x] Corte point-in-time de fundamentales por fecha de disponibilidad y de precios por fecha de observación.
- [x] Ranking transversal ponderado por percentiles y registro de elegibilidad/rechazo.
- [x] Notebook 18 y plantillas de entrada sin datos ficticios.
- [ ] Conectar un proveedor fundamental concreto (API/archivo), con identificadores, licencias, cobertura, timestamps y control de revisiones.
- [ ] Implementar clasificación sectorial automática y mapeo de símbolos MT5 a identificadores corporativos (ticker/ISIN/CIK u otro), con revisión de cambios de ticker.
- [ ] Añadir comparación relativa por industria y normalización sectorial de múltiplos/márgenes.
- [ ] Validar disponibilidad histórica point-in-time y sesgo de supervivencia del universo.
- [ ] Persistir snapshots y decisiones de selección para reproducibilidad.

**Alcance 0.18.0:** el motor de cribado está implementado, pero no descarga por sí solo fundamentales ni asigna sectores a símbolos MT5. No se inventa una fuente de fundamentales. El siguiente bloque debe resolver proveedor y mapeo de instrumentos antes de tratar el screener como automático.


## 0.19.0 — Modelos lineales multivariantes aplicados a instrumentos MN1
- [x] Diagnósticos de ajuste por empresa: R², R² ajustado, RMSE y desviación residual.
- [x] Matriz de correlación de residuos y diagnóstico de colinealidad del diseño.
- [x] Predicción matricial y evaluación temporal holdout sin mezcla de observaciones.
- [x] Notebook 19 conectado a los históricos MN1 descargados desde MT5.
- [ ] Añadir pruebas de estabilidad de coeficientes con ventanas rolling y expanding.
- [ ] Añadir errores estándar robustos a heterocedasticidad y autocorrelación, con calibración documentada.
- [ ] Evaluar regularización (ridge/lasso) con selección de hiperparámetros anidada temporalmente.
- [ ] Desarrollar modelos dinámicos y retardos solo cuando la hipótesis económica y el tamaño muestral lo justifiquen.
- [ ] Integrar exposiciones y residuos como variables de selección cuantitativa sin confundir asociación con causalidad.

**Alcance:** OLS multivariante con métricas descriptivas y holdout cronológico. No se presenta como modelo causal ni como señal predictiva operativa.


## 0.20.0 — Optimización multiobjetivo
- [x] Minimización de CVaR histórico.
- [x] Maximización del ratio de diversificación.
- [x] Paridad de contribución al riesgo con presupuestos configurables.
- [x] Maximización de Sortino y utilidad media-varianza.
- [x] Restricciones por activo/grupo, límite y penalización de turnover.
- [x] Métricas de retorno, volatilidad, colas, drawdown y contribuciones de riesgo.
- [x] Notebook 20 con precios MN1 reales descargados desde MT5.
- [ ] Backtest rolling pareado para comparar objetivos en fechas OOS idénticas.
- [ ] Costes operativos netos, financiación y margen integrados en comparación de objetivos.
- [ ] Validación final intacta para evitar seleccionar el objetivo por su desempeño en el mismo periodo.
- [ ] Optimización robusta con incertidumbre en medias/covarianzas y estabilidad de pesos.

**Alcance:** esta versión genera soluciones retrospectivas dentro de muestra. No selecciona automáticamente un objetivo ganador ni declara superioridad predictiva. La etapa siguiente debe comparar objetivos fuera de muestra, con fechas, restricciones y costes homogéneos.

## 0.21.0 — Riesgo distributivo y colas
- [x] Comparación de VaR/CVaR empíricos, normales y Student-t.
- [x] Diagnóstico empírico de asimetría, curtosis excedente y semidesviaciones.
- [x] Optimización paramétrica CVaR normal y Student-t con restricciones por activo/grupo.
- [x] Evaluación de excedencias VaR y pérdidas de cola en bloque cronológico OOS.
- [x] Notebook 21 conectado a descargas MN1 de MT5.
- [x] Pestaña Gradio para comparación distributiva y OOS.
- [ ] Estimar grados de libertad Student-t y validar su estabilidad temporal sin look-ahead.
- [ ] Implementar y validar modelos asimétricos (skew-elliptical o alternativas) antes de incorporarlos al optimizador.
- [ ] Backtest rolling pareado de los supuestos distributivos con costes y periodo final intacto.
- [ ] Estudiar EVT/POT para extrapolación de cola, controlando tamaño de muestra y umbrales.

**Alcance:** normal y Student-t elípticas son simétricas; la asimetría se diagnostica empíricamente, no se modela paramétricamente en esta versión. Los resultados OOS dependen del tamaño del bloque de prueba y no constituyen garantía de cobertura futura.


## Secuencia de entregas 0.19.0 en adelante

- [x] **0.19.0 — Modelos lineales multivariantes MN1.**
- [x] **0.20.0 — Optimización multiobjetivo.**
- [x] **0.21.0 — Comparación de riesgo distributivo empírico, normal y Student-t.**
- [x] **0.22.0 — Distribución asimétrica skew-normal univariante de cartera y optimización CVaR.**
- [x] **0.23.0 — Validación rolling pareada:** estabilidad de parámetros y pesos, backtesting de VaR/CVaR, costes operativos configurables y reporte separado del holdout final.
- [x] **0.24.0 — Informes reproducibles:** tablas, gráficos, metodología, métricas, trazabilidad y exportación HTML/CSV/JSON con hashes.
- [ ] **0.25.0 — Gradio integrado:** flujo completo MT5 → selección de instrumentos → configuración → optimización → validación → informes.

**Nota de alcance 0.22.0:** la skew-normal implementada se ajusta a los rendimientos univariantes de cada cartera candidata. No equivale a un modelo skew-elliptical multivariante ni incorpora skew-t.


## 0.23.0 — Validación rolling distributiva

- [x] Reoptimización walk-forward mensual de modelos normal, Student-t y skew-normal, sin look-ahead.
- [x] Comparación pareada en las mismas fechas OOS y universo de instrumentos.
- [x] Rendimientos brutos/netos, turnover unidireccional y costes configurables de spread, slippage, comisión y financiación.
- [x] Reporte de validación rolling separado de los últimos 12 meses de holdout final (configurable).
- [x] Estabilidad temporal de pesos y parámetros; cobertura VaR y pérdidas de cola realizadas.
- [x] Notebook 23 y pestaña Gradio.
- [ ] Costes históricos por instrumento desde MT5, conversión FX, impuestos y datos Bid/Ask.
- [ ] Evaluación estadística formal de cobertura VaR y diferencias de rendimiento con potencia suficiente; MN1 puede dejar muestras de cola pequeñas.

**Alcance:** holdout final reportado por separado y no debe usarse para seleccionar el modelo. En el backtest prequential, meses ya observados pueden incorporarse a las ventanas posteriores. No se afirma validación con la cuenta MT5 del usuario.


## 0.24.0 — Informes reproducibles

- [x] Exportación HTML de resultados de validación rolling distributiva.
- [x] CSV íntegros de resumen, segmentos, detalle mensual, pesos, estabilidad y metodología.
- [x] Manifiesto JSON con parámetros, universo, fuente declarada y límites de interpretación.
- [x] Huellas SHA-256 y verificación de integridad del paquete ZIP.
- [x] Integración de descarga del informe en la pestaña Gradio de backtest rolling.
- [x] Notebook 24 para reproducir análisis MN1 e informes desde datos descargados de MT5.
- [ ] Inspección visual del informe y ejecución end-to-end con los históricos/terminal MT5 del usuario.

**Alcance:** el generador empaqueta resultados ya calculados; no sustituye la ejecución del backtest ni valida por sí mismo la calidad de los precios, fundamentales o costes introducidos.
