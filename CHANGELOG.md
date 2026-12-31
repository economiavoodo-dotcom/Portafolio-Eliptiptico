# Changelog

## 0.25.0 — Apalancamiento y comparación de carteras
- Costo de financiación y de operación dentro de la optimización, según el plazo.
- Comparación de hasta 5 carteras (CLI, pestaña Gradio, HTML y CSV).
- Encogimiento de correlación constante (Ledoit-Wolf 2004); se rechazan matrices singulares.
- Corregido: límites por activo, grupos y cortos en el cálculo principal.
- El mes en curso se excluye; el cálculo principal usa rendimientos simples.

## 0.24.0 — Informes reproducibles
- Añadido `portafolio.reporting.export_rolling_report` para empaquetar resultados existentes del backtest rolling distributivo.
- Exportación HTML legible, siete tablas CSV, manifiesto JSON con universo/periodicidad/parámetros y límites de interpretación.
- Huellas SHA-256 para los archivos del informe y verificación de integridad del ZIP.
- La pestaña de backtest rolling de Gradio ofrece el paquete del informe como descarga.
- Añadido notebook 24 con flujo MT5 MN1 → backtest rolling → informe reproducible.
- No se incorporan datos de mercado ficticios ni costes supuestos: los valores de costes siguen siendo explícitos y configurables.
- La ejecución integral contra MT5 requiere la terminal e históricos del usuario.

## 0.18.0 — Selección fundamental y estadística de instrumentos
- Añadido motor `portafolio.selection` para clasificación sectorial/industrial, filtros fundamentales y estadísticos, y ranking configurable.
- Incorporada selección point-in-time de fundamentales por `available_date`; se excluyen publicaciones posteriores a la fecha de análisis.
- Las estadísticas de mercado se calculan solo con rendimientos MN1 fechados hasta `as_of_date`; se rechaza un índice temporal ausente.
- Añadidos métricas de retorno geométrico, volatilidad, downside deviation, drawdown, asimetría, curtosis y meses positivos/extremos.
- Añadido notebook 18 y plantillas vacías para el maestro de instrumentos y snapshots fundamentales.
- Se documenta que la fuente fundamental es externa y debe identificarse; MT5 se utiliza para precios, no se presume que aporte fundamentales.

- Añade estimadores de covarianza sample, Ledoit–Wolf, OAS y Minimum Covariance Determinant (MCD).
- Devuelve diagnósticos: número de condición, autovalores extremos, definida positiva y shrinkage cuando aplica.
- Integra el estimador seleccionado en cada ventana histórica del backtest rolling y su análisis de sensibilidad.
- No regulariza silenciosamente matrices no definidas positivas ni sustituye un estimador que falle.
- Añade notebook 16 para comparar matrices y pesos GMVP con rendimientos reales exportados desde MT5.
- Añade pruebas de estimadores, diagnósticos, validación de datos y backtest.

# Changelog

## 0.13.0
- Integración de costos detallados en el backtest rolling GMVP: spread, slippage, comisiones y financiación larga/corta.
- Separación temporal: costos de negociación en rebalanceos y financiación en cada periodo mantenido.
- Conversión de costos monetarios a deducciones de retorno mediante un notional explícito.
- Rechazo de configuración simultánea de costos detallados y `transaction_cost_bps` para evitar doble contabilización.
- Sensibilidad rolling compatible con el modelo de costos detallado.
- Nuevo notebook 15 para trabajar con rendimientos reales exportados desde MT5.
- Pruebas deterministas de integración de costos y validación de parámetros.


## 0.6.0 — Modelos lineales multivariantes (Capítulo 9)

- Añade estimación matricial de regresión multivariante y suma de productos cruzados residual.
- Añade estimador insesgado de dispersión cuando se especifica ψ′(0), y fórmula MLE condicionada al modo radial requerido por el libro.
- Añade Wilks Lambda y raíces características para contrastes sobre bloques de coeficientes. La calibración exacta U del capítulo queda pendiente; no se inventa un p-valor.
- Añade esperanza condicional en modelos matriciales elípticos y predictor del modelo de efectos aleatorios; la covarianza condicional exige el factor generador k.
- Añade notebook `07_modelos_lineales_multivariantes.ipynb` y cinco pruebas específicas.

## 0.5.0 — Contrastes de hipótesis (Capítulo 8)

- Añade contrastes multivariantes y documenta las calibraciones disponibles y pendientes.

## 0.4.0 — Estimación de parámetros (Capítulo 7)

- Añade estimación normal, Student-t y estimadores complementarios de dispersión/forma.

## 0.3.0 — Mezclas, formas cuadráticas y caracterización (Capítulos 4–6)

## 0.2.0 — Distribuciones elípticas (Capítulos 1–3)

## 0.1.0 — Estructura inicial de datos, estadística y optimización

## 0.7.0 — Capítulo 10
- Añadido el módulo `optimization/portfolio_theory.py`: GMVP poblacional/muestral, inferencia de riesgo GMVP, representación radial elíptica, contrastes lineales de pesos y parámetros/contraste global de frontera eficiente.
- Añadidos 12 tests específicos del capítulo 10.
- Añadido notebook `08_teoria_de_carteras_capitulo10.ipynb`.
- Las calibraciones se etiquetan por supuesto; no se extrapolan p-valores normales a toda la familia elíptica.


## 0.8.0 — Inferencia computacional de la frontera eficiente (Capítulo 10)

- Añade bootstrap paramétrico normal y Student-t para los parámetros `(R_GMV, V_GMV, s)`.
- Añade intervalos percentiles marginales, matriz de covarianza bootstrap, región conjunta elipsoidal calibrada empíricamente y corrección bootstrap del sesgo.
- Añade notebook `09_inferencia_frontera_eficiente.ipynb` para matrices de rendimientos mensuales reales.
- Se identifica como extensión aproximada: no se presenta como la región exacta del Teorema 10.7 ni como el estimador analíticamente insesgado del Teorema 10.8.


## 0.9.0 — Validación temporal del GMVP (Capítulo 10)

- Añade `rolling_gmvp_backtest`: estimación con ventana histórica, aplicación estrictamente fuera de muestra y rebalanceo configurable.
- Añade turnover de una sola vía y deducción de costes explícitos en puntos básicos; el valor por defecto es cero y no se inventan costes del broker.
- Devuelve pesos por periodo, rendimientos brutos/netos, costes, turnover, índice de riqueza y métricas resumen.
- Añade notebook `10_backtest_rolling_gmvp.ipynb`, conectado a rendimientos MN1 descargados/importados por el usuario.
- Añade pruebas de no-look-ahead, frecuencia de rebalanceo, costes y validación de entradas.
- El backtest cubre GMVP no restringido; no representa ejecución real ni incluye spreads, slippage, financiación o impuestos.


## [0.10.0] — 2026-12-15

### Añadido
- Sensibilidad del GMVP rolling a ventanas, rebalanceo y costes explícitos.
- Métricas anualizadas y estabilidad de pesos por activo.
- Notebook 11 para análisis con datos reales.

### Corregido
- Drawdown máximo del backtest: ahora incluye correctamente el capital inicial como máximo previo.


## [0.11.0] — 2026-12-22

### Añadido
- Límites de peso por activo y grupos personalizados/sectoriales con posibilidad de solapamiento.
- Ventas en corto opcionales, deshabilitadas por defecto.
- Detección de factibilidad mediante programación lineal antes de la optimización.
- Integración de restricciones en cada rebalanceo del backtest rolling y en el análisis de sensibilidad.
- Conversión de configuración YAML por símbolo y grupos.
- Notebooks 12 (optimización restringida) y 13 (comparación rolling libre/restringido).

### Alcance
- No se incluyen todavía spreads, slippage, financiación, margen ni reglas de ejecución específicas del bróker.


## [0.12.0] — 2026-12-22

### Añadido
- Modelo explícito de costos: spread total, slippage, comisión variable/fija y financiación larga/corta.
- Estimación de margen por símbolo mediante tasa de margen o apalancamiento declarado.
- Auditoría de exposición bruta, neta, corta, límites por activo y uso de margen.
- Consulta de metadatos de símbolo desde MT5, sin asumir valores ausentes.
- Notebook 14 y pruebas unitarias para la capa operativa.

### Límites
- Los costos todavía no están integrados en el retorno neto del backtest rolling.
- Los campos MT5 de swap/margen se exponen como metadatos; su conversión depende de modo de cálculo, divisa y especificación del instrumento.
- No se incluyen tarifas predeterminadas ni valores supuestos de Admiral Markets.


## 0.15.0
- Añadida comparación pareada fuera de muestra de estimadores de covarianza.
- Reporta retorno neto anualizado, volatilidad, Sharpe, drawdown, turnover, costes y estabilidad temporal de pesos.
- Añadidas distancias L1 entre asignaciones y diferencias de rendimiento entre pares de estimadores.
- No selecciona automáticamente un estimador; advierte sobre sesgo de selección y necesidad de periodo final intacto.
- Nuevo notebook 17 para ejecutar la comparación con rendimientos exportados desde MT5.

## [0.20.0] — Optimización multiobjetivo de carteras

### Añadido
- Motor `optimize_portfolio_multiobjective` con cinco objetivos: mínimo CVaR histórico, máximo ratio de diversificación, paridad de contribución al riesgo, máximo Sortino y utilidad media-varianza.
- Métricas comparables: retorno geométrico y volatilidad anualizados, Sharpe, Sortino, VaR/CVaR históricos, drawdown, asimetría, curtosis, diversificación y contribuciones de riesgo.
- Restricciones por activo y grupo, control explícito de posiciones cortas, límites de turnover y penalización por rotación frente a pesos de referencia.
- Convención de turnover de una vía y tasa libre de riesgo mensual explícita.
- Notebook 20 conectado a históricos MN1 descargados desde MT5; no incorpora series ficticias.

### Criterios y límites
- La optimización utiliza la ventana histórica completa suministrada y sus métricas son dentro de muestra. No representa validación predictiva.
- CVaR y drawdown son empíricos y dependen de la longitud/representatividad de la muestra.
- Los costes operativos no se descuentan en este módulo; deben incorporarse en el backtest correspondiente.
- No se relajan restricciones automáticamente. Los objetivos de paridad de riesgo y diversificación requieren posiciones largas.

## [0.21.0] — Riesgo distributivo y optimización de colas

### Añadido
- `evaluate_portfolio_distribution`: compara VaR/CVaR empíricos, normales y Student-t; reporta asimetría, curtosis excedente y semidesviaciones de la cartera.
- `optimize_portfolio_elliptical_cvar`: optimiza CVaR paramétrico normal o Student-t con restricciones explícitas por activo y grupo.
- `evaluate_tail_forecast`: evalúa excedencias de VaR y pérdidas de cola en un bloque cronológico fuera de muestra.
- Calibración Student-t consistente con la covarianza muestral mediante conversión a matriz de escala; exige grados de libertad mayores que 2.
- Notebook 21 con división temporal entrenamiento/prueba, comparación de pesos y métricas OOS usando históricos MN1 descargados desde MT5.
- Pestaña Gradio para comparar carteras empíricas, normales y Student-t desde los históricos MN1 locales.

### Límites
- Las familias normal y Student-t elípticas implementadas son simétricas; Student-t permite colas más pesadas, pero no modela asimetría.
- El análisis empírico de asimetría/curtosis depende del tamaño de muestra; una cola al 95% puede contener pocas observaciones mensuales.
- Los grados de libertad Student-t son configurables y requieren análisis de sensibilidad; no se estiman automáticamente en esta versión.
- La evaluación OOS de cobertura VaR es descriptiva y especialmente ruidosa con ventanas cortas.
- No se incorporan distribuciones skew-elliptical ni se afirman resultados ejecutados con el terminal MT5 del usuario.


## [0.22.0] — Distribución asimétrica skew-normal

### Añadido
- `evaluate_skew_normal_distribution`: ajuste por máxima verosimilitud de la skew-normal de Azzalini sobre rendimientos mensuales de cartera; estima forma, localización, escala, VaR y CVaR de cola izquierda.
- `optimize_portfolio_skew_normal_cvar`: minimización de CVaR skew-normal con restricciones explícitas por activo y grupo.
- Notebook 22 con comparación empírica/normal/Student-t/skew-normal y evaluación cronológica OOS desde históricos MN1 de MT5.
- Integración de optimización skew-normal y excedencias VaR OOS en Gradio.

### Límites
- La distribución ajustada es univariante por cartera, no skew-normal multivariante conjunta.
- Mínimo técnico de 36 observaciones; muestras más largas son preferibles para inferencia de asimetría.
- Skew-normal no captura colas pesadas como Student-t; no se implementa skew-t.
- No se declara validación contra el terminal MT5 del usuario.


## [0.23.0] — Validación rolling distributiva y costes

### Añadido
- `rolling_distributional_backtest`: reoptimización walk-forward de normal, Student-t y skew-normal con ventana histórica móvil.
- Fechas OOS pareadas y comunes entre familias; fallo explícito ante ventanas no estimables, sin omisión silenciosa.
- Rendimientos brutos/netos, turnover, costes variables, comisiones fijas y financiación configurable.
- Separación entre validación rolling y holdout final reservado; 12 meses por defecto.
- Tablas de estabilidad de pesos/parámetros y resumen de excedencias VaR/CVaR realizado.
- Notebook 23 y pestaña Gradio para ejecutar el backtest con símbolos MT5 descargados.

### Límites
- Costes por defecto en cero; el usuario debe introducir supuestos reales y no se infiere el broker.
- NAV normalizado a 1 para expresar costes fijos por orden. No incluye todavía conversión FX, fiscalidad ni microestructura Bid/Ask histórica.
- Holdout final separado en el reporte; su uso para seleccionar modelos invalida su carácter de prueba final.
