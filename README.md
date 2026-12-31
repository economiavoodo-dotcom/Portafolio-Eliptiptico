# Modelos elípticos, inferencia estadística y optimización de carteras

**Versión de implementación: 0.25.0**

## Apalancamiento y comparación de carteras (0.25.0)

Define hasta 5 carteras en `config/settings.yaml` y ejecuta `python -m portafolio.cli compare`, o usa la pestaña "Comparar carteras". Las tasas del ejemplo son ilustrativas: sustitúyelas por las de tu broker (no se leen los swaps de MT5).

- Los pesos suman 100% y la exposición de cada activo es peso × apalancamiento.
- En GMVP el apalancamiento cambia riesgo, retorno y costo, **no las proporciones**.
- En `max_sharpe` y `target_return` las proporciones dependen de las tasas, del costo de operar y del plazo.
- El costo de operar se reparte entre los meses del plazo. No se compone ni se modela la llamada de margen.

Proyecto Python modular. MT5 es la fuente operativa de precios; los archivos MN1/D1 aportados se conservan como material de prueba y no son necesarios para ejecutar la descarga.

## Qué incluye esta entrega

- Conector de descarga desde MetaTrader 5 (símbolos, periodicidad y fechas configurables).
- Catálogo de instrumentos y almacenamiento local de OHLC descargado.
- Validación de precios y barras OHLC; los problemas se reportan, nunca se corrigen o eliminan silenciosamente.
- Rendimientos simples y logarítmicos con frecuencia mensual por defecto.
- Estadística descriptiva y estimación de media/covarianza muestral.
- Modelos lineales multivariantes (capítulo 9): estimación OLS matricial, matrices de error e hipótesis sobre bloques de coeficientes, medias condicionales y predictor de efectos aleatorios.
- Motor elíptico inicial: normal multivariante y Student-t multivariante (Cauchy como caso df=1), densidad/log-densidad, simulación, marginales, transformaciones afines y condicionales.
- Control explícito de existencia de media y covarianza; distinción entre matriz de dispersión y covarianza.
- Optimizador GMVP y frontera eficiente con restricciones lineales explícitas.
- Configuración independiente de universos y carteras en YAML.
- Esqueleto de investigación/validación Jupyter y una interfaz Gradio mínima.
- Informes reproducibles de validación rolling: HTML, CSV completos, manifiesto de parámetros y hashes SHA-256.
- Pruebas unitarias para cálculos deterministas.
- Capa operativa parametrizada: spread, slippage, comisiones, financiación, estimación de margen y auditoría de exposiciones.

Esta entrega establece una base ejecutable; **no afirma que estén implementados los 11 capítulos ni los 22 criterios de aceptación**. Los capítulos 1–9 cuentan con componentes implementados de alcance desigual; no se declaran completos todos sus teoremas ni calibraciones. Los capítulos 10–11 y la validación integral de los 22 criterios siguen pendientes.

## Requisitos

- Windows 11 recomendado.
- Python 3.11 o 3.12.
- MetaTrader 5 de escritorio instalado, abierto y conectado a la cuenta/servidor del bróker.
- Los símbolos deben existir en el Market Watch de MT5; algunos brókeres usan sufijos.

## Instalación en Windows (PowerShell)

```powershell
cd portafolio_eliptico
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[all]"
```

Si PowerShell bloquea la activación, ejecutar en esa terminal `Set-ExecutionPolicy -Scope Process Bypass` y activar de nuevo.

## Primera ejecución

1. Abre MetaTrader 5 y verifica que esté conectado.
2. Copia `config/settings.example.yaml` como `config/settings.yaml` y ajusta símbolos, fechas y periodicidad.
3. Ejecuta:

```powershell
python -m portafolio.cli download --config config/settings.yaml
python -m portafolio.cli validate --config config/settings.yaml
python -m portafolio.cli analyze --config config/settings.yaml
```

Los datos descargados se guardan en `data/raw/` como CSV y el catálogo en `data/catalog.csv`. No se incluyen credenciales; el conector utiliza la sesión local abierta de MT5. Para inicializar una terminal concreta se puede configurar `mt5.path`.

## Informes reproducibles

El módulo `portafolio.reporting.export_rolling_report` exporta los resultados de `rolling_distributional_backtest` a un ZIP con informe HTML, tablas CSV, manifiesto JSON y hashes SHA-256. La pestaña de backtest rolling de Gradio genera el mismo paquete descargable. El informe conserva los resultados calculados y no inventa datos ni reestima modelos.

Notebook: `notebooks/24_informes_reproducibles_mn1.ipynb`. Requiere históricos MN1 descargados desde MT5.

## Jupyter y Gradio

```powershell
jupyter lab
python app.py
```

La app es una interfaz inicial de consulta/ejecución del flujo, no sustituye la configuración YAML ni la validación del motor.

## Configuración de universos y carteras

Cada universo define símbolos y filtros descriptivos. Cada cartera apunta a un universo y tiene parámetros propios. Las restricciones de grupo se reservan a sector, industria y etiquetas personalizadas; país, región, moneda y tipo de activo son filtros de selección, no restricciones de grupo.

Las restricciones incompatibles o no factibles producen error visible. El optimizador no las relaja automáticamente.

## Alcance y honestidad estadística

- La frecuencia principal es MN1. No se usan rendimientos diarios como observaciones independientes de la estimación principal.
- No se rellenan precios faltantes con cero.
- No se eliminan outliers automáticamente.
- La matriz muestral no se etiqueta como estimación regularizada.
- No se inventan comisiones, dividendos ni ajustes corporativos.
- MT5 puede entregar precios de CFD y precios no ajustados; el estado de ajuste debe verificarse por instrumento.
- El código no envía órdenes ni ejecuta operaciones.

## Estado de implementación

| Componente | Estado |
|---|---|
| Descarga MT5 OHLC | Implementado; requiere MT5 local para prueba integrada |
| Catálogo / persistencia CSV | Implementado |
| Validación OHLC | Implementado |
| Rendimientos | Implementado |
| Media y covarianza muestral | Implementado |
| GMVP / frontera eficiente | Implementación inicial |
| Múltiples universos/carteras | Configuración independiente inicial |
| Distribuciones elípticas completas | Pendiente |
| Inferencia capítulos 8–9 | Pendiente |
| Asimetría capítulo 11 | Pendiente |
| Backtesting rolling GMVP | Implementación inicial fuera de muestra; falta validación con MT5 y costes reales |
| Costos operativos y exposición | Calculadora explícita; no conectada todavía al retorno neto rolling |
| Margen | Estimador por símbolo con tasa o apalancamiento explícitos |
| Metadatos de símbolo MT5 | Consulta de especificaciones disponibles en el terminal |
| Informes reproducibles rolling (HTML/CSV/manifiesto/hashes) | Implementado en 0.24.0 |

Consulta `docs/ROADMAP.md` para el orden de desarrollo.

## Motor elíptico 0.3.0

La clase `portafolio.distributions.EllipticalDistribution` admite `family="normal"` o `family="student_t"`. En Student-t, `scale` representa dispersión; la covarianza solo existe si `df > 2` y vale `df/(df-2) * scale`. La media existe si `df > 1`; para df=1 se obtiene la Cauchy multivariante. Las densidades requieren una matriz scale definida positiva. Las transformaciones afines requieren rango fila completo para evitar producir una distribución degenerada no cubierta por la densidad actual.

Notebook: `notebooks/03_distribuciones_elipticas.ipynb`. Requiere históricos MN1 descargados desde MT5; no crea datos de mercado ficticios. El parámetro df del ejemplo se declara explícitamente y no se presenta como estimado.


## Módulos nuevos en 0.3.0

- `portafolio.distributions.NormalScaleMixture`: mezcla de escala normal con mezcla positiva definida por el usuario.
- `portafolio.distributions.FiniteNormalMixture`: mezcla finita de normales multivariantes, con densidad, simulación y momentos.
- `portafolio.statistics.quadratic_forms`: formas cuadráticas, rango, resumen y simulación Monte Carlo.
- `portafolio.distributions.characterization`: diagnósticos muestrales de invariancia ortogonal y dependencia entre proyecciones.
- Notebook `04_mezclas_formas_cuadraticas_caracterizacion.ipynb`.

Los diagnósticos de caracterización son evidencia exploratoria, no demostraciones de independencia poblacional ni pruebas definitivas de normalidad.


## Motor de estimación 0.4.0 — Capítulo 7

Se incorpora `portafolio.statistics.estimation` con: 

- MLE normal multivariante (dispersión con divisor n) y covarianza muestral insesgada (divisor n−1), diferenciadas explícitamente.
- MLE Student-t multivariante mediante actualizaciones iterativas de localización y dispersión, con grados de libertad fijados explícitamente por el usuario.
- Estimadores Ledoit-Wolf y OAS como regularización complementaria; sus matrices no se etiquetan como covarianza muestral.
- Estimador de forma de Tyler, normalizado a traza p; no identifica escala absoluta y no se presenta como covarianza.
- Resultados matriciales del capítulo 7: MLE de localización no restringida, localización común y dispersión de fila para el modelo matricial elíptico cuando se proporciona z_h.
- Registro de convergencia, iteraciones, log-verosimilitud cuando aplica y notas de interpretación.

Notebook: `notebooks/05_estimacion_parametros.ipynb`. Requiere un CSV real de rendimientos MN1 generado por el flujo de MT5 en `data/processed/returns_mn1.csv`. Si no existe, el notebook informa que no hay datos y no crea observaciones artificiales.

### Límites estadísticos de esta entrega

- El ajuste Student-t estima localización y scatter con df fijo; no estima automáticamente df.
- La fórmula matricial del libro requiere el modo radial z_h del generador y no lo infiere.
- Las distribuciones exactas de los estimadores, intervalos de confianza y pruebas de hipótesis se desarrollarán en el bloque de inferencia; no se sustituyen por aproximaciones no justificadas.
- La implementación exige más observaciones que activos para obtener matrices definidas positivas. No elimina activos ni reduce el universo automáticamente.


## Motor de contrastes de hipótesis 0.5.0 — Capítulo 8

Se incorpora `portafolio.statistics.hypothesis_testing` con pruebas y estadísticos para los modelos de las secciones 8.2–8.3:

- Hotelling T² de una muestra para H0: μ=μ0, con transformación F bajo las condiciones del Modelo I.
- Correlación simple: prueba t para H0: ρ=0 y Fisher-z asintótica para un valor nulo distinto de cero.
- Correlación parcial (condicionando por las demás variables) y correlación múltiple.
- LRT de proporcionalidad de la matriz de dispersión respecto de una matriz objetivo.
- LRT de independencia entre bloques de variables.
- Igualdad de medias multivariantes entre grupos, con aproximación chi-cuadrado de Bartlett para Wilks.
- Igualdad de matrices de covarianza entre grupos (Box M), con corrección de Bartlett.
- Estadístico LRT conjunto para igualdad de medias y matrices de covarianza entre grupos.

Las pruebas que requieren una ley de referencia específica no reciben p-valores inventados: el motor devuelve el estadístico y declara la calibración pendiente. Las aproximaciones de Bartlett y Fisher-z están identificadas como aproximaciones. Las condiciones de independencia/estructura conjunta y el modelo elíptico deben revisarse antes de interpretar los resultados.

Notebook: `notebooks/06_contrastes_hipotesis.ipynb`. Requiere rendimientos MN1 descargados desde MT5 en `data/processed/returns_mn1.csv`; no crea datos financieros sintéticos.

### Límites de la entrega 0.5.0

Esta es una primera implementación computacional del capítulo 8, no la cobertura completa de sus 12 criterios. Quedan pendientes, entre otros, la calibración de cuantiles U para los LRT multigrupo, pruebas de correlación contra valores no nulos con regiones críticas exactas, y los contrastes de covarianza/hipótesis conjuntas de una muestra cuya distribución depende del generador radial ψ. Tampoco se afirma que todas las pruebas sean robustas frente a dependencia temporal en rendimientos financieros.


## Capítulo 10 — Teoría de carteras (entregas 0.7.0–0.11.0)

El módulo `portafolio.optimization.portfolio_theory` implementa GMVP poblacional y muestral, intervalos/contrastes normales para riesgo GMVP, contraste lineal de pesos GMVP, parámetros de la frontera eficiente y contraste global `s=0`. La representación radial elíptica requiere que el usuario proporcione el generador radial correspondiente al modelo; no se supone una distribución radial universal.

Notebooks: `08_teoria_de_carteras_capitulo10.ipynb`, `09_inferencia_frontera_eficiente.ipynb` y `10_backtest_rolling_gmvp.ipynb` y `11_sensibilidad_gmvp_rolling.ipynb`. El backtest rolling estima pesos solo con datos anteriores a cada periodo evaluado; permite declarar costes simplificados en puntos básicos. No sustituye el modelo de ejecución del broker. Requiere rendimientos mensuales descargados de MT5 o importados por el usuario.


### Sensibilidad del GMVP rolling (0.11.0)

El módulo `gmvp_backtest_sensitivity` compara ventanas de estimación, frecuencias de rebalanceo y costes explícitos. Reporta retorno/volatilidad anualizados, Sharpe, drawdown, turnover y estabilidad de pesos. No elige automáticamente una configuración. Véase `notebooks/11_sensibilidad_gmvp_rolling.ipynb`.


### Backtesting rolling con restricciones (0.11.0)

El backtest rolling ahora admite límites individuales por activo, restricciones de grupo (incluidos grupos solapados) y ventas en corto solo con habilitación explícita. La sensibilidad de parámetros también reenvía estas restricciones. Los notebooks `12_optimizacion_restringida.ipynb` y `13_backtest_rolling_restringido.ipynb` muestran el uso con datos reales exportados desde MT5. No se relajan restricciones incompatibles.


## Capa operativa 0.13.0

El módulo `portafolio.optimization.execution` incorpora:

- Costos separados de spread, slippage, comisión variable/fija y financiación larga/corta. Las tasas se expresan en bps o fracción anual y se aplican a notionales en moneda de cuenta.
- Estimación de margen por símbolo usando una tasa explícita o un múltiplo de apalancamiento explícito. No se infieren condiciones del broker.
- Auditoría de exposición bruta, neta, corta, límites absolutos por activo y fracción de margen. Se devuelven todas las violaciones.
- `MT5Client.symbol_metadata()` para consultar especificaciones visibles del símbolo en el terminal (contrato, divisas, tick, volumen, margen y swaps cuando MT5 los expone).

**Límite importante:** esta capa es una calculadora y validador independiente; todavía no modifica el retorno neto del backtest rolling ni traduce automáticamente los swaps/márgenes MT5 a moneda de cuenta. El spread debe quedar en cero si el precio de ejecución usado ya incorpora bid/ask. Los parámetros de costo y margen deben verificarse para cada símbolo, tipo de cuenta y fecha.

Notebook: `notebooks/14_costos_margen_exposicion.ipynb`.


### Backtesting con costos operativos detallados (0.13.0)

`rolling_gmvp_backtest` admite `execution_cost_model`, `portfolio_notional` y `financing_days_per_period`. Spread, slippage y comisiones se cargan al rebalancear; financiación larga y corta se acumula en cada periodo. Los costos monetarios se convierten a retorno dividiendo entre el notional explícito. No combine el modelo detallado con `transaction_cost_bps`. Consulte `notebooks/15_backtest_costos_operativos_detallados.ipynb`.

Los valores de tarifas y financiación deben obtenerse de las condiciones reales de la cuenta y del símbolo en MT5; el proyecto no los presupone.


## Estimadores de covarianza (0.14.0)

El módulo `portafolio.optimization.estimate_covariance(returns, method=...)` admite `sample`, `ledoit_wolf`, `oas` y `robust_mcd`. Devuelve la matriz estimada, media, número de condición, autovalores extremos, condición de definida positiva y shrinkage cuando corresponde. `rolling_gmvp_backtest` y `gmvp_backtest_sensitivity` aceptan `covariance_estimator` y vuelven a estimar la matriz dentro de cada ventana de entrenamiento, sin look-ahead. El estimador robusto MCD requiere al menos `2*k+1` observaciones. No se corrigen matrices singulares de forma silenciosa.

Notebook: `notebooks/16_comparacion_estimadores_covarianza.ipynb` (requiere rendimientos reales exportados desde MT5 en `data/returns_mensuales_mt5.csv`, o ajustar la ruta).


### Comparación fuera de muestra de estimadores (0.15.0)

`compare_covariance_estimators(...)` ejecuta backtests rolling pareados con las mismas fechas OOS, restricciones y costes para comparar `sample`, `ledoit_wolf`, `oas` y `robust_mcd`. Informa retorno neto anualizado, volatilidad, Sharpe, drawdown, turnover, costes y estabilidad de pesos. No elige automáticamente un ganador. Consulte `notebooks/17_comparacion_oos_estimadores.ipynb`.


## Selección fundamental y estadística (0.18.0)

Se incorpora `portafolio.selection` para formar universos de instrumentos a partir de tres fuentes independientes:

1. `instrument_master.csv`: símbolo, sector e industria, con procedencia/fecha de clasificación.
2. `fundamentals.csv`: snapshots fundamentales por símbolo con `available_date` (fecha en que el dato estuvo disponible públicamente) y `fiscal_period_end` (periodo contable al que corresponde).
3. Rendimientos simples mensuales MN1 derivados de precios MT5.

Métricas fundamentales reconocidas: P/E TTM, Forward P/E, PEG, EV/EBITDA, Price/Sales, Price/Book, ROE, ROA, ROIC, márgenes bruto/operativo/neto, crecimiento de ingresos y EPS, margen FCF, deuda/capital, deuda neta/EBITDA, cobertura de intereses y current ratio.

Métricas estadísticas: observaciones disponibles, retorno geométrico anualizado, volatilidad y desviación downside anualizadas, máximo drawdown, asimetría, exceso de curtosis, fracción de meses positivos y mejores/peores meses. Se exige un índice temporal para excluir rendimientos posteriores a la fecha de selección.

La API `build_selection_universe()` admite filtros por sector, industria, umbrales fundamentales/estadísticos, política explícita de faltantes y ranking ponderado de percentiles. El ranking es una puntuación de cribado, no una rentabilidad esperada.

**Fuente fundamental:** esta versión no incluye todavía una API comercial de fundamentales. Los datos deben suministrarse en el esquema documentado y su proveedor/fecha deben registrarse. MT5 continúa siendo la fuente de precios; no se atribuyen fundamentales a MT5. No se crean datos financieros ficticios.

Notebook: `notebooks/18_seleccion_fundamental_estadistica.ipynb`. Plantillas vacías: `data/reference/instrument_master_template.csv` y `data/reference/fundamentals_template.csv`.

### Ejemplo de API del screener

```python
from portafolio.selection import build_selection_universe

result = build_selection_universe(
    instrument_master, fundamentals, monthly_returns,
    as_of_date="2026-11-30",
    sectors=["Technology", "Healthcare"],
    fundamental_filters={"roic": {"min": 0.10}, "debt_to_equity": {"max": 0.8}},
    statistical_filters={"observations": {"min": 36}, "max_drawdown": {"min": -0.40}},
    ranking_weights={"roic": 0.6, "annualized_volatility": 0.4},
    ranking_directions={"roic": "higher", "annualized_volatility": "lower"},
    missing_policy="exclude",
    min_observations=36,
)
selected = result.selected
rejected_or_review = result.candidates.loc[~result.candidates["eligible"]]
```

`monthly_returns` debe ser un `DataFrame` con `DatetimeIndex` y rendimientos simples mensuales en decimal. El motor rechaza series con más de una observación por mes, símbolos sin correspondencia y valores infinitos. Las observaciones posteriores a `as_of_date` se excluyen antes de calcular estadísticas.


## Modelos lineales multivariantes y factores MN1 (0.19.0)

Se amplía `portafolio.statistics.linear_models` para analizar simultáneamente varias series de empresas frente a un conjunto común de factores mensuales:

- `predict_multivariate_regression()`: predicción matricial a partir de coeficientes estimados.
- `diagnose_multivariate_regression()`: R², R² ajustado, RMSE, desviación residual, correlación entre residuos, grados de libertad y número de condición del diseño. El R² se centra por defecto, apropiado cuando el diseño contiene constante.
- `evaluate_multivariate_regression_oos()`: separación cronológica entrenamiento/prueba, predicciones y métricas OOS por empresa; no mezcla ni baraja observaciones.
- Notebook `19_modelos_lineales_multivariantes_mn1.ipynb`: obtiene precios de los CSV MN1 descargados por el conector MT5, calcula rendimientos simples mensuales y permite definir empresas dependientes y factores (índices, ETFs, instrumentos sectoriales o pares).

La selección de fechas completas del notebook se declara y reporta; no se imputan precios ni rendimientos. Los coeficientes representan asociaciones condicionales, no causalidad. El modelo es OLS clásico; la inferencia robusta a heterocedasticidad/autocorrelación, la estabilidad rolling y los modelos dinámicos permanecen pendientes.

## Optimización multiobjetivo (0.20.0)

El módulo `portafolio.optimization.optimize_portfolio_multiobjective` amplía la optimización media-varianza con cinco criterios alternativos:

- `min_cvar`: minimiza el CVaR empírico de pérdidas al nivel de confianza configurado.
- `max_diversification`: maximiza el ratio de diversificación (solo posiciones largas).
- `risk_parity`: aproxima contribuciones de riesgo a presupuestos configurables (solo posiciones largas).
- `max_sortino`: maximiza el ratio Sortino histórico.
- `max_utility`: maximiza retorno medio mensual menos penalización de varianza y, opcionalmente, turnover.

La entrada es una matriz de rendimientos simples mensuales `(meses, activos)` en decimales. Se exigen al menos 12 meses y dos activos, datos finitos y rendimientos mayores que -100%. La tasa libre de riesgo se introduce como tasa mensual. El turnover usa convención de una vía `0.5 * sum(abs(pesos_nuevos - pesos_referencia))`.

Ejemplo:

```python
from portafolio.optimization import optimize_portfolio_multiobjective

resultado = optimize_portfolio_multiobjective(
    rendimientos_mn1,
    objective="min_cvar",
    confidence=0.95,
    min_weight=0.0,
    max_weight=0.40,
    group_constraints=[{"name": "sector_a", "indices": [0, 1], "max": 0.60}],
)
```

El nuevo notebook `20_optimizacion_multiobjetivo_mn1.ipynb` compara objetivos y pesos usando las descargas reales de MT5 en `data/raw`. Las métricas optimizadas son dentro de muestra. Antes de elegir una cartera deben compararse los objetivos con el mismo backtest rolling, costes, restricciones y un periodo final reservado.

## Riesgo distributivo y optimización de colas (0.21.0)

El módulo `portafolio.optimization` incorpora tres funciones:

- `evaluate_portfolio_distribution(rendimientos, pesos, confidence=0.95, student_t_df=5)`: calcula riesgo empírico, normal y Student-t para una cartera fija. Reporta VaR/CVaR de pérdidas, asimetría y curtosis empíricas, además de semidesviaciones.
- `optimize_portfolio_elliptical_cvar(rendimientos, family='student_t', ...)`: minimiza CVaR paramétrico normal o Student-t bajo límites individuales y restricciones de grupo. La calibración Student-t usa una escala compatible con la covarianza muestral y requiere `student_t_df > 2`.
- `evaluate_tail_forecast(rendimientos_oos, pesos, forecast)`: mide la tasa de excedencia del VaR estimado en entrenamiento y la pérdida media observada en las excedencias.

Ejemplo:

```python
from portafolio.optimization import (
    evaluate_portfolio_distribution,
    optimize_portfolio_elliptical_cvar,
    evaluate_tail_forecast,
)

fit = optimize_portfolio_elliptical_cvar(
    rendimientos_train, family="student_t", confidence=0.95,
    student_t_df=5, max_weight=0.40,
)
reporte = evaluate_portfolio_distribution(
    rendimientos_train, fit["weights"], confidence=0.95, student_t_df=5,
)
validacion = evaluate_tail_forecast(rendimientos_test, fit["weights"], fit)
```

El notebook `21_riesgo_distribucional_asimetria_colas_mn1.ipynb` realiza la comparación con datos MN1 descargados desde MT5 y una división cronológica entrenamiento/prueba. La pestaña **Riesgo distributivo MN1** de Gradio ofrece el mismo flujo para símbolos descargados.

**Precisión estadística:** normal y Student-t multivariantes son familias elípticas simétricas. Student-t permite colas más pesadas, pero no modela asimetría. Esta versión mide asimetría y curtosis en los datos empíricos; no incluye todavía una familia asimétrica. Los resultados OOS son diagnósticos, no garantías de cobertura futura.


## Versión 0.22.0 — Modelado asimétrico

- Añadido ajuste univariante skew-normal de Azzalini sobre rendimientos de cartera, con estimación por máxima verosimilitud y VaR/CVaR de cola izquierda.
- Añadido optimizador de CVaR skew-normal con límites por activo y restricciones por grupo.
- Integrada la comparación y optimización skew-normal en la pestaña distributiva de Gradio.
- Nuevo notebook 22 conectado a históricos MN1 descargados desde MT5, con separación cronológica entrenamiento/OOS.
- Se exige un mínimo de 36 meses para el ajuste asimétrico.

**Límite:** es un modelo skew-normal univariante aplicado a cada cartera candidata, no una distribución skew-normal multivariante conjunta. No se implementa skew-t en esta versión. La skew-normal permite asimetría, pero no reproduce colas pesadas como Student-t.


## Versión 0.23.0 — Validación rolling distributiva

- Añadido `rolling_distributional_backtest`: reoptimización mensual walk-forward para modelos normal, Student-t y skew-normal.
- Comparación pareada sobre fechas OOS idénticas; cada ventana usa únicamente datos anteriores al mes evaluado.
- Incorporados retornos brutos/netos, turnover unidireccional, costes variables, comisión fija y financiación larga/corta configurables. Los costes no se infieren del broker.
- Reporte separado del periodo de validación rolling y del holdout final reservado (12 meses por defecto).
- Diagnóstico de estabilidad de pesos y parámetros ajustados; métricas de cobertura VaR y pérdidas realizadas.
- Notebook 23 conectado a los históricos MN1 descargados desde MT5 y nueva pestaña Gradio para ejecutar la comparación.

**Límites:** la optimización es long-only por defecto. El holdout final debe permanecer fuera de cualquier selección de modelo/hiperparámetros. El backtest es prequential: en meses posteriores del holdout, las observaciones anteriores ya realizadas pueden entrar en la ventana móvil, sin utilizar datos futuros. Los costes deben configurarse con datos reales de cuenta/instrumento.
