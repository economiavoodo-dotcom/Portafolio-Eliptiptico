# Guía rápida: auditar tu cartera real de MetaTrader 5

Esta guía explica cómo usar la herramienta **sin editar código**, usando los datos reales de tu cuenta.

---

## Opción 1: Auditar tu cartera abierta actual (sin configurar nada)

1. En **MetaTrader 5**, ve a la pestaña **Operaciones**, haz clic derecho → **Informe** → **Open XML (Excel)** y guarda el archivo `ReportTrade-*.xlsx`.
2. Abre la interfaz visual con `INICIAR_WINDOWS.bat` (o ejecutando `python app.py`).
3. Ve a la pestaña **Auditoría abierta (MT5)**.
4. Sube tu archivo `ReportTrade-*.xlsx` y pulsa **Auditar cartera abierta**.

El programa calcula localmente (tu archivo nunca se sube a GitHub):
- **Apalancamiento natural real**: cuánto dinero mueves en total dividido entre tu *equity*, y en cuánto quedaría si se activan tus órdenes pendientes.
- **Coste de financiación (swap)**: cuánto pagas al mes y al año según tus propias posiciones abiertas.
- **Fuga por Hedge**: cuánto dinero pierdes al año si mantienes largo y corto a la vez en el mismo instrumento.
- **Alertas claras**: posiciones sin Stop Loss, concentración por activo y concentración en índices.
- **Riesgo estadístico MN1 (opcional)**: si ya descargaste los históricos mensuales en `data/raw/`, también calcula la volatilidad mensual real y el **VaR 95%** (Normal y Student-t) de tu cuenta tal como está abierta hoy.

---

## Opción 2: Descargar históricos mensuales desde MT5 para medir volatilidad y correlaciones

1. Copia `config/settings.example.yaml` como `config/settings.yaml` (este archivo es privado y `.gitignore` lo mantiene fuera de GitHub).
2. En `mt5.symbols` escribe los símbolos que operas (los mismos que ves en Market Watch).
3. Con MetaTrader 5 abierto y conectado, ejecuta:

```powershell
python -m portafolio.cli download --config config/settings.yaml
```

4. Luego vuelve a la pestaña **Auditoría abierta (MT5)** con la casilla de riesgo MN1 activada, o ejecuta:

```powershell
python -m portafolio.cli audit-open --report "C:\ruta\a\tu\ReportTrade-XXXX.xlsx" --raw-dir data/raw --out reports
```

El informe HTML y los CSV se guardan en la carpeta `reports/` para abrirlos en el navegador o en Excel.
