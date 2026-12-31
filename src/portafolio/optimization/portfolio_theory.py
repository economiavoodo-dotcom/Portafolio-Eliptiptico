"""Chapter 10 portfolio theory: GMVP, elliptical inference and efficient frontier."""
from __future__ import annotations
from typing import Callable
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import beta, chi2, f, t


def _vec(x, name):
    a=np.asarray(x,dtype=float)
    if a.ndim!=1 or not np.isfinite(a).all(): raise ValueError(f"{name} debe ser vector finito")
    return a

def _cov(x):
    a=np.asarray(x,dtype=float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not np.isfinite(a).all(): raise ValueError("covariance debe ser cuadrada y finita")
    a=(a+a.T)/2
    e=np.linalg.eigvalsh(a)
    if e.min()<=max(1.,abs(e).max())*1e-12: raise ValueError("covariance debe ser definida positiva; no se regulariza silenciosamente")
    return a

def gmvp_from_covariance(covariance: ArrayLike, mean_returns: ArrayLike|None=None)->dict:
    """Population GMVP: V^-1 1/(1'V^-1 1), assuming finite covariance."""
    v=_cov(covariance); inv=np.linalg.inv(v); one=np.ones(len(v)); A=float(one@inv@one)
    if A<=0: raise ValueError("1'V^-1 1 debe ser positivo")
    w=inv@one/A; mu=None if mean_returns is None else _vec(mean_returns,"mean_returns")
    if mu is not None and len(mu)!=len(w): raise ValueError("Dimensiones incompatibles")
    var=float(w@v@w)
    return {"weights":w,"expected_return":None if mu is None else float(w@mu),"variance":var,"volatility":float(np.sqrt(var)),"inverse_covariance_sum":A}

def estimate_gmvp(returns: ArrayLike)->dict:
    """Sample GMVP using unbiased sample covariance (ddof=1)."""
    x=np.asarray(returns,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all(): raise ValueError("returns debe ser matriz finita (n,k)")
    n,k=x.shape
    if n<=k: raise ValueError("Se requiere n > k")
    mu=x.mean(axis=0); cov=np.atleast_2d(np.cov(x,rowvar=False,ddof=1)); out=gmvp_from_covariance(cov,mu)
    return {**out,"mean_returns":mu,"covariance":cov,"n_observations":n,"n_assets":k,"covariance_estimator":"sample_unbiased_ddof_1"}

def gmvp_risk_confidence_interval_normal(estimated_variance:float,n_observations:int,n_assets:int,alpha:float=.05)->tuple[float,float]:
    """Exact Gaussian CI: (n-1)*s2hat/sigma2 ~ chi-square(n-k)."""
    if estimated_variance<=0 or n_observations<=n_assets or not 0<alpha<1: raise ValueError("Varianza, tamaño muestral o alpha no válidos")
    df=n_observations-n_assets; z=(n_observations-1)*estimated_variance
    return float(z/chi2.ppf(1-alpha/2,df)),float(z/chi2.ppf(alpha/2,df))

def gmvp_risk_test_normal(estimated_variance:float,benchmark_variance:float,n_observations:int,n_assets:int,alpha:float=.05)->dict:
    """Exact one-sided Gaussian test H0: sigma_GMVP^2 <= xi vs H1: > xi."""
    if min(estimated_variance,benchmark_variance)<=0 or n_observations<=n_assets or not 0<alpha<1: raise ValueError("Parámetros no válidos")
    df=n_observations-n_assets; stat=(n_observations-1)*estimated_variance/benchmark_variance; crit=float(chi2.ppf(1-alpha,df)); pv=float(chi2.sf(stat,df))
    return {"statistic":float(stat),"df":df,"critical_value":crit,"p_value":pv,"reject_null":bool(stat>crit),"null":"sigma_GMVP^2 <= benchmark_variance","alternative":"sigma_GMVP^2 > benchmark_variance"}

def elliptical_gmvp_risk_q(n_observations:int,n_assets:int,size:int,radial_squared_sampler:Callable[[int],ArrayLike],random_state:int|None=None)->np.ndarray:
    """Simulate the chapter's Q=R^2*B representation, B~Beta((n-k)/2,(nk-n+k)/2)."""
    n,k=int(n_observations),int(n_assets)
    if n<=k or size<1: raise ValueError("Se requiere n > k y size positivo")
    r2=np.asarray(radial_squared_sampler(size),dtype=float)
    if r2.shape!=(size,) or not np.isfinite(r2).all() or (r2<0).any(): raise ValueError("El sampler radial debe devolver size valores finitos no negativos")
    b=np.random.default_rng(random_state).beta((n-k)/2,(n*k-n+k)/2,size)
    return r2*b

def elliptical_gmvp_risk_q_normal_cdf(q:ArrayLike,n_observations:int,n_assets:int):
    """Under matrix normality, Q~chi-square(n-k)."""
    if n_observations<=n_assets: raise ValueError("Se requiere n > k")
    return chi2.cdf(q,n_observations-n_assets)

def _sample_inverse_and_weights(x):
    n,k=x.shape
    if n<=k: raise ValueError("Se requiere n > k")
    cov=_cov(np.cov(x,rowvar=False,ddof=1)); inv=np.linalg.inv(cov); one=np.ones(k); A=float(one@inv@one); w=inv@one/A
    Q=inv-np.outer(inv@one,inv@one)/A
    return n,k,inv,A,w,Q

def gmvp_weight_linear_hypothesis(returns:ArrayLike,L:ArrayLike,target:ArrayLike,alpha:float=.05)->dict:
    """Chapter 10.3 test H0:Lw_GMVP=target; under H0 T~F(p,n-k).

    Distribution-free over the book's absolutely continuous matrix-elliptical class.
    """
    x=np.asarray(returns,dtype=float); Lm=np.asarray(L,dtype=float); r=_vec(target,"target")
    if x.ndim!=2 or not np.isfinite(x).all(): raise ValueError("returns debe ser matriz finita")
    if Lm.ndim==1: Lm=Lm.reshape(1,-1)
    if Lm.ndim!=2 or Lm.shape[1]!=x.shape[1] or not np.isfinite(Lm).all(): raise ValueError("L debe tener p filas y k columnas")
    n,k,inv,A,w,Q=_sample_inverse_and_weights(x); p=Lm.shape[0]
    if len(r)!=p or not(n>k>p>=1) or not 0<alpha<1: raise ValueError("Se requiere len(target)=p, n>k>p>=1 y alpha válido")
    if np.linalg.matrix_rank(np.vstack([Lm,np.ones((1,k))]))!=p+1: raise ValueError("No se cumple la condición de rango del teorema 10.3")
    middle=_cov(Lm@Q@Lm.T); delta=Lm@w-r; stat=float((n-k)*A*(delta@np.linalg.solve(middle,delta))/p)
    crit=float(f.ppf(1-alpha,p,n-k)); pv=float(f.sf(stat,p,n-k))
    return {"statistic":stat,"df_num":p,"df_den":n-k,"critical_value":crit,"p_value":pv,"reject_null":bool(stat>crit),"estimated_weights":w,"linear_estimate":Lm@w,"target":r,"null":"L @ w_GMVP = target","elliptical_scope":"Distribution-free under the book's absolutely continuous matrix-elliptical assumptions."}

def gmvp_weight_linear_confidence_interval(returns:ArrayLike,L:ArrayLike,alpha:float=.05)->dict:
    """Marginal t intervals for Lw, based on the chapter 10.3.1 result."""
    x=np.asarray(returns,dtype=float); Lm=np.asarray(L,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all(): raise ValueError("returns debe ser matriz finita")
    if Lm.ndim==1: Lm=Lm.reshape(1,-1)
    n,k,inv,A,w,Q=_sample_inverse_and_weights(x)
    if Lm.ndim!=2 or Lm.shape[1]!=k or not 0<alpha<1: raise ValueError("L o alpha no válidos")
    scale=Lm@Q@Lm.T/A; se=np.sqrt(np.maximum(np.diag(scale),0)/(n-k+1)); crit=float(t.ppf(1-alpha/2,n-k+1)); est=Lm@w
    return {"estimate":est,"standard_error":se,"df":n-k+1,"lower":est-crit*se,"upper":est+crit*se,"scale_matrix":scale,"note":"Intervalos marginales; ajustar por comparaciones múltiples si se requiere cobertura simultánea."}

def efficient_frontier_parameters(mean_returns:ArrayLike,covariance:ArrayLike)->dict:
    """Parameters R_GMV,V_GMV,s where (R-R_GMV)^2=s*(V-V_GMV)."""
    mu=_vec(mean_returns,"mean_returns"); v=_cov(covariance)
    if v.shape!=(len(mu),len(mu)): raise ValueError("Dimensiones incompatibles")
    inv=np.linalg.inv(v); one=np.ones(len(mu)); A=float(one@inv@one); B=float(one@inv@mu); C=float(mu@inv@mu); D=A*C-B*B
    if A<=0 or D < -1e-10: raise ValueError("Parámetros de frontera no válidos")
    vg=1/A
    return {"return_gmvp":B/A,"variance_gmvp":vg,"volatility_gmvp":float(np.sqrt(vg)),"s":max(D,0.)/A,"A":A,"B":B,"C":C,"D":D}

def efficient_frontier_overall_f_test(returns:ArrayLike,alpha:float=.05)->dict:
    """Chapter 10.4.5 exact test H0:s=0 vs H1:s>0 in matrix-elliptical class."""
    x=np.asarray(returns,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all(): raise ValueError("returns debe ser matriz finita")
    n,k=x.shape
    if not(n>k>1) or not 0<alpha<1: raise ValueError("Se requiere n>k>1 y alpha válido")
    params=efficient_frontier_parameters(x.mean(axis=0),np.cov(x,rowvar=False,ddof=1)); shat=params["s"]
    stat=n*(n-1)*(k-1)*shat/(k*(n-k+1)); df1,df2=k-1,n-k+1; crit=float(f.ppf(1-alpha,df1,df2)); pv=float(f.sf(stat,df1,df2))
    return {"statistic":float(stat),"df_num":df1,"df_den":df2,"critical_value":crit,"p_value":pv,"reject_null":bool(stat>crit),"s_hat":shat,"null":"s=0: la frontera eficiente degenera en una recta"}



def efficient_frontier_parametric_bootstrap(
    returns: ArrayLike,
    *,
    distribution: str = "normal",
    degrees_of_freedom: float | None = None,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    random_state: int | None = None,
) -> dict:
    """Parametric-bootstrap inference for (R_GMV, V_GMV, s).

    This is a computational extension, not the exact joint confidence procedure
    of Theorems 10.5-10.7. It assumes iid rows from the selected fitted generator.
    For Student-t, df>2 is required so the fitted covariance exists.
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("returns debe ser una matriz finita (n,k)")
    n, k = x.shape
    if not (n > k > 2):
        raise ValueError("Se requiere n > k > 2 para esta inferencia")
    if n_bootstrap < 200:
        raise ValueError("n_bootstrap debe ser >= 200 para una aproximación mínimamente estable")
    if not 0 < alpha < 1:
        raise ValueError("alpha debe estar entre 0 y 1")
    family = distribution.lower().replace("student_t", "t").replace("student-t", "t")
    if family not in {"normal", "t"}:
        raise ValueError("distribution debe ser 'normal' o 't'")
    if family == "t" and (degrees_of_freedom is None or degrees_of_freedom <= 2):
        raise ValueError("Student-t requiere degrees_of_freedom > 2 para tener covarianza finita")

    mu = x.mean(axis=0)
    cov = _cov(np.cov(x, rowvar=False, ddof=1))
    estimate_dict = efficient_frontier_parameters(mu, cov)
    theta_hat = np.array([estimate_dict["return_gmvp"], estimate_dict["variance_gmvp"], estimate_dict["s"]])
    rng = np.random.default_rng(random_state)
    draws = np.empty((n_bootstrap, 3), dtype=float)
    if family == "t":
        df = float(degrees_of_freedom)
        shape = cov * ((df - 2.0) / df)  # scipy's t shape; covariance = shape*df/(df-2)

    accepted = 0
    attempts = 0
    max_attempts = n_bootstrap * 5
    while accepted < n_bootstrap and attempts < max_attempts:
        attempts += 1
        if family == "normal":
            sample = rng.multivariate_normal(mu, cov, size=n)
        else:
            sample = rng.multivariate_t(mu, shape, df=df, size=n)
        try:
            p = efficient_frontier_parameters(sample.mean(axis=0), np.cov(sample, rowvar=False, ddof=1))
            vals = np.array([p["return_gmvp"], p["variance_gmvp"], p["s"]])
            if np.isfinite(vals).all():
                draws[accepted] = vals
                accepted += 1
        except (ValueError, np.linalg.LinAlgError):
            continue
    if accepted != n_bootstrap:
        raise RuntimeError(f"Solo se obtuvieron {accepted} réplicas válidas de {n_bootstrap}; revise dimensión/condicionamiento")

    boot_mean = draws.mean(axis=0)
    bias = boot_mean - theta_hat
    bias_corrected = theta_hat - bias
    lower = np.quantile(draws, alpha / 2, axis=0)
    upper = np.quantile(draws, 1 - alpha / 2, axis=0)
    boot_cov = np.cov(draws, rowvar=False, ddof=1)
    # Empirical radial cutoff of bootstrap Mahalanobis distances: joint ellipsoid.
    inv_boot_cov = np.linalg.pinv(boot_cov)
    centered = draws - boot_mean
    d2 = np.einsum("bi,ij,bj->b", centered, inv_boot_cov, centered)
    joint_cutoff = float(np.quantile(d2, 1 - alpha))
    return {
        "parameter_names": ["R_GMV", "V_GMV", "s"],
        "estimate": theta_hat,
        "bootstrap_mean": boot_mean,
        "estimated_bias": bias,
        "bias_corrected_estimate": bias_corrected,
        "marginal_percentile_interval": np.column_stack([lower, upper]),
        "bootstrap_covariance": boot_cov,
        "joint_region": {
            "center": boot_mean,
            "covariance": boot_cov,
            "mahalanobis_squared_cutoff": joint_cutoff,
            "definition": "(theta-center)' covariance^-1 (theta-center) <= cutoff",
            "coverage_target": 1 - alpha,
            "calibration": "empirical parametric-bootstrap; approximate, not exact",
        },
        "distribution": family,
        "degrees_of_freedom": degrees_of_freedom if family == "t" else None,
        "n_observations": n,
        "n_assets": k,
        "n_bootstrap": n_bootstrap,
        "attempts": attempts,
        "alpha": alpha,
        "assumptions": ["filas iid", "generador normal o Student-t especificado", "covarianza poblacional finita", "covarianza muestral definida positiva"],
        "warning": "La corrección de sesgo es bootstrap y no equivale al estimador insesgado analítico del Teorema 10.8. La región conjunta es aproximada y no sustituye el Teorema 10.7.",
    }


def rolling_gmvp_backtest(
    returns: ArrayLike,
    *,
    estimation_window: int,
    rebalance_every: int = 1,
    transaction_cost_bps: float = 0.0,
    execution_cost_model=None,
    portfolio_notional: float | None = None,
    financing_days_per_period: float | None = None,
    asset_names: list[str] | None = None,
    asset_bounds: list[tuple[float, float]] | None = None,
    group_constraints: list[dict] | None = None,
    allow_short: bool = False,
    covariance_estimator: str = "sample",
) -> dict:
    """Rolling GMVP with optional detailed monetary execution costs.

    Weights are estimated on [t-window, t) and applied to t. Detailed spread,
    slippage and commissions are charged on traded notional at rebalances;
    financing is accrued on held long/short exposures every out-of-sample
    period. Monetary costs are divided by portfolio_notional to obtain return
    deductions. Do not provide transaction_cost_bps together with a detailed
    execution_cost_model. Price returns are assumed not to include execution
    spread/slippage already, otherwise those components would be double-counted.
    """
    from dataclasses import replace
    from .execution import ExecutionCostModel, estimate_execution_costs

    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("returns debe ser una matriz finita (n,k); no se imputan faltantes")
    n, k = x.shape
    if estimation_window <= k or estimation_window >= n:
        raise ValueError("estimation_window debe ser > número de activos y < observaciones")
    if rebalance_every < 1:
        raise ValueError("rebalance_every debe ser >= 1")
    if not np.isfinite(transaction_cost_bps) or transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps debe ser finito y no negativo")
    if asset_names is not None and len(asset_names) != k:
        raise ValueError("asset_names debe tener un nombre por activo")
    if execution_cost_model is not None:
        if not isinstance(execution_cost_model, ExecutionCostModel):
            raise TypeError("execution_cost_model debe ser ExecutionCostModel")
        if transaction_cost_bps != 0:
            raise ValueError("No combine transaction_cost_bps con execution_cost_model")
        if portfolio_notional is None or not np.isfinite(portfolio_notional) or portfolio_notional <= 0:
            raise ValueError("portfolio_notional positivo es obligatorio con costos monetarios")
        if financing_days_per_period is None:
            financing_days_per_period = execution_cost_model.financing_days
        if not np.isfinite(financing_days_per_period) or financing_days_per_period < 0:
            raise ValueError("financing_days_per_period debe ser finito y no negativo")

    dates_idx = np.arange(estimation_window, n)
    n_oos = len(dates_idx)
    weights = np.empty((n_oos, k), dtype=float)
    gross = np.empty(n_oos, dtype=float)
    turnover = np.zeros(n_oos, dtype=float)
    costs = np.zeros(n_oos, dtype=float)
    spread_costs = np.zeros(n_oos, dtype=float)
    slippage_costs = np.zeros(n_oos, dtype=float)
    commission_costs = np.zeros(n_oos, dtype=float)
    financing_long_costs = np.zeros(n_oos, dtype=float)
    financing_short_costs = np.zeros(n_oos, dtype=float)
    net = np.empty(n_oos, dtype=float)
    previous_weights = np.zeros(k, dtype=float)
    current_weights = None
    cost_rate = transaction_cost_bps / 10_000.0

    for j, t_idx in enumerate(dates_idx):
        rebalanced = j % rebalance_every == 0
        if rebalanced:
            training = x[t_idx - estimation_window:t_idx]
            from .covariance import estimate_covariance
            covariance_fit = estimate_covariance(training, covariance_estimator)
            if not covariance_fit["positive_definite"]:
                raise ValueError(f"Covarianza {covariance_estimator} no definida positiva en ventana que termina en {t_idx}")
            if asset_bounds is None and not group_constraints and not allow_short:
                fitted = gmvp_from_covariance(covariance_fit["covariance"], covariance_fit["mean_returns"])
                current_weights = fitted["weights"]
            else:
                from .mean_variance import optimize_portfolio
                fitted = optimize_portfolio(covariance_fit["mean_returns"], covariance_fit["covariance"],
                    objective="gmvp", asset_bounds=asset_bounds,
                    group_constraints=group_constraints, allow_short=allow_short)
                current_weights = fitted["weights"]
            turnover[j] = 0.5 * float(np.abs(current_weights - previous_weights).sum())
            previous_weights = current_weights.copy()

        weights[j] = current_weights
        gross[j] = float(current_weights @ x[t_idx])
        if execution_cost_model is None:
            if rebalanced:
                costs[j] = cost_rate * turnover[j]
        else:
            scale = float(portfolio_notional)
            long_exposure = float(np.maximum(current_weights, 0).sum()) * scale
            short_exposure = float(np.maximum(-current_weights, 0).sum()) * scale
            if rebalanced:
                traded_notional = turnover[j] * scale
                trading_model = replace(execution_cost_model, long_financing_annual=0.0,
                                        short_financing_annual=0.0, financing_days=0.0)
                detail = estimate_execution_costs(traded_notional, model=trading_model)
                spread_costs[j] = detail["spread"] / scale
                slippage_costs[j] = detail["slippage"] / scale
                commission_costs[j] = detail["commission"] / scale
            finance_model = replace(execution_cost_model, spread_bps=0.0, slippage_bps=0.0,
                                    commission_bps=0.0, fixed_commission_per_order=0.0,
                                    orders=0, financing_days=float(financing_days_per_period))
            finance = estimate_execution_costs(0.0, long_exposure=long_exposure,
                short_exposure=short_exposure, model=finance_model)
            financing_long_costs[j] = finance["financing_long"] / scale
            financing_short_costs[j] = finance["financing_short"] / scale
            costs[j] = (spread_costs[j] + slippage_costs[j] + commission_costs[j]
                        + financing_long_costs[j] + financing_short_costs[j])
        net[j] = gross[j] - costs[j]

    wealth = np.empty(n_oos, dtype=float)
    capital = 1.0
    ruined = False
    for j, period_return in enumerate(net):
        if ruined or period_return <= -1.0:
            capital = 0.0
            ruined = True
        else:
            capital *= 1.0 + period_return
        wealth[j] = capital
    running_peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    drawdowns = wealth / running_peak - 1.0
    summary = {
        "n_oos_observations": n_oos, "n_assets": k,
        "estimation_window": estimation_window, "rebalance_every": rebalance_every,
        "covariance_estimator": covariance_estimator,
        "transaction_cost_bps": float(transaction_cost_bps),
        "detailed_execution_costs": execution_cost_model is not None,
        "portfolio_notional": None if portfolio_notional is None else float(portfolio_notional),
        "mean_gross_return_per_period": float(gross.mean()),
        "mean_net_return_per_period": float(net.mean()),
        "sample_volatility_net_per_period": float(net.std(ddof=1)) if n_oos > 1 else float("nan"),
        "cumulative_net_return": float(wealth[-1] - 1.0),
        "max_drawdown_net": float(np.min(drawdowns)),
        "total_one_way_turnover": float(turnover.sum()),
        "total_cost_deduction": float(costs.sum()),
        "total_spread_cost_return": float(spread_costs.sum()),
        "total_slippage_cost_return": float(slippage_costs.sum()),
        "total_commission_cost_return": float(commission_costs.sum()),
        "total_financing_long_return": float(financing_long_costs.sum()),
        "total_financing_short_return": float(financing_short_costs.sum()),
        "average_number_of_nonzero_weights": float(np.mean(np.sum(np.abs(weights) > 1e-10, axis=1))),
        "capital_ruin_observed": bool(ruined),
    }
    return {
        "summary": summary, "period_indices": dates_idx, "weights": weights,
        "gross_returns": gross, "net_returns": net, "turnover": turnover,
        "cost_deductions": costs, "spread_cost_deductions": spread_costs,
        "slippage_cost_deductions": slippage_costs,
        "commission_cost_deductions": commission_costs,
        "financing_long_deductions": financing_long_costs,
        "financing_short_deductions": financing_short_costs,
        "wealth_index": wealth, "asset_names": asset_names,
        "methodology": "rolling GMVP; pesos estimados exclusivamente con observaciones anteriores",
        "covariance_estimator": covariance_estimator,
        "warnings": [
            "Los costos detallados son monetarios convertidos a retorno mediante portfolio_notional.",
            "Spread, slippage y comisiones se cargan en rebalanceos; financiación se acumula cada periodo.",
            "No incluya spread/slippage si los precios de entrada/salida ya incorporan esos costos.",
            "El modelo no infiere tarifas, swaps, conversiones FX ni reglas de margen del broker.",
            "La rentabilidad de cartera supone pesos aplicados al inicio de cada periodo y rendimientos simples.",
        ],
    }



def compare_covariance_estimators(
    returns: ArrayLike, *,
    estimators: list[str] | tuple[str, ...] = ("sample", "ledoit_wolf", "oas", "robust_mcd"),
    estimation_window: int, rebalance_every: int = 1,
    transaction_cost_bps: float = 0.0, execution_cost_model=None,
    portfolio_notional: float | None = None, financing_days_per_period: float | None = None,
    periods_per_year: int = 12, annual_risk_free_rate: float = 0.0,
    asset_names: list[str] | None = None, asset_bounds: list[tuple[float, float]] | None = None,
    group_constraints: list[dict] | None = None, allow_short: bool = False,
) -> dict:
    """Paired out-of-sample comparison of covariance estimators; never picks a winner."""
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("returns debe ser una matriz finita (n,k)")
    methods = tuple(dict.fromkeys(str(m).lower().strip() for m in estimators))
    supported = {"sample", "ledoit_wolf", "oas", "robust_mcd"}
    if not methods or any(m not in supported for m in methods):
        raise ValueError(f"estimators debe contener métodos de {sorted(supported)}")
    if periods_per_year < 1 or not np.isfinite(annual_risk_free_rate) or annual_risk_free_rate <= -1:
        raise ValueError("periods_per_year debe ser positivo y annual_risk_free_rate > -1")
    runs, rows = {}, []
    for method in methods:
        result = rolling_gmvp_backtest(
            x, estimation_window=estimation_window, rebalance_every=rebalance_every,
            transaction_cost_bps=transaction_cost_bps, execution_cost_model=execution_cost_model,
            portfolio_notional=portfolio_notional, financing_days_per_period=financing_days_per_period,
            asset_names=asset_names, asset_bounds=asset_bounds, group_constraints=group_constraints,
            allow_short=allow_short, covariance_estimator=method)
        runs[method] = result
        r, w = result["net_returns"], result["weights"]
        n_oos = len(r)
        vol = float(np.std(r, ddof=1)) if n_oos > 1 else float("nan")
        rf_period = (1.0 + annual_risk_free_rate) ** (1.0 / periods_per_year) - 1.0
        sharpe = ((float(np.mean(r)) - rf_period) / vol * np.sqrt(periods_per_year)
                  if np.isfinite(vol) and vol > 0 else float("nan"))
        terminal = float(result["wealth_index"][-1])
        annualized = terminal ** (periods_per_year / n_oos) - 1.0 if terminal > 0 else -1.0
        rows.append({
            "estimator": method, "n_oos_observations": n_oos,
            "annualized_net_return": float(annualized),
            "annualized_net_volatility": float(vol * np.sqrt(periods_per_year)) if np.isfinite(vol) else float("nan"),
            "annualized_sharpe": float(sharpe),
            "max_drawdown_net": result["summary"]["max_drawdown_net"],
            "cumulative_net_return": result["summary"]["cumulative_net_return"],
            "total_one_way_turnover": result["summary"]["total_one_way_turnover"],
            "total_cost_deduction": result["summary"]["total_cost_deduction"],
            "mean_nonzero_weights": result["summary"]["average_number_of_nonzero_weights"],
            "mean_weight_by_asset": w.mean(axis=0),
            "std_weight_by_asset": w.std(axis=0, ddof=1) if n_oos > 1 else np.zeros(w.shape[1]),
            "mean_period_weight_change_l1": float(np.mean(np.abs(np.diff(w, axis=0)).sum(axis=1))) if n_oos > 1 else 0.0,
            "capital_ruin_observed": result["summary"]["capital_ruin_observed"],
        })
    pairwise = []
    for i, first in enumerate(methods):
        for second in methods[i + 1:]:
            wa, wb = runs[first]["weights"], runs[second]["weights"]
            distance = np.abs(wa - wb).sum(axis=1)
            pairwise.append({
                "estimator_a": first, "estimator_b": second,
                "mean_weight_distance_l1": float(distance.mean()),
                "maximum_weight_distance_l1": float(distance.max()),
                "mean_return_difference_net_a_minus_b": float(np.mean(runs[first]["net_returns"] - runs[second]["net_returns"])),
                "cumulative_return_difference_net_a_minus_b": float(runs[first]["summary"]["cumulative_net_return"] - runs[second]["summary"]["cumulative_net_return"]),
            })
    return {
        "results": rows, "pairwise_allocation_comparison": pairwise, "runs": runs,
        "n_estimators": len(methods), "common_oos_period_indices": runs[methods[0]]["period_indices"],
        "estimation_window": int(estimation_window), "rebalance_every": int(rebalance_every),
        "periods_per_year": int(periods_per_year),
        "methodology": "Comparación pareada fuera de muestra; idénticas fechas, restricciones y supuestos de costes; sin selección automática.",
        "warnings": [
            "Elegir el estimador mirando estos resultados introduce sesgo de selección; reserve un periodo final intacto.",
            "Sharpe y anualización dependen de observaciones equiespaciadas y de periods_per_year.",
            "Robust MCD puede fallar en ventanas pequeñas o con alta dimensión; no se sustituye automáticamente.",
        ],
    }

def gmvp_backtest_sensitivity(
    returns: ArrayLike,
    *,
    estimation_windows: list[int],
    rebalance_frequencies: list[int],
    transaction_cost_bps: list[float] | None = None,
    execution_cost_model=None,
    portfolio_notional: float | None = None,
    financing_days_per_period: float | None = None,
    periods_per_year: int = 12,
    annual_risk_free_rate: float = 0.0,
    asset_names: list[str] | None = None,
    asset_bounds: list[tuple[float, float]] | None = None,
    group_constraints: list[dict] | None = None,
    allow_short: bool = False,
    covariance_estimator: str = "sample",
) -> dict:
    """Compare rolling-GMVP configurations on the same out-of-sample dates.

    The function runs the existing no-look-ahead backtest for each parameter
    combination and reports net annualized return/volatility, Sharpe, drawdown,
    turnover and weight stability. It does not select a winner or relax limits.
    Returns are simple periodic returns; annualization assumes equally spaced
    observations and a constant annual risk-free rate.
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("returns debe ser una matriz finita (n,k)")
    if not estimation_windows or not rebalance_frequencies:
        raise ValueError("Debe indicarse al menos una ventana y una frecuencia")
    costs = [0.0] if transaction_cost_bps is None else list(transaction_cost_bps)
    if execution_cost_model is not None and transaction_cost_bps not in (None, [0.0], (0.0,)):
        raise ValueError("Use execution_cost_model o transaction_cost_bps, no ambos")
    if execution_cost_model is not None:
        costs = [0.0]
    if not costs:
        raise ValueError("transaction_cost_bps no puede estar vacío")
    if periods_per_year < 1 or not np.isfinite(annual_risk_free_rate) or annual_risk_free_rate <= -1:
        raise ValueError("periods_per_year debe ser positivo y annual_risk_free_rate > -1")

    rows = []
    for window in sorted(set(int(v) for v in estimation_windows)):
        for frequency in sorted(set(int(v) for v in rebalance_frequencies)):
            for cost_bps in sorted(set(float(v) for v in costs)):
                result = rolling_gmvp_backtest(
                    x, estimation_window=window, rebalance_every=frequency,
                    transaction_cost_bps=cost_bps, execution_cost_model=execution_cost_model,
                    portfolio_notional=portfolio_notional, financing_days_per_period=financing_days_per_period,
                    asset_names=asset_names, asset_bounds=asset_bounds, group_constraints=group_constraints,
                    allow_short=allow_short, covariance_estimator=covariance_estimator,
                )
                r = result["net_returns"]
                n_oos = len(r)
                mean_r = float(np.mean(r))
                vol = float(np.std(r, ddof=1)) if n_oos > 1 else float("nan")
                rf_period = (1.0 + annual_risk_free_rate) ** (1.0 / periods_per_year) - 1.0
                sharpe = ((mean_r - rf_period) / vol * np.sqrt(periods_per_year)
                          if np.isfinite(vol) and vol > 0 else float("nan"))
                terminal_wealth = float(result["wealth_index"][-1])
                annualized = (terminal_wealth ** (periods_per_year / n_oos) - 1.0
                              if terminal_wealth > 0 else -1.0)
                w = result["weights"]
                rows.append({
                    "covariance_estimator": covariance_estimator,
                    "estimation_window": window,
                    "rebalance_every": frequency,
                    "transaction_cost_bps": cost_bps,
                    "detailed_execution_costs": execution_cost_model is not None,
                    "n_oos_observations": n_oos,
                    "annualized_net_return": float(annualized),
                    "annualized_net_volatility": float(vol * np.sqrt(periods_per_year)) if np.isfinite(vol) else float("nan"),
                    "annualized_sharpe": float(sharpe),
                    "max_drawdown_net": result["summary"]["max_drawdown_net"],
                    "cumulative_net_return": result["summary"]["cumulative_net_return"],
                    "total_one_way_turnover": result["summary"]["total_one_way_turnover"],
                    "total_cost_deduction": result["summary"]["total_cost_deduction"],
                    "total_spread_cost_return": result["summary"]["total_spread_cost_return"],
                    "total_slippage_cost_return": result["summary"]["total_slippage_cost_return"],
                    "total_commission_cost_return": result["summary"]["total_commission_cost_return"],
                    "total_financing_long_return": result["summary"]["total_financing_long_return"],
                    "total_financing_short_return": result["summary"]["total_financing_short_return"],
                    "mean_nonzero_weights": result["summary"]["average_number_of_nonzero_weights"],
                    "mean_weight_by_asset": w.mean(axis=0),
                    "std_weight_by_asset": w.std(axis=0, ddof=1) if n_oos > 1 else np.zeros(w.shape[1]),
                    "capital_ruin_observed": result["summary"]["capital_ruin_observed"],
                })
    return {
        "results": rows,
        "n_configurations": len(rows),
        "periods_per_year": int(periods_per_year),
        "annual_risk_free_rate": float(annual_risk_free_rate),
        "selection_policy": "No se selecciona automáticamente una configuración; comparar retorno, riesgo, drawdown, turnover y estabilidad.",
        "methodology": "Todas las configuraciones evalúan los mismos datos; cada backtest estima pesos solo con observaciones anteriores.",
        "warnings": [
            "La rentabilidad anualizada y Sharpe son sensibles al tamaño de muestra y al régimen de mercado.",
            "La sensibilidad no sustituye validación en un periodo final no usado para elegir parámetros.",
            "La anualización presupone observaciones equiespaciadas; use 12 para MN1 mensual y 252 para D1 diario de sesiones.",
        ],
    }
