"""Mean-variance optimizer with explicit asset and group constraints."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog, minimize

class InfeasiblePortfolioError(ValueError):
    """Portfolio constraints have no feasible solution."""

def _bounds(n, min_weight, max_weight, asset_bounds, allow_short):
    raw = asset_bounds if asset_bounds is not None else [(min_weight, max_weight)] * n
    if len(raw) != n: raise ValueError("asset_bounds debe contener un par por activo")
    out=[]
    for i,(lo,hi) in enumerate(raw):
        lo=-np.inf if lo is None else float(lo); hi=np.inf if hi is None else float(hi)
        if not np.isfinite(lo) and lo != -np.inf or not np.isfinite(hi) and hi != np.inf or lo>hi:
            raise InfeasiblePortfolioError(f"Límites inválidos para activo {i}")
        if lo<0 and not allow_short: raise ValueError("Límites negativos requieren allow_short=True")
        out.append((lo,hi))
    return out

def _groups(groups,n):
    out=[]
    for j,g in enumerate(groups or []):
        ix=np.asarray(g["indices"],dtype=int)
        if ix.ndim!=1 or len(ix)==0 or len(set(ix.tolist()))!=len(ix) or (ix<0).any() or (ix>=n).any():
            raise ValueError(f"Índices inválidos en grupo {j}")
        lo=float(g.get("min",-np.inf)); hi=float(g.get("max",np.inf))
        if lo>hi: raise InfeasiblePortfolioError(f"Límites incompatibles en grupo {j}")
        out.append({"name":g.get("name",f"group_{j}"),"indices":ix,"min":lo,"max":hi})
    return out

def _feasible(bounds,groups,n):
    aub=[]; bub=[]
    for g in groups:
        row=np.zeros(n); row[g["indices"]]=1
        if np.isfinite(g["max"]): aub.append(row); bub.append(g["max"])
        if np.isfinite(g["min"]): aub.append(-row); bub.append(-g["min"])
    res=linprog(np.zeros(n),A_ub=np.asarray(aub) if aub else None,b_ub=np.asarray(bub) if bub else None,
                A_eq=np.ones((1,n)),b_eq=np.ones(1),bounds=bounds,method="highs")
    if not res.success: raise InfeasiblePortfolioError(f"Restricciones incompatibles: {res.message}")
    return res.x

def optimize_portfolio(mean_returns,covariance,objective="gmvp",min_weight=0.0,max_weight=1.0,
                       risk_free_rate=0.0,target_return=None,group_constraints=None,
                       asset_bounds=None,allow_short=False):
    mu=np.asarray(mean_returns,float); cov=np.asarray(covariance,float)
    if mu.ndim!=1 or not len(mu) or cov.shape!=(len(mu),len(mu)) or not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("Medias/covarianza no válidas")
    if not np.allclose(cov,cov.T,atol=1e-9): raise ValueError("Covarianza debe ser simétrica")
    n=len(mu); bds=_bounds(n,min_weight,max_weight,asset_bounds,allow_short); groups=_groups(group_constraints,n)
    x0=_feasible(bds,groups,n)
    cons=[{"type":"eq","fun":lambda w:float(w.sum()-1)}]
    for g in groups:
        ix,lo,hi=g["indices"],g["min"],g["max"]
        if np.isfinite(lo): cons.append({"type":"ineq","fun":lambda w,ix=ix,lo=lo:float(w[ix].sum()-lo)})
        if np.isfinite(hi): cons.append({"type":"ineq","fun":lambda w,ix=ix,hi=hi:float(hi-w[ix].sum())})
    var=lambda w:float(w@cov@w)
    if objective=="gmvp": fun=var
    elif objective=="max_sharpe": fun=lambda w:-float((w@mu-risk_free_rate)/max(np.sqrt(max(var(w),0)),1e-15))
    elif objective=="target_return":
        if target_return is None: raise ValueError("target_return es obligatorio")
        cons.append({"type":"eq","fun":lambda w:float(w@mu-target_return)}); fun=var
    else: raise ValueError(f"Objetivo no soportado: {objective}")
    res=minimize(fun,x0,method="SLSQP",bounds=bds,constraints=cons,options={"maxiter":3000,"ftol":1e-12})
    if not res.success: raise InfeasiblePortfolioError(f"No se encontró solución factible: {res.message}")
    w=res.x
    if abs(w.sum()-1)>1e-7: raise RuntimeError("Los pesos no suman uno")
    exposures={g["name"]:float(w[g["indices"]].sum()) for g in groups}
    return {"weights":w,"expected_return":float(w@mu),"variance":var(w),"volatility":float(np.sqrt(max(var(w),0))),
            "objective":objective,"group_exposures":exposures,"gross_exposure":float(np.abs(w).sum()),
            "short_exposure":float(np.abs(w[w<0]).sum()),"net_exposure":float(w.sum()),"allow_short":bool(allow_short)}

def efficient_frontier(mean_returns,covariance,points=25,min_weight=0.0,max_weight=1.0,
                       group_constraints=None,asset_bounds=None,allow_short=False):
    mu=np.asarray(mean_returns,float); cov=np.asarray(covariance,float); n=len(mu)
    bds=_bounds(n,min_weight,max_weight,asset_bounds,allow_short); groups=_groups(group_constraints,n)
    _feasible(bds,groups,n)
    cons=[{"type":"eq","fun":lambda w:float(w.sum()-1)}]
    for g in groups:
        ix,lo,hi=g["indices"],g["min"],g["max"]
        if np.isfinite(lo): cons.append({"type":"ineq","fun":lambda w,ix=ix,lo=lo:float(w[ix].sum()-lo)})
        if np.isfinite(hi): cons.append({"type":"ineq","fun":lambda w,ix=ix,hi=hi:float(hi-w[ix].sum())})
    x0=_feasible(bds,groups,n)
    rmin=minimize(lambda w:float(w@mu),x0,method="SLSQP",bounds=bds,constraints=cons)
    rmax=minimize(lambda w:-float(w@mu),x0,method="SLSQP",bounds=bds,constraints=cons)
    if not rmin.success or not rmax.success: raise InfeasiblePortfolioError("No se pudo obtener el rango de retornos factibles")
    targets=np.linspace(float(rmin.x@mu),float(rmax.x@mu),max(2,int(points))); rows=[]
    for target in targets:
        result=optimize_portfolio(mu,cov,"target_return",min_weight,max_weight,target_return=float(target),
                                  group_constraints=groups,asset_bounds=bds,allow_short=allow_short)
        rows.append({"target_return":target,"volatility":result["volatility"],"variance":result["variance"],
                     "weights":result["weights"],"group_exposures":result["group_exposures"]})
    return rows

def constraints_from_portfolio_config(portfolio_config,symbols):
    symbols=list(symbols)
    if len(symbols)!=len(set(symbols)): raise ValueError("Símbolos duplicados")
    cfg=(portfolio_config or {}).get("constraints",{}) or {}; lo=float(cfg.get("min_weight",0)); hi=float(cfg.get("max_weight",1))
    per=cfg.get("asset_bounds",{}) or {}; unknown=set(per)-set(symbols)
    if unknown: raise ValueError(f"Símbolos desconocidos: {sorted(unknown)}")
    bounds=[(float(per.get(s,{}).get("min",lo)),float(per.get(s,{}).get("max",hi))) for s in symbols]
    groups=[]
    for g in cfg.get("groups",[]) or []:
        members=g.get("members",[]); unknown=set(members)-set(symbols)
        if not members or unknown: raise ValueError(f"Miembros vacíos/desconocidos en grupo {g.get('name')}: {sorted(unknown)}")
        groups.append({"name":g.get("name",f"group_{len(groups)}"),"indices":[symbols.index(s) for s in members],
                       "min":float(g.get("min",-np.inf)),"max":float(g.get("max",np.inf))})
    return {"asset_bounds":bounds,"group_constraints":groups,"allow_short":bool(cfg.get("allow_short",False))}
