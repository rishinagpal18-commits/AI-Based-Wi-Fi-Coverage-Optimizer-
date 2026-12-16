"""Measurement calibration and spatial residual correction.

RSSI measurements are observations, not ground truth unless collected with a
calibrated receiver. Fit parameters are global empirical corrections.
"""
from __future__ import annotations
import csv, json, math
from pathlib import Path
from typing import Any, Iterable
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

# Match the uncalibrated propagation engine. Calibration metadata overrides these
# values only after an explicit fit has been performed.
DEFAULTS = {"path_loss_exponent": 2.0, "material_loss_scale": 1.0, "tx_offset_db": 0.0}

def load_measurements_csv(path: str | Path) -> list[dict[str, Any]]:
    rows=[]
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        for i,row in enumerate(reader, start=2):
            def number(key, required=True):
                raw=row.get(key)
                if raw in (None, '') and not required: return None
                try: v=float(raw)
                except (TypeError,ValueError) as e: raise ValueError(f"CSV row {i}: invalid {key}") from e
                if not math.isfinite(v): raise ValueError(f"CSV row {i}: non-finite {key}")
                return v
            rows.append({"x":number("x"),"y":number("y"),"rssi_dbm":number("rssi_dbm"),"band_ghz":number("band_ghz",False) or 2.4,"tx_power_dbm":number("tx_power_dbm",False) or 20.0,"distance_m":max(0.5,number("distance_m",False) or 1.0),"wall_loss_db":max(0.0,number("wall_loss_db",False) or 0.0),"layout_id":row.get("layout_id") or "unknown","source":row.get("source") or "phone_csv"})
    if not rows: raise ValueError("CSV contains no measurements")
    return rows

def _predict(rows, p):
    n, scale, offset=p
    # Reference path loss at 1 m, frequency-dependent free-space baseline.
    f=np.asarray([r.get('band_ghz',2.4) for r in rows],float)
    fspl1=20*np.log10(4*np.pi*f*1e9/299792458.0)
    d=np.maximum(np.asarray([r.get('distance_m',1.0) for r in rows],float),0.5)
    tx=np.asarray([r.get('tx_power_dbm',20.0) for r in rows],float)
    gain=np.asarray([r.get('antenna_gain_dbi',0.0) for r in rows],float)
    walls=np.asarray([r.get('wall_loss_db',0.0) for r in rows],float)
    # Match core.propagation._path_loss_db exactly: free-space path loss uses
    # exponent 2, and the fitted excess exponent applies only beyond 1 metre.
    distance_loss = 20.0*np.log10(d) + 10.0*(n-2.0)*np.log10(np.maximum(d, 1.0))
    return tx+gain+offset-fspl1-distance_loss-scale*walls

def fit_global_parameters(measurements: Iterable[dict[str, Any]], initial: dict[str,float]|None=None) -> dict[str,Any]:
    rows=list(measurements)
    if len(rows)<3: raise ValueError("At least 3 measurements are required for calibration")
    y=np.asarray([float(r['rssi_dbm']) for r in rows])
    p0=initial or DEFAULTS
    x0=[float(p0['path_loss_exponent']),float(p0['material_loss_scale']),float(p0['tx_offset_db'])]
    fit=least_squares(lambda p:_predict(rows,p)-y,x0=x0,bounds=([1.2,0.0,-20.0],[5.0,4.0,20.0]),loss='soft_l1')
    pred=_predict(rows,fit.x)
    loo=[]
    # With three or four observations, a 3-parameter model can trivially
    # overfit each training fold. Mark cross-validation unavailable instead of
    # reporting in-sample predictions as leave-one-out results.
    if len(rows)>=5:
        for i in range(len(rows)):
            train=[r for j,r in enumerate(rows) if i!=j]
            target=y[[j for j in range(len(rows)) if j!=i]]
            sub=least_squares(
                lambda p:_predict(train,p)-target,
                x0=[DEFAULTS['path_loss_exponent'], DEFAULTS['material_loss_scale'], DEFAULTS['tx_offset_db']],
                bounds=([1.2,0.0,-20.0],[5.0,4.0,20.0]),
                loss='soft_l1', max_nfev=300,
            )
            loo.append(float(_predict([rows[i]],sub.x)[0]))
    else:
        loo=None
    rmse=lambda a,b: float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))
    before=_predict(rows,[DEFAULTS['path_loss_exponent'],DEFAULTS['material_loss_scale'],DEFAULTS['tx_offset_db']])
    return {"parameters":{"path_loss_exponent":float(fit.x[0]),"material_loss_scale":float(fit.x[1]),"tx_offset_db":float(fit.x[2])},"bounds":{"path_loss_exponent":[1.2,5.0],"material_loss_scale":[0.0,4.0],"tx_offset_db":[-20.0,20.0]},"sample_count":len(rows),"rmse_before_db":rmse(before,y),"rmse_after_db":rmse(pred,y),"loo_rmse_db":rmse(loo,y) if loo is not None else None,"predicted_dbm":pred.tolist(),"measured_dbm":y.tolist(),"loo_predicted_dbm":loo,"success":bool(fit.success),"message":str(fit.message)}

class ResidualKriging:
    """Small-data Gaussian RBF kriging residual correction with uncertainty."""
    def __init__(self, length_scale_m:float=2.5, noise_db:float=2.0, max_points:int=300):
        self.length_scale_m=float(length_scale_m); self.noise_db=float(noise_db); self.max_points=int(max_points); self.xy=None; self.alpha=None; self.chol=None
    def fit(self, xy, residual_db):
        xy=np.asarray(xy,dtype=float); y=np.asarray(residual_db,dtype=float)
        if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)!=len(y) or len(y)<2: raise ValueError('Need >=2 (x,y) points and residuals')
        if len(y)>self.max_points:
            idx=np.linspace(0,len(y)-1,self.max_points).astype(int); xy=xy[idx]; y=y[idx]
        self.xy=xy; d=cdist(xy,xy); K=np.exp(-0.5*(d/self.length_scale_m)**2); K.flat[::len(K)+1]+=self.noise_db**2
        self.chol=np.linalg.cholesky(K+np.eye(len(K))*1e-8); self.alpha=np.linalg.solve(self.chol.T,np.linalg.solve(self.chol,y)); return self
    def predict(self, xy):
        if self.xy is None: raise RuntimeError('fit must be called first')
        q=np.asarray(xy,dtype=float); k=np.exp(-0.5*(cdist(q,self.xy)/self.length_scale_m)**2); mean=k@self.alpha
        v=np.linalg.solve(self.chol,k.T); var=np.maximum(0.0,1.0-np.sum(v*v,axis=0))*max(self.noise_db**2,1.0)
        return mean.reshape(q.shape[:-1]),np.sqrt(var).reshape(q.shape[:-1])
    def to_dict(self):
        return {"length_scale_m":self.length_scale_m,"noise_db":self.noise_db,"xy":self.xy.tolist(),"alpha":self.alpha.tolist()}

def calibrate_layout(layout:dict[str,Any], measurements:list[dict[str,Any]]) -> dict[str,Any]:
    result=fit_global_parameters(measurements)
    xy=np.asarray([[r['x'],r['y']] for r in measurements]); residual=np.asarray(result['measured_dbm'])-np.asarray(result['predicted_dbm'])
    gp=ResidualKriging().fit(xy,residual)
    updated=dict(layout); metadata=dict(updated.get('metadata') or {})
    metadata['calibration']={"parameters":result['parameters'],"sample_count":result['sample_count'],"rmse_before_db":result['rmse_before_db'],"rmse_after_db":result['rmse_after_db'],"loo_rmse_db":result['loo_rmse_db'],"residual_kriging":gp.to_dict(),"warning":"Empirical calibration; receiver readings and simplified wall-loss model introduce uncertainty."}
    updated['metadata']=metadata
    result['layout']=updated
    return result

def predict_saved_residual(model: dict[str, Any], x_coords_m, y_coords_m):
    """Evaluate saved RBF residual mean and heuristic uncertainty on a meshgrid."""
    xy=np.asarray(model.get('xy',[]),dtype=float); alpha=np.asarray(model.get('alpha',[]),dtype=float)
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)!=len(alpha) or not len(alpha):
        raise ValueError('Saved residual model is malformed')
    xx,yy=np.meshgrid(np.asarray(x_coords_m,dtype=float),np.asarray(y_coords_m,dtype=float))
    q=np.column_stack([xx.ravel(),yy.ravel()]); ls=max(.05,float(model.get('length_scale_m',2.5))); noise=max(.01,float(model.get('noise_db',2.0)))
    K=np.exp(-.5*(cdist(xy,xy)/ls)**2); K.flat[::len(K)+1]+=noise**2
    chol=np.linalg.cholesky(K+np.eye(len(K))*1e-8); k=np.exp(-.5*(cdist(q,xy)/ls)**2)
    mean=(k@alpha).reshape(xx.shape); v=np.linalg.solve(chol,k.T); std=(np.sqrt(np.maximum(0,1-np.sum(v*v,axis=0))*max(noise**2,1))).reshape(xx.shape)
    return mean,std
