"""Generate reproducible synthetic calibration metrics and predicted-vs-measured SVG."""
import json, math, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.calibration import fit_global_parameters
rows=[]
for i,d in enumerate([1.1,1.4,1.8,2.2,2.8,3.3,4.0,4.8,5.7,6.8,8.0,9.5]):
    wall=(i%4)*1.6
    truth=20-20*math.log10(4*math.pi*2.4e9/299792458)-10*2.65*math.log10(d)-1.45*wall+2.8
    # fixed, reproducible small measurement noise
    noise=[.2,-.5,.3,.7,-.4,.1,-.2,.4,-.6,.5,-.1,.2][i]
    rows.append({'x':float(i%4)*2.0,'y':float(i//4)*2.0,'distance_m':d,'band_ghz':2.4,'tx_power_dbm':20.,'wall_loss_db':wall,'rssi_dbm':truth+noise})
result=fit_global_parameters(rows)
report={k:v for k,v in result.items() if k not in ('layout',)}
(ROOT/'benchmarks').mkdir(exist_ok=True)
(ROOT/'benchmarks/synthetic_calibration.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
meas=result['measured_dbm']; pred=result['loo_predicted_dbm']; lo=min(meas+pred)-3; hi=max(meas+pred)+3
W=640;H=480;pad=55
px=lambda x:pad+(x-lo)/(hi-lo)*(W-2*pad)
py=lambda y:H-pad-(y-lo)/(hi-lo)*(H-2*pad)
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="#fff"/><text x="{W/2}" y="25" text-anchor="middle" font-family="sans-serif" font-size="16">Synthetic calibration · leave-one-out predictions</text>']
parts.append(f'<line x1="{px(lo)}" y1="{py(lo)}" x2="{px(hi)}" y2="{py(hi)}" stroke="#888" stroke-dasharray="5 4"/>')
for x,y in zip(meas,pred):parts.append(f'<circle cx="{px(x):.2f}" cy="{py(y):.2f}" r="5" fill="#1976d2" fill-opacity=".8"/>')
parts += [f'<text x="{W/2}" y="{H-10}" text-anchor="middle" font-family="sans-serif" font-size="13">Measured RSSI (dBm)</text>',f'<text x="15" y="{H/2}" transform="rotate(-90 15 {H/2})" text-anchor="middle" font-family="sans-serif" font-size="13">LOO predicted RSSI (dBm)</text>',f'<text x="{W-18}" y="45" text-anchor="end" font-family="sans-serif" font-size="12">LOO RMSE {result["loo_rmse_db"]:.2f} dB</text>','</svg>']
(ROOT/'benchmarks/synthetic_calibration_scatter.svg').write_text('\n'.join(parts),encoding='utf-8')
print(json.dumps({'sample_count':result['sample_count'],'rmse_before_db':result['rmse_before_db'],'rmse_after_db':result['rmse_after_db'],'loo_rmse_db':result['loo_rmse_db'],'parameters':result['parameters']} ,indent=2))
