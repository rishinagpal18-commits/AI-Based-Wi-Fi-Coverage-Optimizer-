import argparse,json
from core.calibration import load_measurements_csv
p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--output',default='measurements.json');a=p.parse_args()
rows=load_measurements_csv(a.csv)
with open(a.output,'w',encoding='utf-8') as f: json.dump(rows,f,indent=2)
print(f'Imported {len(rows)} measurements -> {a.output}')
