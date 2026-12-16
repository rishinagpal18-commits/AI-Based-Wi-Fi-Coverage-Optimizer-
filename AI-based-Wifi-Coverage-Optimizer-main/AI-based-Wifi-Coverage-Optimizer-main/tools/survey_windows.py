"""Windows Wi-Fi survey logger. RSSI inferred from netsh signal % is approximate.
Usage: python tools/survey_windows.py --x 2.4 --y 5.1 --output survey.csv
CSV phone imports use tools/import_survey_csv.py or core.calibration.load_measurements_csv.
"""
import argparse,csv,platform,re,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path

def read_windows_signal():
    if platform.system()!='Windows': raise RuntimeError('netsh survey requires Windows; import phone CSV on other systems')
    out=subprocess.run(['netsh','wlan','show','interfaces'],capture_output=True,text=True,encoding='utf-8',errors='replace',check=True).stdout
    def field(pattern):
        m=re.search(pattern,out,re.I|re.M)
        return m.group(1).strip() if m else ''
    pct=field(r'^\s*Signal\s*:\s*(\d+)\s*%')
    if not pct: raise RuntimeError('No connected Wi-Fi signal percentage found; connect to Wi-Fi first')
    percent=max(1,min(100,int(pct)))
    # Common vendor-independent rule-of-thumb conversion; not calibrated RSSI.
    approximate_dbm=(percent/2)-100
    return {"signal_percent":percent,"rssi_dbm":float(approximate_dbm),"signal_is_approximate":True,"ssid":field(r'^\s*SSID\s*:\s*(.*)$'),"interface":field(r'^\s*Name\s*:\s*(.*)$'),"source":"windows_netsh_percent_approximation"}

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--x',type=float,required=True,help='map x coordinate in metres (click coordinate from editor)'); ap.add_argument('--y',type=float,required=True); ap.add_argument('--output',default='survey_measurements.csv'); ap.add_argument('--band-ghz',type=float,default=2.4); ap.add_argument('--tx-power-dbm',type=float,default=20.0); ap.add_argument('--distance-m',type=float,default=1.0); ap.add_argument('--wall-loss-db',type=float,default=0.0); ap.add_argument('--layout-id',default='unknown'); args=ap.parse_args()
    try: signal=read_windows_signal()
    except Exception as e: print(f'ERROR: {e}',file=sys.stderr); return 2
    row={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"x":args.x,"y":args.y,"rssi_dbm":signal['rssi_dbm'],"signal_percent":signal['signal_percent'],"signal_is_approximate":True,"band_ghz":args.band_ghz,"tx_power_dbm":args.tx_power_dbm,"distance_m":args.distance_m,"wall_loss_db":args.wall_loss_db,"layout_id":args.layout_id,"ssid":signal['ssid'],"interface":signal['interface'],"source":signal['source']}
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True); exists=path.exists()
    with path.open('a',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=row.keys());
        if not exists: w.writeheader()
        w.writerow(row)
    print(f"Logged {row['signal_percent']}% signal as approximately {row['rssi_dbm']:.1f} dBm at ({args.x:.2f}, {args.y:.2f}) m to {path}")
    print('WARNING: Windows netsh exposes a vendor/driver-reported percentage, not calibrated RSSI. The conversion is only a rough proxy; use a calibrated survey adapter for quantitative RF fitting.')
    return 0
if __name__=='__main__': raise SystemExit(main())
