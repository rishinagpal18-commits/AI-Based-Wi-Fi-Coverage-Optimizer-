import unittest
import numpy as np
from core.calibration import fit_global_parameters, ResidualKriging, calibrate_layout

class CalibrationTests(unittest.TestCase):
 def test_fit_synthetic_known_truth_and_loo(self):
  rows=[]
  for i,d in enumerate([1.2,1.8,2.5,3.4,4.2,5.5,6.4,7.8]):
   rows.append({'x':float(i),'y':0.0,'distance_m':d,'band_ghz':2.4,'tx_power_dbm':20.,'wall_loss_db':float(i%3)*2,'rssi_dbm':20-20*np.log10(4*np.pi*2.4e9/299792458)-10*2.7*np.log10(d)-1.6*(i%3)*2+3.5})
  fit=fit_global_parameters(rows)
  self.assertLess(fit['rmse_after_db'],fit['rmse_before_db'])
  self.assertLess(fit['loo_rmse_db'],5.0)
  self.assertTrue(1.2 <= fit['parameters']['path_loss_exponent'] <= 5)
 def test_kriging_interpolates_near_sample_and_uncertainty(self):
  gp=ResidualKriging(length_scale_m=2).fit([[0,0],[5,0],[0,5]],[4,-2,1])
  mean,std=gp.predict([[0,0],[2,2]])
  self.assertGreater(mean[0],0.5); self.assertTrue(np.all(std>=0))
 def test_requires_minimum_samples(self):
  with self.assertRaises(ValueError): fit_global_parameters([{'x':0,'y':0,'rssi_dbm':-50}])
 def test_leave_one_out_is_unavailable_for_tiny_sample_sets(self):
  rows=[]
  for d in (1.2, 2.0, 3.5):
   rows.append({'x':d,'y':0.0,'distance_m':d,'band_ghz':2.4,'tx_power_dbm':20.0,'wall_loss_db':0.0,'rssi_dbm':-40-20*np.log10(d)})
  result=fit_global_parameters(rows)
  self.assertIsNone(result['loo_rmse_db'])
  self.assertIsNone(result['loo_predicted_dbm'])
if __name__=='__main__': unittest.main()
