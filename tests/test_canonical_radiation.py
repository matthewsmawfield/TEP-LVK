from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.utils.canonical_radiation import (
    siren_distance_ratio, einstein_frame_source_mass, gr_detector_frame_mass,
    gr_reported_source_mass, matter_mass_from_gr_reported_source_mass,
    matter_distance_from_gr_siren_distance, event_identity, redshift_provenance,
    matter_mass_from_catalog_source_mass,
)


class CanonicalRadiationTests(unittest.TestCase):
    def test_rule16_known_endpoints(self):
        self.assertEqual(siren_distance_ratio(0),1.)
        self.assertEqual(siren_distance_ratio(1),.5)
        self.assertEqual(einstein_frame_source_mass(40.,1),20.)
        self.assertEqual(gr_detector_frame_mass(40.,1),20.)
        self.assertEqual(gr_reported_source_mass(40.,1),10.)
        self.assertEqual(matter_distance_from_gr_siren_distance(100.,1),200.)

    def test_mass_round_trip_and_conventional_catalog_relation(self):
        z=np.array([0.,.1,1.,10.]); m=np.array([1.,2.,30.,80.])
        reported=gr_reported_source_mass(m,z)
        np.testing.assert_allclose(reported,gr_detector_frame_mass(m,z)/(1+z))
        np.testing.assert_allclose(matter_mass_from_gr_reported_source_mass(reported,z),m)

    def test_catalog_source_mass_with_distinct_catalog_and_host_redshifts(self):
        self.assertAlmostEqual(matter_mass_from_catalog_source_mass(20., .2, .5), 36.)
        self.assertAlmostEqual(matter_mass_from_catalog_source_mass(20., .2, .2), 28.8)

    def test_invalid_endpoints_fail(self):
        for z in [-1,-2,np.nan,np.inf]:
            with self.assertRaises(ValueError):siren_distance_ratio(z)

    def test_event_identity_and_circularity_cannot_disappear(self):
        e={'event_name':'GW150914-v3','redshift':.09,'redshift_source':'dark_siren:GWOSC_no_skymap'}
        self.assertEqual(event_identity(e),'GW150914-v3')
        self.assertEqual(redshift_provenance(e),'circular_gw_distance_redshift')
        with self.assertRaises(ValueError):event_identity({})
        self.assertEqual(redshift_provenance({'redshift':.1}),'unverified')


if __name__ == '__main__':unittest.main()
