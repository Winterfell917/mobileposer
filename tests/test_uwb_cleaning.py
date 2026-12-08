import unittest
import torch
from tools.clean_eight_uwb import filtered_mask
from mobileposer_research.position.data.live import pick_uwb_m


class UwbCleaningTest(unittest.TestCase):
    def test_threshold_and_fallback_cannot_rescue_rejected_phone(self):
        d=torch.tensor([[1.,3.1],[3.2,1.],[3.1,0.],[3.,3.],[1.,0.]])
        v=torch.tensor([[1,1],[1,1],[1,0],[1,1],[1,0]],dtype=torch.bool)
        before=d.clone();mask,reject=filtered_mask(d,v)
        self.assertEqual(reject.tolist(),[True,False,True,False,False])
        selected,valid=pick_uwb_m(d,mask,0,1)
        self.assertEqual(valid.tolist(),[False,True,False,True,True])
        self.assertTrue((selected[valid]<=3).all())
        torch.testing.assert_close(d,before)


if __name__=='__main__':unittest.main()
