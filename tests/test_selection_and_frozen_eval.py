"""Protect train-all selection and unseen-action evaluation from silent leakage."""
import json
from pathlib import Path
import tempfile
import unittest
from mobileposer_research.position.selection import check_selection_split
from mobileposer_research.position.evaluate_real import frozen_evaluation_paths
from mobileposer_research.position.placement import EIGHT_PROTOCOL, placement_metadata


class SelectionAndEvaluationTest(unittest.TestCase):
    def test_refit_requires_explicit_pretest_epoch_source_and_no_val(self):
        with self.assertRaises(ValueError):
            check_selection_split({'train':{'selection':'fixed_epochs'}},10,0)
        cfg={'train':{'selection':'fixed_epochs','epoch_selection_source':'inner_decision.json'}}
        self.assertEqual(check_selection_split(cfg,10,0),'fixed_epochs')
        with self.assertRaises(ValueError):check_selection_split(cfg,10,1)
        with self.assertRaises(ValueError):check_selection_split(cfg,0,0)
        with self.assertRaises(ValueError):check_selection_split({},10,0)
        self.assertEqual(check_selection_split({},10,1),'best_joint_acc')

    def test_eval_whitelist_does_not_scan_other_actions_and_rejects_leaks(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ['held_action','training_action']:
                (root/name).mkdir();(root/name/'labels.pt').touch()
            m={**placement_metadata(EIGHT_PROTOCOL),'source_root':str(root),'clip_order':['held_action'],
               'test_clips':['held_action'],'train_clips':[],'val_clips':[]}
            file=root/'split.json';file.write_text(json.dumps(m))
            self.assertEqual(frozen_evaluation_paths(file,root,EIGHT_PROTOCOL),[root/'held_action'])
            for paths in [['held_action','held_action'],['../escape'],[str(root/'held_action')]]:
                broken={**m,'clip_order':paths,'test_clips':paths};file.write_text(json.dumps(broken))
                with self.assertRaises(ValueError):frozen_evaluation_paths(file,root,EIGHT_PROTOCOL)
            m['train_clips']=['training_action'];file.write_text(json.dumps(m))
            with self.assertRaises(ValueError):frozen_evaluation_paths(file,root,EIGHT_PROTOCOL)


if __name__=='__main__':unittest.main()
