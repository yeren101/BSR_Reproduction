import contextlib,csv,io,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'project/scripts'))
from paired_geometry import ROOT,make_plan,place,compose,load_protocol
from paired_subject_assets import save_checked
import paired_subject_assets as assets
from run_paired_bsr import summarize,EXPERIMENTS


class PairedTests(unittest.TestCase):
    def test_100_subjects_preserve_recipe_and_balance_each_class(self):
        full=load_protocol(1000);small=load_protocol(100)
        self.assertEqual(small['attack'],full['attack'])
        self.assertEqual(small['models'],full['models'])
        rows=make_plan(small)
        self.assertEqual(len({r['id'] for r in rows}),100)
        for q in range(4):self.assertEqual(sum(r['quadrant']==q for r in rows),25)
        for c in small['classes']:
            for q in range(4):self.assertEqual(sum(r['category']==c['name'] and r['quadrant']==q for r in rows),1)
        with self.assertRaises(ValueError):load_protocol(101)

    def test_100_plan_is_separate_and_review_has_five_sheets(self):
        with tempfile.TemporaryDirectory() as d:
            def stage(name,count):
                with patch.object(sys,'argv',['assets',name,'--count',str(count),'--root',d]),contextlib.redirect_stdout(io.StringIO()):assets.main()
            stage('plan',100);stage('review',100)
            base=Path(d);plan=json.loads((base/'plan.json').read_text())
            self.assertEqual(plan['protocol']['n'],100)
            self.assertEqual(len(list((base/'review').glob('sheet_*.jpg'))),5)
            self.assertEqual((base/'review/index.html').read_text().count('<img '),5)
            with self.assertRaises(ValueError):stage('plan',1000)

    def test_100_subject_summary_has_48_correct_denominators(self):
        models=['m1','m2','m3','m4']
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            for exp_index,exp in enumerate(EXPERIMENTS):
                wrong=(exp_index+1)*10
                for source in models:
                    folder=out/'attacks'/exp/source/'metrics';folder.mkdir(parents=True)
                    for target in models:
                        rows=[dict(filename='%04d.png'%i,label=1,clean_pred=1,adv_pred=2 if i<wrong else 1) for i in range(100)]
                        with (folder/(target+'.csv')).open('w',newline='') as f:
                            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
                        (folder/(target+'.json')).write_text(json.dumps(dict(n=100,clean_accuracy=1,asr_all=wrong/100,n_clean_correct=100,asr_clean_correct=wrong/100,max_linf_uint8=16)))
            summarize(out,models,100)
            with (out/'summary.csv').open(encoding='utf-8-sig') as f:summary=list(csv.DictReader(f))
            self.assertEqual(len(summary),48)
            self.assertTrue(all(r['n']=='100' and r['n_common_clean_correct']=='100' for r in summary))
            self.assertEqual(sum(r['white_box']=='True' for r in summary),12)
            self.assertAlmostEqual(float(summary[1]['asr_common_clean_correct']),.2)
            with (out/'paired_deltas.csv').open(encoding='utf-8-sig') as f:deltas=list(csv.DictReader(f))
            self.assertEqual(len(deltas),32)
            self.assertAlmostEqual(float(deltas[0]['delta_asr_all_pp']),10)
            self.assertAlmostEqual(float(deltas[1]['delta_asr_all_pp']),20)

    def test_balanced_plan_and_label_mapping(self):
        config=json.loads((ROOT/'configs/paired_bsr/protocol.json').read_text())
        cats=json.loads((ROOT/'configs/paired_bsr/imagenet_categories.json').read_text())['categories']
        rows=make_plan(config)
        self.assertEqual(len({r['id'] for r in rows}),1000)
        for q in range(4):self.assertEqual(sum(r['quadrant']==q for r in rows),250)
        for c in config['classes']:
            self.assertEqual(cats[c['label']-1],c['name'])
            for q in range(4):self.assertEqual(sum(r['category']==c['name'] and r['quadrant']==q for r in rows),10)

    def test_foreground_exactly_identical_and_white_background(self):
        rgba=np.zeros((40,60,4),dtype=np.uint8);rgba[3:37,4:56,:3]=[45,103,201];rgba[3:37,4:56,3]=255
        for point in [(.25,.25),(.75,.25),(.25,.75),(.75,.75)]:
            rgb,mask,box=place(Image.fromarray(rgba),point,.42)
            a=np.asarray(compose(rgb,mask,Image.new('RGB',(299,299),'white')))
            b=np.asarray(compose(rgb,mask,Image.new('RGB',(299,299),'green')))
            self.assertTrue(np.array_equal(a[mask],b[mask]));self.assertTrue(np.all(a[~mask]==255))
            self.assertLess(abs((box[0]+box[2])/2-point[0]*299),1)
        rgb,mask,box=place(Image.fromarray(rgba),(.5,.5),.88)
        self.assertAlmostEqual(max(box[2]-box[0],box[3]-box[1])/299,.88,places=2)

    def test_metadata_does_not_pollute_evaluation_image_folder(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'val_rs/test.png';save_checked(Image.new('RGB',(299,299),'white'),path,{'seed':1})
            self.assertEqual([p.name for p in path.parent.iterdir() if p.is_file()],['test.png'])
            save_checked(None,path,{'seed':1})
            with self.assertRaises(ValueError):save_checked(None,path,{'seed':2})
            save_checked(Image.new('RGB',(299,299),'blue'),path,{'seed':2},replace=True)
            self.assertTrue((path.parent/'.history').exists())

    def test_common_clean_subset_and_no_zero_denominator(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            for exp in EXPERIMENTS:
                folder=out/'attacks'/exp/'model/metrics';folder.mkdir(parents=True)
                rows=[dict(filename='%04d.png'%i,label=1,clean_pred=2 if exp==EXPERIMENTS[1] else 1,adv_pred=2) for i in range(1000)]
                with (folder/'model.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
                (folder/'model.json').write_text(json.dumps(dict(clean_accuracy=0 if exp==EXPERIMENTS[1] else 1,asr_all=1,n_clean_correct=0 if exp==EXPERIMENTS[1] else 1000,asr_clean_correct=None if exp==EXPERIMENTS[1] else 1,max_linf_uint8=16)))
            summarize(out,['model'])
            rows=list(csv.DictReader(io.StringIO((out/'summary.csv').read_text(encoding='utf-8-sig'))))
            self.assertEqual(len(rows),3);self.assertTrue(all(r['n_common_clean_correct']=='0' and r['asr_common_clean_correct']=='' for r in rows))

    def test_replacement_selection_is_reused_without_attempt_flag(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);(base/'raw').mkdir()
            Image.new('RGB',(32,32),'red').save(base/'raw/pair_0000_subject_a1.png')
            Image.new('RGB',(32,32),'blue').save(base/'raw/pair_0000_background_a1.png')
            mask=np.zeros((32,32),bool);mask[8:24,8:24]=True
            def stage(name,*extra):
                argv=['paired_subject_assets.py',name,'--root',d,'--ids','pair_0000',*extra]
                with patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO()):assets.main()
            with patch.object(assets,'Segmenter') as model:
                model.return_value.mask.return_value=(mask,dict(area_fraction=.25))
                stage('extract','--attempt','1')
                stage('select','--attempt','1')
                stage('compose')
                stage('extract')
                self.assertEqual(model.return_value.mask.call_count,1)
            self.assertTrue((base/'exp1_white_quadrant/val_rs/pair_0000.png').exists())


if __name__=='__main__':unittest.main()
