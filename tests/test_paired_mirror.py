import importlib.util,json,os,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch

ROOT=Path(__file__).resolve().parents[1]/'project'
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('paired_download',ROOT/'scripts/prepare_paired_models.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class MirrorTests(unittest.TestCase):
    def invoke(self,environment=None,extra=()):
        config=json.loads((ROOT/'configs/paired_bsr/protocol.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);(base/'configs/paired_bsr').mkdir(parents=True)
            (base/'configs/paired_bsr/protocol.json').write_text(json.dumps(config))
            out=base/'models/paired_subjects';source=out/'sam2_source/sam2/build_sam.py';source.parent.mkdir(parents=True);source.write_text('# already downloaded source')
            partial=out/'generation/.cache/huggingface/download/resume.incomplete';partial.parent.mkdir(parents=True);partial.write_bytes(b'keep partial bytes')
            def fake_download(repo,**kwargs):
                dest=Path(kwargs['local_dir']);dest.mkdir(parents=True,exist_ok=True)
                (dest/'fixture.json').write_text('{}')
                self.assertEqual(os.environ['HF_ENDPOINT'],kwargs['endpoint'])
                self.assertEqual(os.environ['HF_HUB_DISABLE_XET'],'1')
                self.assertEqual(os.environ['HF_HUB_ENABLE_HF_TRANSFER'],'0')
            download=Mock(side_effect=fake_download)
            env=dict(os.environ);env.pop('HF_ENDPOINT',None);env.update(environment or {})
            with patch.object(module,'verify_weights') as verify,patch.object(module,'ROOT',base),patch.dict(os.environ,env,clear=True),patch.dict(sys.modules,{'huggingface_hub':SimpleNamespace(snapshot_download=download)}),patch.object(sys,'argv',['prepare_paired_models.py',*extra]):module.main()
            self.assertEqual(verify.call_count,3)
            self.assertEqual(partial.read_bytes(),b'keep partial bytes')
            manifest=json.loads((out/'MANIFEST.json').read_text())
            self.assertFalse(any('.cache' in r['path'] for r in manifest['files']))
            self.assertEqual(manifest['models'],config['models'])
            for call,model in zip(download.call_args_list,config['models'].values()):
                self.assertEqual(call.kwargs['revision'],model['revision']);self.assertFalse(call.kwargs['force_download'])
            self.assertEqual(download.call_args_list[2].kwargs['allow_patterns'],[config['models']['sam2']['checkpoint']])
            return manifest['download_endpoint']

    def test_default_mirror_and_resume_cache(self):self.assertEqual(self.invoke(),'https://hf-mirror.com')
    def test_environment_override(self):self.assertEqual(self.invoke({'HF_ENDPOINT':'https://huggingface.co/'}),'https://huggingface.co')
    def test_command_line_overrides_environment(self):self.assertEqual(self.invoke({'HF_ENDPOINT':'https://hf-mirror.com'},['--endpoint','https://huggingface.co']),'https://huggingface.co')

    def test_transient_error_retries_without_forcing_download(self):
        download=Mock(side_effect=[OSError('network decode error'),'ok'])
        with patch.object(module.time,'sleep'):
            self.assertEqual(module.download_with_retry(download,'repo',3,force_download=False),'ok')
        self.assertEqual(download.call_count,2)
        self.assertFalse(download.call_args.kwargs['force_download'])

    def test_hash_mismatch_retains_the_bad_file_and_fails(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);path=folder/'model.pt';path.write_bytes(b'bad!')
            expected={'test':dict(repo='repo',revision='fixed',files=[dict(path='model.pt',bytes=4,sha256=hashlib.sha256(b'good').hexdigest())])}
            with patch.object(module,'KNOWN_WEIGHTS',expected),self.assertRaises(ValueError):
                module.verify_weights('test',dict(repo='repo',revision='fixed'),folder)
            self.assertEqual(path.read_bytes(),b'bad!')


if __name__=='__main__':unittest.main()
