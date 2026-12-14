"""Manifest creation, verification, split and external evaluation CLI."""
import argparse,json
from pathlib import Path
from .datasets import build_manifest,Dataset,design_split
from .openilt_adapter import run_openilt

def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['manifest','verify','split','openilt']); p.add_argument('--root',type=Path,required=True); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--subset'); p.add_argument('--pixel-nm',type=float); p.add_argument('--task',default='maskopt'); p.add_argument('--design-map',type=Path); p.add_argument('--checksums',type=Path); p.add_argument('--output',type=Path); p.add_argument('--seed',type=int,default=42); p.add_argument('--openilt-root',type=Path); p.add_argument('--sample'); p.add_argument('--upstream-epe',action='store_true'); a=p.parse_args()
    if a.command=='manifest':
        if a.subset is None or a.pixel_nm is None: p.error('manifest requires subset and physical pixel pitch')
        m=build_manifest(a.root,a.subset,task=a.task,pixel_nm=a.pixel_nm,design_ids=json.loads(a.design_map.read_text()) if a.design_map else None,expected_hashes=json.loads(a.checksums.read_text()) if a.checksums else None); a.manifest.write_text(json.dumps(m,indent=2)+'\n'); return
    m=json.loads(a.manifest.read_text()); d=Dataset(a.root,m)
    if a.command=='verify': r={'verified_samples':d.verify(),'integrity':m['integrity'],'source':m['source']}
    elif a.command=='split': d.verify(); r=design_split(m,seed=a.seed)
    else:
        if not a.openilt_root or not a.sample: p.error('openilt requires checkout and sample')
        sample=d.load(a.sample); result=run_openilt(a.openilt_root,sample['pixelILT']>=.5,sample['target'],pixel_nm=m['pixel_nm'],upstream_epe=a.upstream_epe); result.pop('arrays'); r=result
    out=json.dumps(r,indent=2,allow_nan=False)+'\n'
    if a.output: a.output.write_text(out)
    else: print(out,end='')
if __name__=='__main__': main()
