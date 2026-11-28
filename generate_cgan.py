"""Generate class-conditioned samples from a checkpoint created by train_cgan.py."""
import argparse
from pathlib import Path
import torch
from torchvision.utils import save_image
from train_cgan import build_models


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--class-name',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--count',type=int,default=8)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if not 1<=a.count<=64: p.error('count must be 1–64')
    if a.output.exists(): p.error('Output exists; choose a fresh file')
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    c=ck['config']
    if c['architecture']!='projection-cgan-64': p.error('Unsupported architecture')
    if a.class_name not in c['classes']: p.error('Available classes: '+', '.join(c['classes']))
    g,_=build_models(c['z_dim'],len(c['classes']),c['features']); g.load_state_dict(ck['generator']); g.eval()
    torch.manual_seed(a.seed)
    with torch.inference_mode(): images=g(torch.randn(a.count,c['z_dim'],1,1),torch.full((a.count,),c['classes'].index(a.class_name),dtype=torch.long))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    save_image(images,a.output,nrow=4,normalize=True,value_range=(-1,1))
    if c['synthetic_smoke']: print('WARNING: synthetic smoke checkpoint, not a trained sketch model')

if __name__=='__main__': main()
