"""Configurable 64x64 projection cGAN training; historical scripts are unchanged."""
import argparse
import importlib
import json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms, utils


def build_models(z_dim, classes, features):
    # The original directory starts with capital dotted I (U+0130).
    g = importlib.import_module('models.İmproved.generator').ImprovedConditionalGenerator
    d = importlib.import_module('models.İmproved.discriminator').ProjectionDiscriminator
    return g(z_dim, classes, 1, features), d(1, classes, features)


def train_step(g, d, og, od, real, labels, z_dim, classes):
    n = len(real)
    noise = torch.randn(n, z_dim, 1, 1, device=real.device)
    fake_labels = torch.randint(classes, (n,), device=real.device)
    fake = g(noise, fake_labels)
    loss = nn.BCEWithLogitsLoss()
    od.zero_grad(set_to_none=True)
    r, f = d(real, labels), d(fake.detach(), fake_labels)
    ld = (loss(r, torch.full_like(r, .9)) + loss(f, torch.zeros_like(f))) / 2
    ld.backward(); od.step()
    og.zero_grad(set_to_none=True)
    for p in d.parameters(): p.requires_grad_(False)
    try:
        f = d(fake, fake_labels)
        lg = loss(f, torch.ones_like(f))
        lg.backward(); og.step()
    finally:
        for p in d.parameters(): p.requires_grad_(True)
    return float(ld.detach()), float(lg.detach())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('png'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--z-dim', type=int, default=100)
    p.add_argument('--features', type=int, default=32)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--max-batches', type=int, default=None)
    p.add_argument('--smoke', action='store_true', help='One CPU batch of synthetic random tensors, not a trained sketch model')
    a = p.parse_args()
    if min(a.epochs,a.batch_size,a.z_dim,a.features)<1 or (a.max_batches is not None and a.max_batches<1): p.error('Positive sizes required')
    if a.output.exists(): p.error('Output directory already exists; choose a fresh path')
    torch.manual_seed(a.seed)
    device = 'cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device)
    if a.smoke:
        device='cpu'; torch.set_num_threads(1)
        a.epochs=1; a.max_batches=1; a.batch_size=2; a.features=4; a.z_dim=8
        names=['synthetic-0','synthetic-1']; dataset=TensorDataset(torch.rand(2,1,64,64)*2-1,torch.tensor([0,1]))
    else:
        dataset=datasets.ImageFolder(a.data,transform=transforms.Compose([transforms.Grayscale(),transforms.Resize(64),transforms.CenterCrop(64),transforms.ToTensor(),transforms.Normalize([.5],[.5])]))
        names=dataset.classes
    if len(names)<2: p.error('At least two classes required')
    loader=DataLoader(dataset,batch_size=a.batch_size,shuffle=True,num_workers=0)
    g,d=build_models(a.z_dim,len(names),a.features); g=g.to(device); d=d.to(device)
    og=torch.optim.Adam(g.parameters(),lr=6e-4,betas=(.5,.999)); od=torch.optim.Adam(d.parameters(),lr=1e-4,betas=(.5,.999))
    a.output.mkdir(parents=True,exist_ok=False)
    meta={'architecture':'projection-cgan-64','classes':names,'z_dim':a.z_dim,'features':a.features,'seed':a.seed,'synthetic_smoke':a.smoke,'torch_version':str(torch.__version__),'batch_size':a.batch_size,'epochs':a.epochs,'max_batches':a.max_batches,'device':device}
    (a.output/'config.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    fixed_labels=torch.arange(min(len(names),16),device=device)
    fixed_noise=torch.randn(len(fixed_labels),a.z_dim,1,1,device=device)
    history=[]
    for epoch in range(a.epochs):
        for i,(real,labels) in enumerate(loader):
            ld,lg=train_step(g,d,og,od,real.to(device),labels.to(device),a.z_dim,len(names))
            history.append({'epoch':epoch+1,'batch':i+1,'d_loss':ld,'g_loss':lg})
            if a.max_batches and i+1>=a.max_batches: break
        g.eval()
        with torch.no_grad(): utils.save_image(g(fixed_noise,fixed_labels).cpu(),a.output/f'epoch_{epoch+1:03d}.png',nrow=4,normalize=True,value_range=(-1,1))
        g.train()
        torch.save({'config':meta,'generator':g.state_dict(),'discriminator':d.state_dict(),'epoch':epoch+1},a.output/'checkpoint.pt')
        (a.output/'losses.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        print(f'Epoch {epoch+1}: D={ld:.4f}, G={lg:.4f}')
    print('Synthetic plumbing test only.' if a.smoke else 'Training finished; visual outputs are not a quality metric.')

if __name__=='__main__': main()
