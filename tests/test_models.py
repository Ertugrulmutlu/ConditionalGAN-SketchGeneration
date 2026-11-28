import unittest
import torch
from train_cgan import build_models,train_step

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)
    def setUp(self):
        torch.manual_seed(42); self.g,self.d=build_models(8,3,4)
        self.z=torch.randn(2,8,1,1); self.y=torch.tensor([0,2])
    def test_generator_shape_and_range(self):
        x=self.g(self.z,self.y)
        self.assertEqual(tuple(x.shape),(2,1,64,64)); self.assertTrue(torch.isfinite(x).all()); self.assertLessEqual(float(x.detach().abs().max()),1.)
    def test_discriminator_shape(self):
        x=self.g(self.z,self.y); self.assertEqual(tuple(self.d(x,self.y).shape),(2,))
    def test_label_embedding_changes_output(self):
        self.g.eval()
        with torch.no_grad():
            a=self.g(self.z,self.y); b=self.g(self.z,torch.tensor([1,1]))
        self.assertFalse(torch.allclose(a,b))
    def test_noise_changes_output(self):
        self.g.eval()
        with torch.no_grad(): self.assertFalse(torch.allclose(self.g(self.z,self.y),self.g(self.z+1,self.y)))
    def test_train_step(self):
        og=torch.optim.Adam(self.g.parameters()); od=torch.optim.Adam(self.d.parameters()); old=next(self.g.parameters()).detach().clone()
        ld,lg=train_step(self.g,self.d,og,od,torch.randn(2,1,64,64).clamp(-1,1),self.y,8,3)
        self.assertTrue(torch.isfinite(torch.tensor([ld,lg])).all()); self.assertFalse(torch.equal(old,next(self.g.parameters())))
        self.assertTrue(all(p.requires_grad for p in self.d.parameters()))
    def test_state_dict_roundtrip(self):
        g,_=build_models(8,3,4); g.load_state_dict(self.g.state_dict()); g.eval(); self.g.eval()
        with torch.no_grad(): torch.testing.assert_close(g(self.z,self.y),self.g(self.z,self.y))
