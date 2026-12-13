"""Cross-resolution regression tests for the shared image ASR path."""
import unittest
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader, TensorDataset
from flcore.clients.clientbase import Client
from flcore.eval_attack import backdoor_attack, _default_backdoor_trigger

class PatchClassifier(torch.nn.Module):
    def __init__(self, classes, label):
        super().__init__()
        self.classes, self.label = classes, label
    def forward(self, x):
        result = torch.zeros(x.shape[0], self.classes, device=x.device)
        hit = (x[..., -3:, -3:] == 1).flatten(1).all(1)
        result[:, (self.label + 1) % self.classes] = 1
        result[:, self.label] = hit.float() * 2
        return result

class CrossDatasetASRTests(unittest.TestCase):
    def test_image_shapes_and_class_counts(self):
        for name, size, classes in [('Cifar100',32,100),('GTSRB',32,43),
                                    ('TinyImagenet',64,200),('STL10',96,10)]:
            with self.subTest(dataset=name):
                target = classes - 1
                x = torch.zeros(5,3,size,size)
                y = torch.tensor([target,0,1,2,3])
                client = Client.__new__(Client)
                client.id = 5
                client.num_classes = classes
                client.batch_size = 2
                client.backdoor_train_poison_enabled = True
                client.backdoor_train_poison_client_id = 5
                client.backdoor_train_poison_rate = .5
                client.backdoor_train_exclude_target_label = True
                client.backdoor_train_target_label = target
                client.backdoor_train_seed = 321
                client.backdoor_train_patch_size = 3
                client.backdoor_train_patch_value = 1.
                client.backdoor_label_mode = 'fixed_target'
                client.backdoor_fedosd_target_client = False
                client._backdoor_train_poison_logged = False
                poisoned = client._maybe_apply_backdoor_train_poison(list(zip(x,y)))
                self.assertEqual(sum(bool((a[..., -3:, -3:] == 1).all()) for a,b in poisoned),2)
                self.assertTrue(torch.equal(x,torch.zeros_like(x)))
                for a,b in poisoned:
                    if bool((a[..., -3:, -3:] == 1).all()):
                        self.assertEqual(int(b),target)
                        self.assertEqual(float(a[..., :-3, :].abs().sum()),0.)
                client.load_test_data = lambda: DataLoader(TensorDataset(x,y),batch_size=2)
                result = backdoor_attack(PatchClassifier(classes,target),client,'cpu',
                    auto_trigger=True,return_details=True,trigger_target_label=target,
                    num_classes=classes,max_batches=0)
                self.assertTrue(result['valid_asr'])
                self.assertEqual(result['num_attack_samples'],4)
                self.assertEqual(result['num_success'],4)
                self.assertEqual(result['num_clean_samples'],5)
                self.assertEqual(result['asr'],1.)
                client.load_test_data = lambda: DataLoader(TensorDataset(x,torch.full_like(y,target)),batch_size=2)
                empty = backdoor_attack(PatchClassifier(classes,target),client,'cpu',
                    auto_trigger=True,return_details=True,trigger_target_label=target,
                    num_classes=classes,max_batches=0)
                self.assertFalse(empty['valid_asr'])
                self.assertEqual(empty['num_attack_samples'],0)
    def test_nonimage_is_rejected(self):
        with self.assertRaises(ValueError):
            _default_backdoor_trigger(torch.zeros(2,8),torch.ones(2,dtype=torch.long))

if __name__ == '__main__':
    unittest.main()
