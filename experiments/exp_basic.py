import os
from model import SimpleTM
import torch

# Add this at the beginning of your training script
import torch._dynamo as dynamo
dynamo.config.suppress_errors = True

class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'SimpleTM': SimpleTM,
        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

        if self.args.compile:
            self.model = torch.compile(
                self.model,
            )

        # conta todos os parâmetros e, separadamente, os que recebem gradientes
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        # Calculate memory usage in bytes and convert to megabytes
        memory_usage_bytes = trainable_params * 4    # 4 bytes per float32 parameter
        memory_usage_MB = memory_usage_bytes / (1024 ** 2) 
        print(f"Total trainable parameters: {trainable_params}")
        print(f"Total parameters: {total_params}")
        print(f"Memory usage for trainable parameters: {memory_usage_MB:.2f} MB")
        
        # Measure static memory footprint
        print(f"Static memory footprint (allocated): {torch.cuda.memory_allocated() / (1024 ** 2):.2f} MB")
        print(f"Static memory footprint (reserved): {torch.cuda.memory_reserved() / (1024 ** 2):.2f} MB")


    def _build_model(self):
        raise NotImplementedError

    def _acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass