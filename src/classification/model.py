import torch
import torch.nn as nn

try:
    from torchvision import models
except ImportError:
    class _TorchHubModels:
        @staticmethod
        def resnet18(pretrained=True):
            try:
                return torch.hub.load('pytorch/vision', 'resnet18', pretrained=pretrained)
            except Exception as exc:
                raise ImportError(
                    'torchvision is not installed and torch.hub fallback failed. '
                    'Install torchvision or enable internet access for torch.hub.'
                ) from exc
    models = _TorchHubModels()


def get_model(num_classes):

    model = models.resnet18(pretrained=True) #imports pretrained ResNet18 model

    for param in model.parameters():
        param.requires_grad = False #Freeze model parameters
    
    for param in model.layer4.parameters():
        param.requires_grad = True #Unfreeze last layer
    
    for param in model.fc.parameters():
        param.requires_grad = True #Unfreeze last layer

    model.fc = nn.Linear(model.fc.in_features, num_classes) #maps input features of CNN network to number of classes or dishes

    return model