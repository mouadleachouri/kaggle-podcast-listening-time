from torch.nn import Module, Linear
from torch.nn.functional import relu, cross_entropy
from torch.utils.data import DataLoader


class NeuralNet(Module):
    def __init__(self, input_size, hidden_size_1, output_size, batch_size):
        super().__init__()
        self.fc1 = Linear(input_size, hidden_size_1)
        self.fc2 = Linear(hidden_size_1, output_size)
        self.hyperparams = {'batch_size': batch_size}

    def forward(self, input):
        output = self.fc1(input)
        output = relu(output)
        output = self.fc2(output)
        
    def get_loss(self, y_pred, y_true):
        return cross_entropy(y_pred, y_true)
    
    def train(self, dataset):
        dataloader = DataLoader(dataset, batch_size=self.hyperparams['batch_size'], shuffle=True)
