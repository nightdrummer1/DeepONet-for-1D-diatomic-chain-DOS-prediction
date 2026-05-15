import torch.nn as nn
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd


class DeepONet(nn.Module):
    def __init__(self,input_shape_u,input_shape_x,hidden_layer_u=[16,32,16],hidden_layer_x=[16,32,16],basis_number=16):
        '''
        input: the shape of input
        basis_number: The module is try to simulate the model as a basis, so you need to input the basis number.
        '''
        super(DeepONet, self).__init__()
        self.branch = nn.Sequential(
            nn.Linear(input_shape_u,hidden_layer_u[0]),
            nn.ReLU(),
            nn.Linear(hidden_layer_u[0],hidden_layer_u[1]),
            nn.ReLU(),
            nn.Linear(hidden_layer_u[1],hidden_layer_u[2]),
            nn.ReLU(),
            nn.Linear(hidden_layer_u[2],basis_number)
        )
        self.trunk = nn.Sequential(
            nn.Linear(input_shape_x,hidden_layer_x[0]),
            nn.ReLU(),
            nn.Linear(hidden_layer_x[0],hidden_layer_x[1]),
            nn.ReLU(),
            nn.Linear(hidden_layer_x[1],hidden_layer_x[2]),
            nn.ReLU(),
            nn.Linear(hidden_layer_x[2],basis_number),
        )
        self.bias = nn.Parameter(torch.tensor([0.0])).to('cuda')

    def forward(self,u,y):

        u = self.branch(u)
        y = self.trunk(y)

        fin = torch.sum(u*y,dim=1,keepdim=True) + self.bias

        return fin

class MyModel():

    def __init__(self,epoch,input_shape_u,input_shape_x,hidden_layer_u=[16,32,16],hidden_layer_x=[16,32,16],basis_number=16):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.model = DeepONet(input_shape_u,input_shape_x,hidden_layer_u=[16,32,16],hidden_layer_x=[16,32,16],basis_number=16)

        self.lossfn = nn.MSELoss()

        self.optimizer = torch.optim.AdamW(self.model.parameters(),lr=0.001)

        self.epoch = epoch


    def fit(self,u,y,l):
        self.model.train()

        loss_history = []

        for _ in range(self.epoch):

            self.optimizer.zero_grad()

            loss = self.lossfn(self.model(u,y),l)

            loss.backward()
            self.optimizer.step()
            loss_history.append(loss.item())


        return loss_history

    def predict(self,u,y):
        self.model.eval()
        return self.model(u,y)




