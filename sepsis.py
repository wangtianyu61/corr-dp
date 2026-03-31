"""# New Section"""

import numpy as np
import pandas as pd
import os
path = 'src/datasets/sepsis'


df1 = pd.read_csv(path + 'primary_cohort.csv')
df2 = pd.read_csv(path + 'validation_cohort.csv')

sepsis_data = pd.concat([df1, df2])
print(sepsis_data.shape)
sepsis_data.rename(columns={"sex_0male_1female": "gender", "hospital_outcome_1alive_0dead": "hospital_outcome"}, inplace=True)
sepsis_data = sepsis_data.sample(frac=1, random_state=10)


# standardization, one-hot, and oversampling
sepsis_data_X = sepsis_data.iloc[:, 0:3]
sepsis_data_Y = sepsis_data['hospital_outcome']
sepsis_data_X_categorical = ['gender']
sepsis_data_X = pd.get_dummies(sepsis_data_X, columns=sepsis_data_X_categorical)
sepsis_data_X.rename(columns={"gender_0": "gender_male", "gender_1": "gender_female"}, inplace=True)
sepsis_data_X = sepsis_data_X[['age_years','episode_number','gender_male']]

from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(sepsis_data_X, sepsis_data_Y, test_size = 0.2, random_state = 10)

from sklearn.preprocessing import StandardScaler

sc = StandardScaler()

# Fit the StandardScaler using the training (X_train) dataset
# Then, scale both X_train & X_test
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

X_train = pd.DataFrame(X_train, columns = ['age_years','episode_number','gender_male'])
X_test = pd.DataFrame(X_test, columns = ['age_years','episode_number','gender_male'])

from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN
from imblearn.under_sampling import EditedNearestNeighbours

smote_enn = SMOTEENN(enn=EditedNearestNeighbours(), smote = SMOTE(sampling_strategy='auto', random_state=10), random_state=10)

X_train_modified, Y_train_modified = smote_enn.fit_resample(X_train, Y_train)

X_train_modified, __, Y_train_modified, __ = train_test_split(X_train_modified, Y_train_modified, train_size = 10000, random_state = 0)

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

class MyModel(nn.Module):
    def __init__(self, input_dim):
        super(MyModel, self).__init__()
        self.hidden1 = nn.Linear(input_dim, 5)
        self.activation1 = nn.Softplus()
        # self.hidden2 = nn.Linear(24, 24)
        # self.activation2 = nn.ReLU()
        self.output_layer = nn.Linear(5, 1)
        self.output_activation = nn.Sigmoid()

    def forward(self, x):
        x = self.activation1(self.hidden1(x))
        # x = self.activation2(self.hidden2(x))
        x = self.output_activation(self.output_layer(x))
        return x




# Parameters for Differential Privacy
import math
delta = 0.0001

loop_num = 50

epsilon_list = [0.01, 0.02, 0.03, 0.04]
#[0.02, 0.04, 0.08, 0.16]
model_perform_loss, model_perform_acc = {}, {}
privacy_model_list = ['standard', 'corr', 'semi']

for epsilon in epsilon_list:
  model_perform_loss[epsilon] = {}
  model_perform_acc[epsilon] = {}


  #X_train_modified, __, Y_train_modified, __ = train_test_split(X_train_modified, Y_train_modified, train_size = 10000, random_state = i)

  for model_name in privacy_model_list:
    model_perform_loss[epsilon][model_name] = []
    model_perform_acc[epsilon][model_name] = []

  for k in range(loop_num):
    X_train_modified, Y_train_modified = smote_enn.fit_resample(X_train, Y_train)
    X_train_modified, __, Y_train_modified, __ = train_test_split(X_train_modified, Y_train_modified, train_size = 10000, random_state = 0)

    noise_multiplier = 1 * math.sqrt(math.log(1 / delta)) / epsilon # Scale of the Gaussian noise
    clipping_norm = 5.0     # Gradient clipping threshold
    batch_size = 1024         # Batch size

    for model_choice in privacy_model_list:
      # if model_choice == 'partial':
      #   X_tensor = torch.tensor(np.array(X_train_modified)[:,0:2], dtype = torch.float32)
      #   model = MyModel(2)

      # else:
      X_tensor = torch.tensor(X_train_modified.values, dtype = torch.float32)
      model = MyModel(3)
      # Define the model, optimizer, and loss
      criterion = nn.BCELoss()  # Binary cross-entropy loss
      optimizer = optim.SGD(model.parameters(), lr=0.005)

      Y_tensor = torch.tensor(Y_train_modified.values, dtype = torch.float32)
      dataset = TensorDataset(X_tensor, Y_tensor)
      train_loader = DataLoader(dataset, batch_size = batch_size, shuffle = True)

      epochs = 201
      for epoch in range(epochs):
          model.train()
          epoch_loss = 0.0
          correct = 0
          total = 0

          for batch_idx, (inputs, labels) in enumerate(train_loader):
              optimizer.zero_grad()
              outputs = model(inputs).squeeze()  # Model outputs probabilities
              loss = criterion(outputs, labels)
              loss.backward()
              optimizer.step()
              epoch_loss += loss.item()

              # Accuracy calculation
              predicted = (outputs >= 0.5).float()  # Threshold at 0.5
              correct += (predicted == labels).sum().item()
              total += labels.size(0)

              if model_choice == 'standard':
                for param in model.parameters():
                    if param.grad is not None:
                        # Clip gradients to a maximum norm
                        grad_norm = param.grad.data.norm(2)  # Compute L2 norm
                        if grad_norm > clipping_norm:
                            param.grad.data = param.grad.data * (clipping_norm / grad_norm)

                        # Add Gaussian noise to the gradient
                        noise = torch.normal(
                            mean=0,
                            std=noise_multiplier * clipping_norm,
                            size=param.grad.data.size(),
                            device=param.grad.data.device
                        )
                        param.grad.data += noise
              elif model_choice in ['corr', 'semi']:
                for param in model.parameters():
                  if param.grad is not None:
                      # Clip gradients to a maximum norm
                      grad_norm = param.grad.data.norm(2)  # Compute L2 norm
                      if grad_norm > clipping_norm:
                          param.grad.data = param.grad.data * (clipping_norm / grad_norm)

                if model_choice == 'corr':
                  multiple_scale = 0.3
                else:
                  multiple_scale = 0.0001
                for i, param in enumerate(model.parameters()):
                  if i == 0:
                    noise1 = torch.normal(
                                        mean=0,
                                        std=multiple_scale * noise_multiplier * clipping_norm,
                                        size=param.grad.data[:,0:2].size(),
                                        device=param.grad.data.device
                                        )
                    param.grad.data[:,0:2] += noise1
                    noise2 = torch.normal(
                                        mean=0,
                                        std=1 * noise_multiplier * clipping_norm,
                                        size=param.grad.data[:,2].size(),
                                        device=param.grad.data.device
                                        )
                    param.grad.data[:,2] += noise2
                  elif i == 1:
                    noise3 = torch.normal(
                                        mean=0,
                                        std=multiple_scale * noise_multiplier * clipping_norm,
                                        size=param.grad.data.size(),
                                        device=param.grad.data.device
                                        )
                    param.grad.data += noise3
                  else:
                    noise4 = torch.normal(
                                        mean=0,
                                        std=1 * noise_multiplier * clipping_norm,
                                        size=param.grad.data.size(),
                                        device=param.grad.data.device
                                        )
                    param.grad.data += noise4




          # Compute epoch accuracy
          train_accuracy = correct / total

          # Print loss and accuracy
          if epoch % 50 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}, Accuracy: {train_accuracy * 100:.2f}%")

      model_perform_loss[epsilon][model_choice].append(epoch_loss)
      model_perform_acc[epsilon][model_choice].append(train_accuracy)
      print('====')
    print('-----')


  with open(f'drive/MyDrive/Sepsis/sepsis_loss_{epsilon}.npy', 'wb') as f:
    np.save(f, model_perform_loss[epsilon])
  with open(f'drive/MyDrive/Sepsis/sepsis_acc_{epsilon}.npy', 'wb') as f:
    np.save(f, model_perform_acc[epsilon])