import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from GeoFlow.DefinedDatasets import Dataset1Dsmall
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

#%%
dataset = Dataset1Dsmall(trainsize=10, testsize=4, validatesize=4,
                         toinputs={"shotgather": "shotgather"},
                         tooutputs={"shotgather": "shotgather"})

#%%
dataset.generate_dataset(nproc=2)

#%%
class PytorchDataset(Dataset):

    def __init__(self, geodataset, phase='train', device="cuda"):
        self.geodataset = geodataset
        self.phase = phase
        self.device = device
        if not geodataset.files[phase]:
            geodataset._getfilelist(phase=phase)
            if not geodataset.files[phase]:
                raise FileNotFoundError("No files found for phase %s" % phase)

    def __len__(self):
        return len(self.geodataset.files[self.phase])

    def __getitem__(self, idx):
        filename = self.geodataset.files[self.phase][idx]
        inputs, labels, weights, filename = self.geodataset.get_example(filename)
        for key in inputs.keys():
            inputs[key] = torch.from_numpy(inputs[key]).to(self.device)
            inputs[key]= torch.permute(inputs[key],(2,3,0,1))
            inputs[key]= F.interpolate(inputs[key], size=(256,128), mode='bilinear', align_corners=False) # shape (1 , 1 , 256 , 128)
        for key in labels.keys():
            labels[key] = torch.from_numpy(labels[key]).to(self.device)
            labels[key]=inputs[key]
        for key in weights.keys():
            if weights[key] is not None:
                weights[key] = torch.from_numpy(weights[key]).to(self.device)

        return inputs, labels, weights, filename

train_dataset = PytorchDataset(dataset, "train")
validate_dataset = PytorchDataset(dataset, "validate")
test_dataset = PytorchDataset(dataset, "test")


#%%
device = ("cuda" if torch.cuda.is_available() else "cpu")
print('device:',device)

#%%
print('example input:',train_dataset[0][0]["shotgather"].shape)
print('example output:',train_dataset[0][1]["shotgather"].shape)

#%%
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.encoder = self.build_encoder()
        self.decoder = self.build_decoder()

    def build_encoder(self):
        layers = []
        in_channels = 1
        for filters in [16, 32, 64, 128, 256, 512]:
            layers.append(nn.Conv2d(in_channels=in_channels,
                                    out_channels=filters,
                                    kernel_size=3,
                                    stride=2,
                                    padding=1))
            layers.append(nn.BatchNorm2d(filters))
            layers.append(nn.LeakyReLU(negative_slope=0.2, inplace=True))
            in_channels = filters
        return nn.Sequential(*layers)

    def build_decoder(self):
        layers = []
        in_channels = 512
        for filters in [256, 128, 64, 32, 16]:
            layers.append(nn.ConvTranspose2d(in_channels=in_channels,
                                             out_channels=filters,
                                             kernel_size=3,
                                             stride=2,
                                             padding=1,
                                             output_padding=1))
            layers.append(nn.BatchNorm2d(filters))
            layers.append(nn.LeakyReLU(negative_slope=0.2, inplace=True))
            in_channels = filters
        layers.append(nn.ConvTranspose2d(in_channels=in_channels,
                                         out_channels=1,
                                         kernel_size=3,
                                         stride=2,
                                         padding=1,
                                         output_padding=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        encoded = self.encoder(x["shotgather"])
        decoded = self.decoder(encoded)
        return {"shotgather": decoded}

# Example
model = SimpleModel()
print(model)
model.to(device)

#%%
example = next(iter(train_dataset))
print('example: ',example[0]['shotgather'].shape)
output = model(example[0])
print('example output',output['shotgather'].shape)


fig, axs = plt.subplots(1, 2, figsize=(10, 6))
axs[0].imshow(torch.squeeze(torch.squeeze(example[0]["shotgather"])).cpu(), cmap="gray", aspect="auto")
axs[0].set_title("Input")
axs[1].imshow(torch.squeeze(torch.squeeze(output["shotgather"])).detach().cpu(), cmap="gray", aspect="auto")
axs[1].set_title("Output")
# Remove axis
for ax in axs.flatten():
    ax.axis('off')
plt.tight_layout()
plt.show()

#%%
# Optimizer
optimizer = optim.Adam(model.parameters())

# def MSE
loss_fn = nn.MSELoss()

# Training loop
epochs = 100
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels, _, _ in train_dataset:

        optimizer.zero_grad()  # Réinitialiser les gradients

        # Forward pass
        outputs = model(inputs)
        #print(outputs["shotgather"].shape)

        # Calcul de la perte
        loss = loss_fn(outputs["shotgather"], labels["shotgather"])

        # Backward pass et mise à jour des poids
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # Affichage de la perte moyenne de l'époque
    print(f"Epoch [{epoch + 1}/{epochs}], Loss: {running_loss / len(train_dataset)}")

#%%
model.eval()
#%%
example = next(iter(test_dataset))
output = model(example[0])

fig, axs = plt.subplots(1, 2, figsize=(10, 6))
axs[0].imshow(torch.squeeze(torch.squeeze(example[0]["shotgather"])).cpu(), cmap="gray", aspect="auto")
axs[0].set_title("Input")
axs[1].imshow(torch.squeeze(torch.squeeze(output["shotgather"])).detach().cpu(), cmap="gray", aspect="auto")
axs[1].set_title("Output")

# Remove axis
for ax in axs.flatten():
    ax.axis('off')
plt.tight_layout()
plt.show()