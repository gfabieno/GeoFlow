import torch
from torch.utils.data import Dataset

class PytorchDataset(Dataset):

    def __init__(self, geodataset, phase):
        self.geodataset = geodataset
        self.phase = phase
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
            inputs[key] = torch.from_numpy(inputs[key]).cuda()
        for key in labels.keys():
            labels[key] = torch.from_numpy(labels[key]).cuda()
        for key in weights.keys():
            weights[key] = torch.from_numpy(weights[key]).cuda()
        return inputs, labels, weights, filename
