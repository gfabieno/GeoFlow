# -*- coding: utf-8 -*-

from GeoFlow.GeoDataset import GeoDataset

class Dataset1Dsmall(GeoDataset):
    def set_dataset(self):
        model, acquire, graphios = super().set_dataset()
        for name in graphios:
            graphios[name].train_on_shots = True
        return model, acquire, graphios


if __name__ == "__main__":
    dataset = Dataset1Dsmall()
    dataset.model.animated_dataset()
