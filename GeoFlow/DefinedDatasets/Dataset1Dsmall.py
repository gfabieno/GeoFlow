# -*- coding: utf-8 -*-


from .DefeaultDataset import DefaultDataset
class Dataset1Dsmall(DefaultDataset):
    def set_dataset(self):
        model, physic, graphios = super().set_dataset()
        for name in graphios:
            graphios[name].train_on_shots = True
        return model, physic, graphios


if __name__ == "__main__":
    dataset = Dataset1Dsmall()
    dataset.model.animated_dataset()
