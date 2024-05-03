# -*- coding: utf-8 -*-
"""Define parameters for different Datasets"""

from GeoFlow import GeoDataset
from GeoFlow.EarthModels import MarineElastic
from GeoFlow.Physics.SeismicGenerator import SeismicAcquisition
from GeoFlow.GraphIO import (Reftime, Vrms, Vint, Vdepth, ShotGather)


class Dataset2Dtest(GeoDataset):
    def __init__(self, noise=False):
        super().__init__()
        if noise:
            self.graphios[ShotGather.name].random_static = True
            self.graphios[ShotGather.name].random_static_max = 1
            self.graphios[ShotGather.name].random_noise = True
            self.graphios[ShotGather.name].random_noise_max = 0.02

    def set_dataset(self):
        self.trainsize = 10
        self.validatesize = 0
        self.testsize = 0

        model = MarineElastic()
        model.NX = 500
        model.NZ = 300
        model.dh = dh = 10
        model.water_dmin = 300
        model.water_dmax = 500
        model.layer_num_min = 48
        model.layer_dh_min = 20
        model.layer_dh_max = 50
        model.water_vmin = 1430
        model.water_vmax = 1560
        model.vp_min = 1300.0
        model.vp_max = 4000.0
        model.max_deform_freq = 0.06
        model.min_deform_freq = 0.0001
        model.amp_max = 8
        model.max_deform_nfreq = 40
        model.prob_deform_change = 0.7
        model.dip_max = 10
        model.ddip_max = 4

        acquire = SeismicAcquisition(model=model)
        acquire.dt = 0.0008
        acquire.NT = 2560
        acquire.resampling = 10
        acquire.dg = 6
        acquire.ds = 12
        acquire.gmin = acquire.nab + 4 * acquire.dg
        acquire.gmax = model.NX - acquire.gmin - acquire.nab
        acquire.peak_freq = 26
        acquire.df = 5
        acquire.wavefuns = [0, 1]
        acquire.source_depth = (acquire.nab + 4) * dh
        acquire.receiver_depth = (acquire.nab + 4) * dh
        acquire.tdelay = 2.0 / (acquire.peak_freq - acquire.df)
        acquire.singleshot = False

        graphios = {ShotGather.name: ShotGather(model=model, acquire=acquire),
                    Reftime.name: Reftime(model=model, acquire=acquire),
                    Vrms.name: Vrms(model=model, acquire=acquire),
                    Vint.name: Vint(model=model, acquire=acquire),
                    Vdepth.name: Vdepth(model=model, acquire=acquire)}
        for name in graphios:
            graphios[name].train_on_shots = True
            graphios[name].identify_direct = False

        return model, acquire, graphios


if __name__ == "__main__":
    dataset = Dataset2Dtest()
    dataset.model.animated_dataset()
