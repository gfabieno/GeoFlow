from GeoFlow import GeoDataset
from GeoFlow.EarthModels import SimpleElastic
from GeoFlow.Physics import SeismicAcquisition, SeismicGenerator
from GeoFlow.GraphIO import Reftime, Vrms, Vint, Vdepth, ShotGather

class DefaultDataset(GeoDataset):
    def set_dataset(self):
        model = SimpleElastic()
        model.texture_xrange = 3
        model.texture_zrange = 1.95 * model.NZ / 2

        acquire = SeismicAcquisition(dh=model.dh, nx=model.NX, nz=model.NZ)
        physic = SeismicGenerator(acquire=acquire)
        graphios = {ShotGather.name: ShotGather(model=model, acquire=acquire),
                    Reftime.name: Reftime(model=model, acquire=acquire),
                    Vrms.name: Vrms(model=model, acquire=acquire),
                    Vint.name: Vint(model=model, acquire=acquire),
                    Vdepth.name: Vdepth(model=model, acquire=acquire)}

        return model, physic, graphios