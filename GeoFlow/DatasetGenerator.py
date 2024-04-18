"""
Produce a dataset on multiple GPUs.

Used by the `GeoFlow.GeoDataset.GeoDataset` class.
"""

import os
from multiprocessing import Process, Queue
import queue
from typing import Dict, List

import numpy as np
import h5py as h5
from filelock import FileLock, Timeout
from tensorflow.config import list_physical_devices
from SeisCL.SeisCL import SeisCLError

from GeoFlow.EarthModel import EarthModel
from GeoFlow.SeismicGenerator import SeismicGenerator, Acquisition
from GeoFlow.GraphIO import GraphIO


class DatasetGenerator:
    """
    Generate a complete dataset.
    """

    def __init__(self, model: EarthModel, acquire: Acquisition,
                 graphios: Dict[str, GraphIO], gpu: int = 0,
                 workdir: str = None):
        """
        Generate a dataset as implied by the arguments.

        :param model: A `EarthModel` that can create the earth
                      properties.
        :param acquire: An Acquisition object controlling the data creation.
        :param graphios: A dict of GraphIO that generate the inputs and labels
                        of the network from the generated data and earth
                        properties.
        :param gpu:    The GPU id to use for generating the data.
        """
        self.model = model
        self.graphios = graphios
        self.acquire = acquire
        if workdir is None:
            workdir = f"workdir{gpu}"
        self.seismic = SeismicGenerator(acquire, model, gpu=gpu,
                                        workdir=workdir)

    def new_example(self, seed):
        """
        Generate one example

        :param seed: Seed of the model to generate.
        """
        props, _, _ = self.model.generate_model(seed=seed)
        data = self.seismic.compute_data(props)

        features = {}
        weights = {}
        for name in self.graphios:
            label, weight = self.graphios[name].generate(data, props)
            features[name] = label
            weights[name] = weight

        return features, weights

    def read(self, filename: str, toread: list = None):
        """
        Read one example from hdf5 file.

        :param filename: Name of the file.
        :param toread: List of features to read.

        :returns:
            features: A dictionary of toread' name-data pairs.
            weights: A dictionary of weights' name-values pairs.
        """
        with h5.File(filename, "r") as file:
            if toread is None:
                toread =  list(self.graphios.keys())
            weights = {}
            features = {}
            for key in toread:
                features[key] = file[key][:]
                if key+"_w" in file.keys():
                    weights[key] = file[key+"_w"][:]
                else:
                    weights[key] = None

        return features, weights

    def read_predictions(self, filename: str, load_dir: str, tooutputs: list = None):
        """
        Read one example's predictions from hdf5 file.

        :param filename: Name of the file.
        :param load_dir: The name of the subdirectory within the dataset test
                         directory to restore the predictions from. Defaults to
                         the name of the network class. This should typically
                         be the network's name.
        :param tooutputs: List of graphios to read predictions

        :returns:
            preds: A dictionary of predictions' name-values pairs.
        """
        directory, filename = os.path.split(filename)
        filename = os.path.join(directory, load_dir, filename)
        preds = {}
        with h5.File(filename, "r") as file:
            if tooutputs is None:
                tooutputs = self.graphios
            for key in tooutputs:
                name = key + "_pred"
                if name in file.keys() and file[name].size > 1:
                    preds[key] = file[key + "_pred"][:]
        return preds

    def write(self, exampleid, savedir, features, weights, filename=None):
        """
        Write one example in hdf5 format.

        :param exampleid: The example ID number.
        :param savedir The directory in which to save the example.
        :param features: A dictionary of graph inputs-outputs' name-values pairs.
        :param weights:  A dictionary of graph weights' name-values pairs.
        :param filename: If provided, save the example in filename.
        """
        if filename is None:
            filename = os.path.join(savedir, "example_%d" % exampleid)
        else:
            filename = os.path.join(savedir, filename)

        with h5.File(filename, "w") as file:
            for name in features:
                file[name] = features[name]
            for name in weights:
                if weights[name] is not None:
                    file[name+"_w"] = weights[name]

    def write_predictions(self, exampleid, savedir, preds, filename=None):
        """
        :param exampleid: The example ID number.
        :param savedir The directory in which to save the example.
        :param preds: A dictionary of graph outputs' name-values pairs.
        :param filename: If provided, save the example in filename.
        """
        if filename is None:
            filename = os.path.join(savedir, "example_%d" % exampleid)
        else:
            filename = os.path.join(savedir, filename)

        with h5.File(filename, "w") as file:
            for name in preds:
                sname = name + "_pred"
                if sname in file.keys():
                    del file[sname]
                file[sname] = preds[sname]

    def generate_dataset(self,
                         savepath: str,
                         nexamples: int,
                         seed0: int = None,
                         gpus: list = None,
                         workdirs: list = None):
        """
        Create a dataset on multiple GPUs.

        :param savepath: Root path of the dataset.
        :param nexamples: Quantity of examples to generate.
        :param seed0: First seed of the first example in the dataset. Seeds are
                      incremented by 1 at each example.
        :param gpus: List of GPU IDs for data creation. Defaults to all GPUs.

        """
        try:
            os.makedirs(savepath)
        except FileExistsError:
            pass
        if gpus is None:
            #TODO do not rely on tensorflow to list gpu
            gpus = [device.name for device in list_physical_devices('GPU')]
            gpus = [int(gpu.split(':')[-1]) for gpu in gpus]
        if workdirs is None:
            workdirs = [f"workdir{gpu}" for gpu in gpus]

        exampleids = Queue()
        for el in np.arange(seed0, seed0 + nexamples):
            exampleids.put(el)
        generators = []
        for i, workdir in zip(gpus, workdirs):
            sg = self.__class__(model=self.model,
                                acquire=self.acquire,
                                graphios=self.graphios,
                                gpu=i,
                                workdir=workdir)
            thisgen = DatasetProcess(savepath, sg, exampleids)
            thisgen.start()
            generators.append(thisgen)
        for gen in generators:
            gen.join()


class DatasetProcess(Process):
    """
    Create a new process to generate seismic data.
    """

    def __init__(self,
                 savepath: str,
                 data_generator: DatasetGenerator,
                 seeds: Queue):
        """
        Initialize a `DatasetGenerator` object.

        :param savepath: Path at which to create the dataset.
        :param data_generator: A `DatasetGenerator` object to create examples.
        :param seeds: A `Queue` containing the seeds of models to generate.
        """
        super().__init__()

        self.savepath = savepath
        self.data_generator = data_generator
        self.seeds = seeds
        if not os.path.isdir(savepath):
            os.mkdir(savepath)

    def run(self):
        """
        Start the process to generate data.
        """
        while not self.seeds.empty():
            try:
                seed = self.seeds.get(timeout=1)
            except queue.Full:
                break
            except queue.Empty:
                break
            filename = f"example_{seed}"
            filepath = os.path.join(self.savepath, filename)
            if not os.path.isfile(filepath):
                try:
                    with FileLock(filepath + '.lock', timeout=0):
                        feats, weights = self.data_generator.new_example(seed)
                        self.data_generator.write(seed, self.savepath, feats,
                                                  weights, filename=filename)
                except Timeout:
                    continue
                except (IndexError, ValueError, SeisCLError) as error:
                    print(f"WARNING: {error}")
                    os.remove(filepath + '.lock')
                else:
                    os.remove(filepath + '.lock')
