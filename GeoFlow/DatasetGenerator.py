"""
Produce a dataset on multiple GPUs.

Used by the `GeoFlow.GeoDataset.GeoDataset` class.
"""

import os
from multiprocessing import Process, Queue, get_context
from multiprocessing.context import SpawnProcess
import queue
from typing import Dict

import numpy as np
import h5py as h5
from filelock import FileLock, Timeout
from tensorflow.config import list_physical_devices

from GeoFlow.EarthModel import EarthModel
from GeoFlow.SeismicGenerator import (make_seismic_generator, Acquisition,
                                      SEISMIC_ERRORS)
from GeoFlow.GraphIO import GraphOutput, GraphInput


class DatasetGenerator:
    """
    Generate a complete dataset.
    """

    def __init__(self, model: EarthModel, acquire: Acquisition,
                 outputs: Dict[str, GraphOutput],
                 inputs: Dict[str, GraphInput],
                 gpu: int = 0, workdir: str = None):
        """
        Generate a dataset as implied by the arguments.

        :param model: A `EarthModel` that can create the earth
                      properties.
        :param acquire: An Acquisition object controlling the data creation.
        :param outputs: A dict of GraphOutput that generate the labels of the
                        network from the generated data and earth properties.
        :param inputs: A dict of GraphInput that generate the inputs of the
                       netowrk from the generated data.
        :param gpu:    The GPU id to use for generating the data.
        """
        self.model = model
        self.outputs = outputs
        self.inputs = inputs
        self.acquire = acquire
        if workdir is None:
            workdir = f"workdir{gpu}"
        self.seismic = make_seismic_generator(acquire, model, gpu=gpu,
                                              workdir=workdir)

    def new_example(self, seed):
        """
        Generate one example

        :param seed: Seed of the model to generate.
        """
        props, _, _ = self.model.generate_model(seed=seed)
        data = self.seismic.compute_data(props)
        inputs = {key: self.inputs[key].generate(data) for key in self.inputs}
        labels = {}
        weights = {}
        for name in self.outputs:
            label, weight = self.outputs[name].generate(data, props)
            labels[name] = label
            weights[name] = weight

        return inputs, labels, weights

    def read(self, filename: str, toinputs: list = None, tooutputs: list = None):
        """
        Read one example from hdf5 file.

        :param filename: Name of the file.
        :param toinputs: List of inputs to read.
        :param tooutputs: List of outputs to read.

        :returns:
            inputs: A dictionary of inputs' name-data pairs.
            labels: A dictionary of labels' name-values pairs.
            weights: A dictionary of weights' name-values pairs.
        """
        with h5.File(filename, "r") as file:
            if toinputs is None:
                toinputs = self.inputs
            if tooutputs is None:
                tooutputs = self.outputs
            inputs = {key: file[key][:] for key in toinputs}
            labels = {key: file[key][:] for key in tooutputs}
            weights = {key: file[key+"_w"][:] for key in tooutputs}
        return inputs, labels, weights

    def read_predictions(self, filename: str, load_dir: str, tooutputs: list = None):
        """
        Read one example's predictions from hdf5 file.

        :param filename: Name of the file.
        :param load_dir: The name of the subdirectory within the dataset test
                         directory to restore the predictions from. Defaults to
                         the name of the network class. This should typically
                         be the network's name.
        :param tooutputs: List of outputs to read predictions

        :returns:
            preds: A dictionary of predictions' name-values pairs.
        """
        directory, filename = os.path.split(filename)
        filename = os.path.join(directory, load_dir, filename)
        with h5.File(filename, "r") as file:
            if tooutputs is None:
                tooutputs = self.outputs
            preds = {key: file[key][:] for key in tooutputs}
        return preds

    def write(self, exampleid, savedir, inputs, labels, weights,
              filename=None):
        """
        Write one example in hdf5 format.

        :param exampleid: The example ID number.
        :param savedir The directory in which to save the example.
        :param inputs: A dictionary of graph inputs' name-values pairs.
        :param labels: A dictionary of graph labels' name-values pairs.
        :param weights:  A dictionary of graph weights' name-values pairs.
        :param filename: If provided, save the example in filename.
        """
        if filename is None:
            filename = os.path.join(savedir, "example_%d" % exampleid)
        else:
            filename = os.path.join(savedir, filename)

        with h5.File(filename, "w") as file:
            for name in inputs:
                file[name] = inputs[name]
            for name in labels:
                file[name] = labels[name]
            for name in weights:
                file[name+"_w"] = weights[name]

    def write_predictions(self, exampleid, savedir, preds, filename=None):
        """
        :param exampleid: The example ID number.
        :param savedir The directory in which to save the example.
        :param inputs: A dictionary of graph inputs' name-values pairs.
        :param labels: A dictionary of graph labels' name-values pairs.
        :param weights:  A dictionary of graph weights' name-values pairs.
        :param filename: If provided, save the example in filename.
        """
        if filename is None:
            filename = os.path.join(savedir, "example_%d" % exampleid)
        else:
            filename = os.path.join(savedir, filename)

        with h5.File(filename, "w") as file:
            for name in preds:
                if name in file.keys():
                    del file[name]
                file[name] = preds[name]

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
        :param gpus: List of GPU IDs for data creation. An ID is an index in
                     the list of GPUs visible to this process
                     (`CUDA_VISIBLE_DEVICES`). Defaults to all visible GPUs.

        """
        try:
            os.makedirs(savepath)
        except FileExistsError:
            pass
        torch_backend = getattr(self.acquire, "backend", "legacy") == "torch"
        if gpus is None:
            gpus = list(range(len(visible_gpus())))
        if len(gpus) == 0:
            raise RuntimeError("No GPU is visible: the dataset cannot be "
                               "generated (check CUDA_VISIBLE_DEVICES).")
        if workdirs is None:
            workdirs = [f"workdir{gpu}" for gpu in gpus]

        if torch_backend:
            # This process may have initialized CUDA already, and a process
            # forked after that cannot use CUDA: start new processes instead.
            exampleids = get_context("spawn").Queue()
        else:
            exampleids = Queue()
        for el in np.arange(seed0, seed0 + nexamples):
            exampleids.put(el)
        generators = []
        for i, workdir in zip(gpus, workdirs):
            sg = self.__class__(model=self.model,
                                acquire=self.acquire,
                                inputs=self.inputs,
                                outputs=self.outputs,
                                gpu=i,
                                workdir=workdir)
            if torch_backend:
                thisgen = SpawnDatasetProcess(savepath, sg, exampleids, gpu=i)
            else:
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
        self.backend = getattr(data_generator.acquire, "backend", "legacy")
        if not os.path.isdir(savepath):
            os.mkdir(savepath)

    def run(self):
        """
        Start the process to generate data.
        """
        errors = SEISMIC_ERRORS[self.backend]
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
                        example = self.data_generator.new_example(seed)
                        data, labels, weights = example
                        self.data_generator.write(seed, self.savepath, data,
                                                  labels, weights,
                                                  filename=filename)
                except Timeout:
                    continue
                except (IndexError, *errors) as error:
                    print(f"WARNING: {error}")
                    os.remove(filepath + '.lock')
                    if self.backend == "torch" and torch_engine_dead():
                        # A GPU fault left CUDA unusable in this process:
                        # stop, and leave the other seeds to other processes.
                        raise
                else:
                    os.remove(filepath + '.lock')


class SpawnDatasetProcess(DatasetProcess):
    """
    A `DatasetProcess` started with `spawn` instead of `fork`.

    Used by the torch backend: CUDA cannot be used in a process forked after
    CUDA was initialized. The script that generates the dataset must then
    protect its main code with `if __name__ == "__main__":`.
    """

    _start_method = "spawn"

    def __init__(self, savepath: str, data_generator: DatasetGenerator,
                 seeds: Queue, gpu: int = 0):
        """
        :param gpu: Index of the GPU of this process among the GPUs visible
                    to the parent process.
        """
        super().__init__(savepath, data_generator, seeds)
        self.gpu = gpu
        # Read in the parent: the child must not see its own, changed value.
        self.parent_gpus = visible_gpus()

    @staticmethod
    def _Popen(process_obj):
        return SpawnProcess._Popen(process_obj)

    def start(self):
        """
        Start the process so that it sees only its GPU.

        SeisCL.torch runs on the first visible GPU. The variable is set in
        the environment the new process starts with, so it holds even if
        CUDA is initialized while the process imports modules (setting it in
        `run` would then be too late). CUDA_DEVICE_ORDER, if any, is
        inherited from the parent, so the numbering is the same.
        """
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = self.parent_gpus[self.gpu]
        try:
            super().start()
        finally:
            if previous is None:
                del os.environ["CUDA_VISIBLE_DEVICES"]
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous


def torch_engine_dead():
    """
    Tell whether a GPU fault made SeisCL.torch unusable in this process.

    :return: True if the engine reports why it cannot be used any more.
    """
    from SeisCL.torch import _C
    return bool(_C.engine_dead_reason())


def visible_gpus():
    """
    List the GPUs visible to this process, as `CUDA_VISIBLE_DEVICES` entries.

    `gpu run` sets `CUDA_VISIBLE_DEVICES` to the leased GPUs (e.g. `"2,3"`):
    GPU index 1 of GeoFlow is then physical GPU 3. Without this variable,
    the GPUs are counted by torch or, if torch is not installed, by
    TensorFlow (a CPU-only TensorFlow sees no GPU).

    :return: A list of strings, one per visible GPU.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return [gpu.strip() for gpu in visible.split(",") if gpu.strip()]
    try:
        import torch
        count = torch.cuda.device_count()
    except ImportError:
        count = len(list_physical_devices('GPU'))
    return [str(gpu) for gpu in range(count)]
