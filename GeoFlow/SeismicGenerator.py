# -*- coding: utf-8 -*-
"""
Generate the labels (seismic data) using SeisCL.

Two backends compute the same data:

- `"legacy"` (default): the `SeisCL` class writes HDF5 files in a working
  directory and runs the `SeisCL_MPI` program (CUDA or OpenCL).
- `"torch"`: the `SeisCL.torch` binding runs the CUDA engine in memory, with
  no files and no subprocess, and keeps the compiled engine between calls.

Select the backend with `Acquisition.backend`.
"""

import inspect
import os
import shutil

import numpy as np
from matplotlib import pyplot as plt

from SeisCL.SeisCL import SeisCL, SeisCLError
from GeoFlow.SeismicUtilities import random_wavelet_generator
from GeoFlow.EarthModel import EarthModel

BACKENDS = ("legacy", "torch")

# Errors that skip one example during dataset generation, for each backend.
# `SeisCL.torch` raises `ValueError` and `RuntimeError` (pybind11).
SEISMIC_ERRORS = {"legacy": (ValueError, SeisCLError),
                  "torch": (ValueError, RuntimeError)}

# Numerical settings of the `SeisCL` class that `SeismicGenerator` does not
# set itself. The `Config` of `SeisCL.torch` has other defaults for some of
# them (MAXRELERROR 0 instead of 1, abpc 4 instead of 6), so the torch backend
# copies the class defaults to compute the same data as the legacy backend.
CLASS_DEFAULTS = ["FDORDER", "MAXRELERROR", "FP16", "VPPML", "FPML", "NPOWER",
                  "K_MAX_CPML", "abpc"]


class Acquisition:
    """
    Define all model parameters needed to model seismic data.
    """

    def __init__(self, model: EarthModel):
        self.model = model
        # Whether free surface is turned on the top face.
        self.fs = False
        # Number of padding cells of absorbing boundary.
        self.Npad = 16
        # Number of times steps.
        self.NT = 2048
        # Time sampling for seismogram (in seconds).
        self.dt = 0.0009
        # Peak frequency of input wavelet (in Hertz).
        self.peak_freq = 10.0
        # Source wave function selection.
        self.wavefuns = [1]
        # Frequency of source peak_freq +- random(df).
        self.df = 2
        # Delay of the source.
        self.tdelay = 2.0 / (self.peak_freq - self.df)
        # Resampling of the shots time axis.
        self.resampling = 10
        # Depth of sources (m).
        self.source_depth = (self.Npad + 2) * model.dh
        # Depth of receivers (m).
        self.receiver_depth = (self.Npad + 2) * model.dh
        # Receiver interval in grid points.
        self.dg = 2
        # Source interval (in 2D).
        self.ds = 2
        # Minimum position of receivers (-1 = minimum of grid).
        self.gmin = None
        # Maximum position of receivers (-1 = maximum of grid).
        self.gmax = None
        self.minoffset = 0
        # Integer used by SeisCL for pressure source (100) or force in z (2).
        self.sourcetype = 100
        # Integer used by SeisCL indicating which type of recording. Either
        # 2) pressure or 1) velocities.
        self.rectype = 2
        # Absorbing boundary type:
        # 1) CPML or 2) absorbing layer of Cerjan.
        self.abs_type = 1

        self.singleshot = True
        # Whether to fill the surface with geophones or to use inline spread.
        # Either `'full'` or `'inline'`.
        self.configuration = 'full'
        # Number of attenuation mechanism (L=0 elastic)
        self.L = 0
        # Frequencies of the attenuation mechanism
        self.FL = np.array(15)
        # Modeling backend: `"legacy"` (SeisCL class, files and subprocess)
        # or `"torch"` (SeisCL.torch binding, in memory, CUDA only).
        self.backend = "legacy"

    def set_rec_src(self):
        """
        Provide the sources' and receivers' positions for SeisCL.

        Override to change which data is modelled if needed.

        :return:
            src_pos: Source array.
            rec_pos: Receiver array.
        """
        assert self.configuration in ['inline', 'full']

        if self.singleshot:
            # Add just one source in the middle
            middle = self.model.NX / 2 * self.model.dh
            sx = np.array([middle])
        elif self.configuration == 'inline':
            # Compute several sources
            start_idx = self.Npad + 1
            if self.gmin is not None and self.gmin < 0:
                start_idx += -self.gmin
            end_idx = self.model.NX - self.Npad
            if self.gmax is not None and self.gmax > 0:
                end_idx += -self.gmax
            sx = np.arange(start_idx, end_idx, self.ds) * self.model.dh
        elif self.configuration == 'full':
            # Compute several sources
            start_idx = self.Npad + 1
            end_idx = self.model.NX - self.Npad
            sx = np.arange(start_idx, end_idx, self.ds) * self.model.dh
        sz = np.full_like(sx, self.source_depth)
        sid = np.arange(0, sx.shape[0])

        src_pos = np.stack([sx,
                            np.zeros_like(sx),
                            sz,
                            sid,
                            np.full_like(sx, self.sourcetype)], axis=0)

        # Add receivers
        if self.gmin is not None:
            gmin = self.gmin
        else:
            if self.configuration == 'inline':
                gmin = -(self.model.NX-2*self.Npad) // 2
            elif self.configuration == 'full':
                gmin = self.Npad
        if self.gmax is not None:
            gmax = self.gmax
        else:
            if self.configuration == 'inline':
                gmax = (self.model.NX-2*self.Npad) // 2
            elif self.configuration == 'full':
                gmax = self.model.NX - self.Npad

        gx0 = np.arange(gmin, gmax, self.dg) * self.model.dh
        gsid = np.concatenate([np.full_like(gx0, s) for s in sid], axis=0)
        if self.configuration == 'inline':
            gx = np.concatenate([s + gx0 for s in sx], axis=0)
        elif self.configuration == 'full':
            gx = np.concatenate([gx0 for _ in sx], axis=0)
        gz = np.full_like(gx, self.receiver_depth)
        gid = np.arange(0, len(gx))

        rec_pos = np.stack([gx,
                            np.zeros_like(gx),
                            gz,
                            gsid,
                            gid,
                            np.full_like(gx, 2),
                            np.zeros_like(gx),
                            np.zeros_like(gx)], axis=0,)

        return src_pos, rec_pos

    def source_generator(self):
        return random_wavelet_generator(self.NT, self.dt, self.peak_freq,
                                        self.df, self.tdelay)

    def plot_acquisition_geometry(self):
        src_pos, rec_pos = self.set_rec_src()
        qty_srcs = src_pos.shape[1]
        src_x, _, _, src_id, _ = src_pos
        rec_x, _, _, rec_src_id, _, _, _, _ = rec_pos
        props, _, _ = self.model.generate_model()
        model = props['vp']
        x_max = self.model.NX * self.model.dh
        z_max = self.model.NZ * self.model.dh

        height_geometry = 12 * (qty_srcs+1) / 72
        fig, axs = plt.subplots(nrows=2, sharex=True,
                                figsize=(8, 8+height_geometry),
                                gridspec_kw={'height_ratios': [height_geometry,
                                                               8],
                                             'hspace': 0})

        axs[0].scatter(src_x, src_id, marker='x', s=8, label="Sources")
        axs[0].scatter(rec_x, rec_src_id, marker='v', s=8, label="Receivers")
        axs[0].set_axis_off()
        axs[0].set_xlim([0, x_max])
        axs[0].set_ylim([-.5, qty_srcs-.5])
        axs[0].legend()

        axs[1].imshow(model, origin='upper', extent=[0, x_max, z_max, 0],
                      aspect='auto')
        axs[1].set_ylabel("Depth (m)")
        axs[1].set_xlabel("Position (m)")

        plt.tight_layout()
        plt.show()


class LegacySeismicGenerator(SeisCL):
    """
    Generate seismic data with the SeisCL class (files and `SeisCL_MPI`).
    """

    def __init__(self, acquire: Acquisition, model: EarthModel,
                 workdir="workdir", gpu=0):
        """
        :param acquire: Parameters for data creation.
        :type acquire: Acquisition
        :param model: Model generator.
        :param model: VelocityModelGenerator
        :param workdir: Working directory for SeisCL. Must be unique for each
                        SeismicGenerator object working in parallel.
        :param gpu: The GPU ID on which to compute data.
        """
        super().__init__()

        self.acquire = acquire
        self.model = model
        # Remove the old working directory and assign a new one.
        shutil.rmtree(self.workdir, ignore_errors=True)
        shutil.rmtree(workdir, ignore_errors=True)
        try:
            os.rmdir(self.workdir)
        except FileNotFoundError:
            pass
        try:
            os.rmdir(workdir)
        except FileNotFoundError:
            pass
        self.workdir = workdir

        # Assign constants for modeling with SeisCL.
        self.N = np.array([model.NZ, model.NX])
        self.ND = 2
        self.dh = model.dh  # Grid spacing
        self.nab = acquire.Npad  # Set padding cells
        self.dt = acquire.dt  # Time step size
        self.NT = acquire.NT  # Nb of time steps
        self.f0 = acquire.peak_freq  # Source frequency
        self.seisout = acquire.rectype  # Output pressure
        self.freesurf = int(acquire.fs)  # Free surface
        self.abs_type = acquire.abs_type # Absorbing boundary type
        self.L = acquire.L  # Number of attenuation mechanism (L=0 elastic)
        self.FL = acquire.FL  # Frequencies of the attenuation mechanism

        # Assign the GPU to SeisCL.
        nouse = np.arange(0, 16)
        nouse = nouse[nouse != gpu]
        self.no_use_GPUs = nouse

        self.src_pos_all, self.rec_pos_all = acquire.set_rec_src()
        self.resampling = acquire.resampling

        self.wavelet_generator = acquire.source_generator()

    def compute_data(self, props: dict):
        """
        Compute the seismic data of a model.

        :param props: A dictionary of properties' name-values pairs.

        :return: An array containing the modeled seismic data.
        """
        self.src_all = None  # Reset source to generate new random source.
        self.set_forward(self.src_pos_all[3, :], props, withgrad=False)
        self.execute()
        data = self.read_data()
        data = data[0][::self.resampling, :]  # Resample data to reduce space.

        return data


# Alias kept so that existing code importing `SeismicGenerator` still works.
SeismicGenerator = LegacySeismicGenerator


def fields_for(rectype: int, ND: int = 2):
    """
    Give the names of the recorded fields, as `SeisCL.to_load_names` does.

    :param rectype: Type of recording (`Acquisition.rectype`, `seisout` of
                    SeisCL): 1) particle velocities, 2) pressure, 3) stresses.
    :param ND: Number of dimensions of the model (2 or 3).

    :return: The list of field names, in the order SeisCL outputs them.
    """
    if rectype == 1:
        return {2: ["vx", "vz"], 3: ["vx", "vy", "vz"]}[ND]
    if rectype == 2:
        return ["p"]
    if rectype == 3:
        return {2: ["sxx", "szz", "sxz"],
                3: ["sxx", "syy", "szz", "sxy", "sxz", "syz"]}[ND]
    raise ValueError(f"Unknown rectype {rectype}: use 1, 2 or 3.")


def geometry_for_torch(src_pos: np.ndarray, rec_pos: np.ndarray):
    """
    Convert the SeisCL class geometry to the layout of `SeisCL.torch`.

    :param src_pos: Sources, shape [5, ns], as `Acquisition.set_rec_src`.
    :param rec_pos: Receivers, shape [8, ng], as `Acquisition.set_rec_src`.

    :return:
        src_pos: Sources, float32 array of shape [ns, 5].
        rec_pos: Receivers, float32 array of shape [ng, 8].
    """
    src_pos = np.ascontiguousarray(np.asarray(src_pos, dtype=np.float32).T)
    rec_pos = np.ascontiguousarray(np.asarray(rec_pos, dtype=np.float32).T)
    return src_pos, rec_pos


def params_for_torch(props: dict, L: int = 0):
    """
    Convert model properties to the parameters of `SeisCL.torch`.

    The SeisCL class takes `vp`, `vs`, `rho` as arrays of shape [NZ, NX].
    `SeisCL.torch` takes the engine's names (`M`, `mu`, `rho`, plus `taup`,
    `taus` if L > 0; with `par_type = 0`, `M` is vp and `mu` is vs) as flat
    arrays with x the slowest index and z the fastest: element `x * NZ + z`.
    This is the flattening of the transposed array, `a.T.ravel()`.

    :param props: Properties of the model, each of shape [NZ, NX].
    :param L: Number of attenuation mechanisms (0: elastic).

    :return: A dict of flat float32 arrays keyed by the engine's names.
    """
    names = {"M": "vp", "mu": "vs", "rho": "rho"}
    if L > 0:
        names.update({"taup": "taup", "taus": "taus"})
    params = {}
    for engine_name, name in names.items():
        if name not in props:
            raise ValueError(f"The model has no property `{name}`, needed by "
                             f"SeisCL.torch (L = {L}).")
        values = np.asarray(props[name], dtype=np.float32)
        params[engine_name] = np.ascontiguousarray(values.T).ravel()
    return params


def class_default(name: str):
    """
    Give the default value of an argument of the `SeisCL` class constructor.

    :param name: Name of the argument, e.g. `"MAXRELERROR"`.

    :return: Its default value.
    """
    return inspect.signature(SeisCL.__init__).parameters[name].default


class TorchSeismicGenerator:
    """
    Generate seismic data with the `SeisCL.torch` binding (CUDA, in memory).

    It returns the same data as `LegacySeismicGenerator`. The engine runs on the
    first GPU visible to the process: `DatasetProcess` sets
    `CUDA_VISIBLE_DEVICES` of each process to one GPU. `torch` and
    `SeisCL.torch` are imported, and the engine configuration is built, at the
    first call of `compute_data`, so that this object can be sent to a new
    process (`spawn`) and so that the legacy backend does not need torch.
    """

    def __init__(self, acquire: Acquisition, model: EarthModel,
                 workdir=None, gpu=0):
        """
        :param acquire: Parameters for data creation.
        :type acquire: Acquisition
        :param model: Model generator.
        :type model: EarthModel
        :param workdir: Not used (no files are written); kept for the same
                        signature as `LegacySeismicGenerator`.
        :param gpu: The GPU ID on which to compute data. The process must see
                    only this GPU (see `DatasetProcess`).
        """
        self.acquire = acquire
        self.model = model
        self.gpu = gpu
        self.src_pos_all, self.rec_pos_all = acquire.set_rec_src()
        self.resampling = acquire.resampling
        self.wavelet_generator = acquire.source_generator()
        self.fields = fields_for(acquire.rectype, ND=2)
        # SeisCL.torch (06dc5e0) records only the engine's own fields, not
        # the pressure `p`, which SeisCL derives from the stresses: the kernel
        # writes p = (sxx + szz) / 2 at the sample of the stresses
        # (SeisCL src/automatic_kernels.c, seismogram output kernel). We
        # record sxx and szz and compute p the same way.
        if self.fields == ["p"]:
            self.engine_fields = ["sxx", "szz"]
        else:
            self.engine_fields = list(self.fields)
        # Check the configuration now: an error raised in `compute_data`
        # would only skip each example (see `DatasetProcess.run`).
        if acquire.L > 0 and np.atleast_1d(acquire.FL).size < acquire.L:
            raise ValueError(f"Acquisition.FL has "
                             f"{np.atleast_1d(acquire.FL).size} frequencies, "
                             f"L = {acquire.L} needs {acquire.L}.")
        self._cfg = None

    def __getstate__(self):
        # The pybind `Config` and the wavelet generator (a local function)
        # cannot be pickled; both are rebuilt when needed. The generator has
        # no state of its own (it draws from `np.random`).
        state = self.__dict__.copy()
        state["_cfg"] = None
        state["wavelet_generator"] = None
        return state

    def build_config(self):
        """
        Build the `SeisCL.torch` configuration from the acquisition.

        :return: A `SeisCL.torch.Config`.
        """
        from SeisCL.torch import Config

        acquire = self.acquire
        cfg = Config()
        cfg.N = [int(self.model.NZ), int(self.model.NX)]
        cfg.ND = 2
        cfg.dh = float(self.model.dh)
        cfg.dt = float(acquire.dt)
        cfg.NT = int(acquire.NT)
        cfg.NAB = int(acquire.Npad)
        cfg.ABS_TYPE = int(acquire.abs_type)
        cfg.FREESURF = int(acquire.fs)
        cfg.f0 = float(acquire.peak_freq)
        cfg.L = int(acquire.L)
        if acquire.L > 0:
            FL = np.atleast_1d(acquire.FL).astype(float)
            cfg.FL = [float(f) for f in FL[:acquire.L]]
        else:
            cfg.FL = []
        cfg.par_type = 0
        for name in CLASS_DEFAULTS:
            setattr(cfg, name, class_default(name))
        return cfg

    def check_positions(self):
        """
        Refuse sources or receivers outside the model or in the absorbing
        layers, as the SeisCL class does before each legacy run
        (`SeisCL.prepare_data`).

        :raise ValueError: If a source or a receiver is out of place.
        """
        nab = self.acquire.Npad
        N = {"z": self.model.NZ, "x": self.model.NX}
        rows = {"z": 2, "x": 0}
        for axis in ("z", "x"):
            nmin = nab
            if axis == "z" and int(self.acquire.fs) == 1:
                nmin = 0
            elif axis == "z" and int(self.acquire.fs) == 2:
                nmin = class_default("FDORDER") // 2
            nmax = N[axis] - nab
            for name, pos in (("Sources", self.src_pos_all),
                              ("Receivers", self.rec_pos_all)):
                cells = pos[rows[axis], :] / self.model.dh
                if np.any(cells < nmin) or np.any(cells > nmax):
                    raise ValueError(f"{name} are out of model or in ABC")

    def compute_data(self, props: dict):
        """
        Compute the seismic data of a model.

        As the legacy backend, one new random wavelet is drawn per call and
        used by every shot.

        :param props: A dictionary of properties' name-values pairs.

        :return: An array containing the modeled seismic data, of shape
                 [NT // resampling, ng] (the first recorded field).
        """
        import torch
        from SeisCL.torch import seiscl_forward

        if self._cfg is None:
            self.check_positions()
            self._cfg = self.build_config()
        if self.wavelet_generator is None:
            self.wavelet_generator = self.acquire.source_generator()
        ns = self.src_pos_all.shape[1]
        wavelet = np.asarray(self.wavelet_generator(), dtype=np.float32)
        src = np.stack([wavelet] * ns, axis=0)
        src_pos, rec_pos = geometry_for_torch(self.src_pos_all,
                                              self.rec_pos_all)
        params = params_for_torch(props, L=self.acquire.L)
        params = {name: torch.from_numpy(value)
                  for name, value in params.items()}
        data = seiscl_forward(self._cfg, params, torch.from_numpy(src),
                              torch.from_numpy(src_pos),
                              torch.from_numpy(rec_pos),
                              output_fields=self.engine_fields)
        data = {name: value.detach().cpu().numpy().T
                for name, value in data.items()}
        if self.fields == ["p"]:
            data["p"] = (data["sxx"] + data["szz"]) / np.float32(2)
        return data[self.fields[0]][::self.resampling, :]


def make_seismic_generator(acquire: Acquisition, model: EarthModel,
                           workdir="workdir", gpu=0):
    """
    Create the seismic generator of the backend chosen in `acquire.backend`.

    :param acquire: Parameters for data creation.
    :param model: Model generator.
    :param workdir: Working directory of the legacy backend.
    :param gpu: The GPU ID on which to compute data.

    :return: A `LegacySeismicGenerator` or a `TorchSeismicGenerator`.
    """
    backend = getattr(acquire, "backend", "legacy")
    if backend == "legacy":
        return LegacySeismicGenerator(acquire, model, workdir=workdir, gpu=gpu)
    if backend == "torch":
        return TorchSeismicGenerator(acquire, model, workdir=workdir, gpu=gpu)
    raise ValueError(f"Unknown backend {backend!r}: use one of {BACKENDS}.")
