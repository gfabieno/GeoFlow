# -*- coding: utf-8 -*-
"""
Generate the labels (seismic data) using SeisCL.

Requires the SeisCL python interface.
"""

import numpy as np
import os
from matplotlib import pyplot as plt
from SeisCL.SeisCL import SeisCL, SeisCLError
from GeoFlow.SeismicUtilities.Numpy import random_wavelet_generator
from .Physic import Physic, PhysicError

class SeismicAcquisition:
    """
    Define all parameters needed to model seismic data with SeisCL
    """

    def __init__(self, dh: float=1.0, nx: int=1000, nz: int=1000, ny: int=None):

        self.dh = dh
        self.nx = nx
        self.nz = nz
        self.ny = ny

        # Whether free surface is turned on the top face.
        self.fs = False
        # Number of padding cells of absorbing boundary.
        self.nab = 16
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
        self.source_depth = (self.nab + 2) * dh
        # Depth of receivers (m).
        self.receiver_depth = (self.nab + 2) * dh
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
            middle = self.nx / 2 * self.dh
            sx = np.array([middle])
        elif self.configuration == 'inline':
            # Compute several sources
            start_idx = self.nab + 1
            if self.gmin is not None and self.gmin < 0:
                start_idx += -self.gmin
            end_idx = self.nx - self.nab
            if self.gmax is not None and self.gmax > 0:
                end_idx += -self.gmax
            sx = np.arange(start_idx, end_idx, self.ds) * self.dh
        elif self.configuration == 'full':
            # Compute several sources
            start_idx = self.nab + 1
            end_idx = self.nx - self.nab
            sx = np.arange(start_idx, end_idx, self.ds) * self.dh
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
                gmin = -(self.nx - 2 * self.nab) // 2
            elif self.configuration == 'full':
                gmin = self.nab
        if self.gmax is not None:
            gmax = self.gmax
        else:
            if self.configuration == 'inline':
                gmax = (self.nx - 2 * self.nab) // 2
            elif self.configuration == 'full':
                gmax = self.nx - self.nab

        gx0 = np.arange(gmin, gmax+1, self.dg) * self.dh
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

    def plot_acquisition_geometry(self, model):
        src_pos, rec_pos = self.set_rec_src()
        qty_srcs = src_pos.shape[1]
        src_x, _, _, src_id, _ = src_pos
        rec_x, _, _, rec_src_id, _, _, _, _ = rec_pos
        props, _, _ = model.generate_model()
        vp = props['vp']
        x_max = self.nx * self.dh
        z_max = self.nz * self.dh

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

        axs[1].imshow(vp, origin='upper', extent=[0, x_max, z_max, 0],
                      aspect='auto')
        axs[1].set_ylabel("Depth (m)")
        axs[1].set_xlabel("Position (m)")

        plt.tight_layout()
        plt.show()


class SeismicGenerator(Physic):
    """
    Generate seismic data with SeisCL.
    """

    def __init__(self, acquire: SeismicAcquisition, pid: int=0, ):
        """
        Interface to SeisCL to generate seismic data.

        :param acquire: An SeismicAcquisition object that defines the seismic acquisition.
        :param pid : GPU pid to use.
        """
        super().__init__(pid)

        self.acquire = acquire
        workdir = "workdir_seismic" + str(pid)
        if acquire.ny is not None:
            N = np.array([acquire.nz, acquire.nx, acquire.ny])
            nd = 3
        else:
            N = np.array([acquire.nz, acquire.nx])
            nd = 2

        # Assign the GPU to SeisCL.
        nouse = np.arange(0, 16)
        nouse = nouse[nouse != self.pid]

        self.src_pos_all, self.rec_pos_all = acquire.set_rec_src()

        self.seiscl = SeisCL(workdir=workdir,
                             N=N,
                             ND=nd,
                             dh=acquire.dh,
                             nab=acquire.nab,
                             dt=acquire.dt,
                             NT=acquire.NT,
                             f0=acquire.peak_freq,
                             seisout=acquire.rectype,
                             freesurf=int(acquire.fs),
                             abs_type=acquire.abs_type,
                             L=acquire.L,
                             FL=acquire.FL,
                             no_use_GPUs = nouse,
                             rec_pos_all=self.rec_pos_all,
                             src_pos_all=self.src_pos_all,
                             )
        self.resampling = acquire.resampling

        #self.wavelet_generator = acquire.source_generator()

    def compute_data(self, props: dict):
        """
        Compute the seismic data of a model.

        :param props: A dictionary of properties' name-values pairs.

        :return: An array containing the modeled seismic data.
        """
        self.seiscl.src_all = None  # Reset source to generate new random source.
        if not os.path.isdir(self.seiscl.workdir):
            print("pid:" + self.pid + ", workdir is " + self.seiscl.workdir)
            os.mkdir(self.seiscl.workdir)
        try:

            self.seiscl.set_forward(self.src_pos_all[3, :], props,
                                    withgrad=False)
            self.seiscl.execute()
            data = self.seiscl.read_data()
        except SeisCLError as e:
            raise PhysicError("SeisCL error: " + str(e))
        data = [el[::self.resampling, :] for el in data]
        # concatenate all the recorded components on axis 1
        data = np.concatenate(data, axis=1)
        return data

    def copy(self, pid):
        """
        Copy the physic object.

        :returns:
            physic: A new physic object.
        """
        selfcopy = self.__class__(self.acquire, pid=pid)
        return selfcopy
