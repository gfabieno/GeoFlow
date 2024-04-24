# -*- coding: utf-8 -*-
"""
SimpleElastic provides a library to general layered earth models with flexibility
on the type of properties that can be generated.

See MarineElastic for how this can be used.
"""

import argparse

from ModelGenerator import (ModelGenerator, Sequence, Stratigraphy,
                            Deformation, Property, Lithology)


class SimpleElastic(ModelGenerator):
    def __init__(self):
        super().__init__()

        # Minimum number of layers.
        self.layer_num_min = 3

        # Maximum value of vp (in m/s).
        self.vp_min = 1000.0
        # Minimum value of vp (in m/s).
        self.vp_max = 5000.0
        # Minimum trend for velocity variation in z.
        self.vp_trend_min = 0
        # Maximum trend for velocity variation in z.
        self.vp_trend_max = 0

        # Max frequency of the layer boundary function.
        self.max_deform_freq = 0
        # Min frequency of the layer boundary function.
        self.min_deform_freq = 0
        # Maximum amplitude of boundary oscillations.
        self.amp_max = 25
        # Maximum nb of frequencies of boundary.
        self.max_deform_nfreq = 20
        # Probability that a boundary shape will change between two layers.
        self.prob_deform_change = 0.3
        # Whether or not deformation of consecutive layers are added together.
        self.deform_cumulative = False


    def build_stratigraphy(self):
        """
        Build the stratigraphy object that controls model creation.

        :returns:
            strati: A `Stratigraphy` object.
            properties: A dict of properties with key-values pairs `name:
                        [vmin, vmax]` where `vmin` and `vmax` are the minimum
                        and maximum values that can take a property. Each
                        property returned by generate model should be found in
                        this dictionary.
        """
        vp = Property(name="vp", vmin=self.vp_min, vmax=self.vp_max,
                      texture=self.max_texture, trend_min=self.vp_trend_min,
                      trend_max=self.vp_trend_max)
        vs = Property(name="vs", vmin=0, vmax=0)
        rho = Property(name="rho", vmin=2000, vmax=2000)
        lith = Lithology(name='simple', properties=[vp, vs, rho])
        deform = Deformation(max_deform_freq=self.max_deform_freq,
                             min_deform_freq=self.min_deform_freq,
                             amp_max=self.amp_max,
                             max_deform_nfreq=self.max_deform_freq,
                             prob_deform_change=self.prob_deform_change,
                             cumulative=self.deform_cumulative)
        sequence = Sequence(lithologies=[lith], ordered=False, deform=deform)
        strati = Stratigraphy(sequences=[sequence])
        properties = strati.properties()

        return strati, properties


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--modgen",
        type=str,
        default="SimpleElastic",
        help="Name of the dataset to use"
    )
    args, unparsed = parser.parse_known_args()

    modgen = eval(args.modgen)()
    modgen.animate()
