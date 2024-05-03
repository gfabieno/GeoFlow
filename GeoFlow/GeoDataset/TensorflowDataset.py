import tensorflow as tf
import numpy as np
from collections import OrderedDict
from .GeoDataset import GeoDataset
import os

def tfdataset(geodataset: GeoDataset,
              phase: str = "train",
              shuffle: bool = True,
              batch_size: int = 1,
              num_parallel_calls: int = tf.data.AUTOTUNE):
    """
    Output a `tf.data.dataset` to feed a TensorFlow or Keras network.

    :param phase: Either "train", "test" or "validate". Get an example from
                  the "phase" dataset.
    :param shuffle: If True, shuffles the examples.
    :param batch_size: The size of a batch.
    :param num_parallel_calls: Number of parallel threads for data reading.
                               By default, determined automatically by
                               TensorFlow.

    :return: A `tf.data.Dataset` object outputting the batch of examples.
    """

    phases = {"train": geodataset.datatrain,
              "validate": geodataset.datavalidate,
              "test": geodataset.datatest}

    if phase == "validate" and geodataset.validatesize == 0:
        return
    if type(geodataset.toinputs) is not OrderedDict:
        geodataset.toinputs = OrderedDict(geodataset.toinputs)
    if type(geodataset.tooutputs) is not OrderedDict:
        geodataset.tooutputs = OrderedDict(geodataset.tooutputs)

    pathstr = os.path.join(phases[phase], 'example_*')
    tfdataset = tf.data.Dataset.list_files(pathstr, shuffle=shuffle)
    tfdataset = tfdataset.cache()
    if shuffle:
        tfdataset = tfdataset.shuffle(len(tfdataset),
                                      reshuffle_each_iteration=True)
    data, labels, weights, _ = geodataset.get_example(phase=phase)
    data_shape = tuple(data[el].shape for el in geodataset.toinputs)
    label_shapes = tuple(labels[el].shape for el in geodataset.tooutputs)
    weights_shapes = tuple(weights[el].shape for el in geodataset.tooutputs
                           if weights[el] is not None)
    weights_names = tuple(el for el in geodataset.tooutputs
                          if weights[el] is not None)
    shapes = data_shape + label_shapes + weights_shapes

    def get_example(fname):
        data, labels, weights, _ = geodataset.get_example(filename=fname)
        data = tuple(np.float32(data[el]) for el in data)
        labels = tuple(np.float32(labels[el]) for el in labels)
        weights = tuple(np.float32(weights[el]) for el in weights
                        if weights[el] is not None)
        return data + labels + weights

    def tf_fun(x):
        output_type = ((tf.float32,) * len(geodataset.toinputs)
                       + (tf.float32,) * len(geodataset.tooutputs)
                       + (tf.float32,) * len(weights_shapes))
        outs = tf.numpy_function(get_example, inp=[x], Tout=output_type)
        outs = tuple(tf.reshape(out, shape)
                     for out, shape in zip(outs, shapes))

        nin = len(geodataset.toinputs)
        nout = len(geodataset.tooutputs)
        data = {el: outs[ii] for ii, el in enumerate(geodataset.toinputs.keys())}
        data["filename"] = x
        labels = {el: outs[nin + ii]
                  for ii, el in enumerate(geodataset.tooutputs.keys())}
        weights = {el: outs[nin + nout + ii]
                   for ii, el in enumerate(weights_names)}

        return data, labels, weights

    tfdataset = tfdataset.map(tf_fun,
                              num_parallel_calls=num_parallel_calls,
                              deterministic=False)
    tfdataset = tfdataset.batch(batch_size=batch_size,
                                drop_remainder=True)
    tfdataset = tfdataset.prefetch(tf.data.AUTOTUNE)
    return tfdataset