import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input
from tensorflow.keras.backend import ndim

def build_time_to_depth_converter(dataset, input_shape, batch_size,
                                  input_dtype=tf.float32,
                                  name="time_to_depth_converter"):
    """
    Build a time to depth conversion model for interval velocity in Keras.

    :param dataset: Constants `vmin`, `vmax`, `dh`, `dt`, `resampling`,
                    `tdelay`, `nz`, `source_depth` and `receiver_depth` of the
                    current dataset are used.
    :param input_shape: The shape of the expected input.
    :param batch_size: Quantity of examples in a batch.
    :param input_dtype: Data type of the input.
    :param name: Name of the produced Keras model.

    :return: A Keras model.
    """
    vmax = dataset.model.vp_max
    vmin = dataset.model.vp_min
    dh = dataset.model.dh
    dt = dataset.acquire.dt
    resampling = dataset.acquire.resampling
    tdelay = dataset.acquire.tdelay
    tdelay = round(tdelay / (dt*resampling))  # Convert to unitless time steps.
    nz = dataset.model.nz
    source_depth = dataset.acquire.source_depth
    max_depth = nz - int(source_depth / dh)

    vint = Input(shape=input_shape, batch_size=batch_size, dtype=input_dtype)
    actual_vint = vint*(vmax-vmin) + vmin
    # Convert to unitless quantity of grid cells.
    depth_intervals = actual_vint * dt * resampling / (dh*2)
    paddings = [[0, 0], [1, 0], [0, 0], [0, 0]]
    depth_intervals = tf.pad(depth_intervals, paddings, "CONSTANT")
    depths = tf.cumsum(depth_intervals, axis=1)
    depth_delay = tf.reduce_sum(depth_intervals[:, :tdelay+1], axis=1,
                                keepdims=True)
    depths -= depth_delay
    target_depths = tf.range(max_depth, dtype=tf.float32)
    vdepth = interp_nearest(x=target_depths, x_ref=depths, y_ref=vint, axis=1)

    time_to_depth_converter = Model(inputs=vint, outputs=vdepth, name=name)
    return time_to_depth_converter


def build_vint_to_vrms_converter(dataset, input_shape, batch_size,
                                 input_dtype=tf.float32,
                                 name="vint_to_vrms_converter"):
    """
    Build model for computing RMS velocity from interval velocity in Keras.

    :param dataset: Constants `vmin`, `vmax`, `dt`, `resampling` and `tdelay`
                    of the dataset are used.
    :param input_size: The shape of the expected input.
    :param batch_size: Quantity of examples in a batch.
    :param input_dtype: Data type of the input.
    :param name: Name of the produced Keras model.

    :return: A Keras model.
    """
    vmax = dataset.model.vp_max
    vmin = dataset.model.vp_min
    dt = dataset.acquire.dt
    resampling = dataset.acquire.resampling
    tdelay = dataset.acquire.tdelay
    tdelay = round(tdelay / (dt*resampling))  # Convert to unitless time steps.

    vint = Input(shape=input_shape, batch_size=batch_size, dtype=input_dtype)
    actual_vint = vint*(vmax-vmin) + vmin
    actual_vint = actual_vint[:, tdelay:]
    time = tf.range(1, actual_vint.shape[1]+1, dtype=input_dtype)
    time = time[None, :, None, None]
    vrms = tf.sqrt(tf.cumsum(actual_vint**2, axis=1) / time)
    vrms = tf.concat([actual_vint[:, :tdelay], vrms], axis=1)
    vrms = (vrms-vmin) / (vmax-vmin)

    vrms_to_vint_converter = Model(inputs=vint, outputs=vrms, name=name)
    return vrms_to_vint_converter


def build_vrms_to_vint_converter(dataset, input_shape, batch_size,
                                 input_dtype=tf.float32,
                                 name="vrms_to_vint_converter"):
    """
    Build a Dix conversion model in Keras.

    Use the Dix formula (wiki.seg.org/wiki/Dictionary:Dix_formula) to convert
    RMS velocity into interval velocity.

    :param dataset: Constants `vmin`, `vmax`, `dt`, `resampling` and `tdelay`
                    of the dataset are used.
    :param input_size: The shape of the expected input.
    :param batch_size: Quantity of examples in a batch.
    :param input_dtype: Data type of the input.
    :param name: Name of the produced Keras model.

    :return: A Keras model.
    """
    vmax = dataset.model.vp_max
    vmin = dataset.model.vp_min
    dt = dataset.acquire.dt
    resampling = dataset.acquire.resampling
    tdelay = dataset.acquire.tdelay
    tdelay = round(tdelay / (dt*resampling))  # Convert to unitless time steps.

    vrms = Input(shape=input_shape, batch_size=batch_size, dtype=input_dtype)
    rescaled_vrms = vrms*(vmax-vmin) + vmin
    time = tf.range(rescaled_vrms.shape[1]+1-tdelay, dtype=input_dtype)
    time = time[None, :, None, None]
    diff = rescaled_vrms[:, tdelay-1:]**2 * time
    diff = diff[:, 1:] - diff[:, :-1]
    vint = tf.sqrt(diff)
    vint = tf.concat([rescaled_vrms[:, :tdelay], vint], axis=1)
    vint = (vint-vmin) / (vmax-vmin)

    vrms_to_vint_converter = Model(inputs=vrms, outputs=vint, name=name)
    return vrms_to_vint_converter


def interp_nearest(x, x_ref, y_ref, axis=0):
    """Perform 1D nearest neighbors interpolation in TensorFlow.

    :param x: Positions of the new sampled data points. Has one dimension.
    :param x_ref: Reference data points. `x_ref` has a first dimension of
                  arbitrary length. Other dimensions are treated independently.
    :param y_ref: Reference data points. `y_ref` has the same shape as `x_ref`.
    :param axis: Dimension along which interpolation is executed.
    """
    new_dims = iter([axis, 0])
    # Create a list where `axis` and `0` are interchanged.
    permutation = [dim if dim not in [axis, 0] else next(new_dims)
                   for dim in range(ndim(x_ref))]
    x_ref = tf.transpose(x_ref, permutation)
    y_ref = tf.transpose(y_ref, permutation)

    x_ref = tf.expand_dims(x_ref, axis=0)
    while ndim(x) != ndim(x_ref):
        x = tf.expand_dims(x, axis=-1)
    distances = tf.abs(x_ref-x)
    nearest_neighbor = tf.argmin(distances, axis=1, output_type=tf.int32)
    nearest_neighbor = tf.clip_by_value(nearest_neighbor, 0, y_ref.shape[0]-1)

    grid = tf.meshgrid(*[tf.range(dim) for dim in nearest_neighbor.shape],
                       indexing="ij")
    nearest_neighbor = tf.reshape(nearest_neighbor, [-1])
    grid = [tf.reshape(t, [-1]) for t in grid[1:]]
    idx = [nearest_neighbor, *grid]
    idx = tf.transpose(idx, (1, 0))
    y = tf.gather_nd(y_ref, idx)
    y = tf.reshape(y, [-1, *y_ref.shape[1:]])

    y = tf.transpose(y, permutation)
    return y
