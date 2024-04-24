

class Physic:
    """
    The base class that can generate geophysical data. This class should be
    subclassed to implement the specific physic object.
    """
    def __init__(self, pid=0):
        """
        :param pid: Id of the physic object. This id is used to assign the
                    physic object compute ressources, like a GPU.
        """
        self.pid = pid

    def compute_data(self, props):

        """
        Compute the geophysical data from the earth properties.

        :param props: A dictionary of earth properties.

        :returns:
            data: A dictionary of geophysical data.
        """
        raise NotImplementedError("This method should be implemented in a subclass.")

    def copy(self, pid=0):
        """
        Copy the physic object.

        :param p: Id of the physic object.

        :returns:
            physic: A new physic object.
        """
        raise NotImplementedError("This method should be implemented in a subclass.")

class PhysicError(Exception):
    """
    An error that can be raised by the physic object.
    """
    pass