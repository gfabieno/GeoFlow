from setuptools import setup, find_packages


with open("README.md", "r") as fh:
    long_description = fh.read()

GITHUB_REQUIREMENT = ("{name} @ git+https://github.com/{author}/{name}.git"
                      "@{version}")
REQUIREMENTS = ["numpy",
                "tensorflow-gpu==2.3.0",
                "scipy",
                "matplotlib",
                "h5py",
                "ray[tune]",
                "filelock",
                "natsort",
                GITHUB_REQUIREMENT.format(author="gfabieno",
                                          name="SeisCL",
                                          version="06dc5e01c4d14c05e9517a22abf"
                                                  "be162540db3a6"),
                GITHUB_REQUIREMENT.format(author="gfabieno",
                                          name="ModelGenerator",
                                          version="v1.0.0")]

setup(name="GeoFlow",
      version="0.0.1",
      author="Gabriel Fabien-Ouellet and collaborators",
      author_email="gabriel.fabien-ouellet@polymtl.ca",
      description="Dataset management interface with Keras for geophysics",
      long_description=long_description,
      long_description_content_type="text/markdown",
      url="https://github.com/gfabieno/GeoFlow",
      packages=find_packages(exclude=["Datasets", "logs"]),
      install_requires=REQUIREMENTS,
      # The torch seismic backend (`Acquisition.backend = "torch"`) also needs
      # SeisCL built with its PyTorch binding (see README.md).
      extras_require={"torch": ["torch"]},
      classifiers=["Programming Language :: Python :: 3",
                   "License :: OSI Approved :: MIT License",
                   "Operating System :: OS Independent"],
      python_requires='>=3.6')
