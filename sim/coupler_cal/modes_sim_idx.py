import numpy as np
def n_sin(l): return np.sqrt(1 + 3.0249*l*l/(l*l - .1353406**2) + 40314*l*l/(l*l - 1239.842**2))            # Luke 2015
def n_ox(l): return np.sqrt(1 + .6961663*l*l/(l*l - .0684043**2) + .4079426*l*l/(l*l - .1162414**2) + .8974794*l*l/(l*l - 9.896161**2))   # Malitson 1965
