
import numpy as np # It turns out that importing numpy in this file is VERY important!
from collections.abc import Callable

# Variables of the propagate() function:
# propagate( function , input , samples , rng , dist )

# function: takes input with N variables
#               Default: N/A

# input:    list of tuples, with each tuple containing the distribution type and parameters for a variable
#               Default: [("n",0.0,1.0)]

# samples:  length of samples to generate
#               Default: 1000

# rng:      optional generator from a seed, if None is given it will generate its own
#               Default: None

# dist:     whether or not to return a tuple of the generated input distributions
#               Default: False

# Pseudocode of propagate():

# if "rng" is None, make new rng

# make empty list called "distributions"

# for each tuple in "input":
#       match distribution type ("normal","poisson","constant","empirical",None)
#       generate distribution and append to "distributions"

# unpack "distributions" and insert into "function" to get "output"


def propagate( function: Callable , input: list[tuple] = [("n",0.0,1.0)] , samples: int = 1000 , rng: np.random._generator.Generator|None = None , dist: bool = False ):

    if rng == None: # Make a generator if none is given
        rng = np.random.default_rng()

    distributions = []

    for var in input: # To generate the correct distribution for each variable, it checks the first element in each tuple for the name of the distribution type
        match var[0]:

            case "n" | "N" | "normal" | "Normal":       # Draws normal distribution with 2 inputs: mean and std
                d = rng.normal( var[1] , var[2] , samples )

            case "p" | "P" | "poisson" | "Poisson":     # Draws poisson distribution with only 1 input: lambda
                d = rng.poisson( var[1] , samples )

            case "c" | "C" | "constant" | "Constant":   # Makes a constant array of 1 value
                d = np.repeat( var[1] , samples )

            case "e" | "E" | "empirical" | "Empirical": # Copies all values, except for the first, which is the name of the distribution type
                d = np.array([ *var[1:] ])              # This case is somewhat redundant, because it is equivalent having no distribution

            case _: # Copies everything if there is no name given
                d = np.array([ *var ])

        distributions.append(d)

    output = function(*distributions) # when distributions is unpacked, the function recieves all generated distribution arrays in the same order as in the input

    if dist == True:    # Outputs the distribution of function values AND the generated distributions of the variables
        return output , distributions
    else:               # Outputs ONLY the distribution of function values
        return output