from montecarlo.standards import RandomInput
from collections.abc import Callable
import numpy as np


# Variables of the propagate() function:
# propagate( function , input , samples , rng , dist )

# function: takes input with N variables
#               Default: N/A

# input:    list of distributions of the RandomInput class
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

# unpack "distributions" and insert into "function" to get "output"


def propagate(function: Callable,*,
              input: list[RandomInput],
              samples: int = 1000,
              rng: np.random._generator.Generator|None = None,
              dist: bool = False ) -> np.ndarray[float]:
    '''
    Propagates errors from inputs to the output by creating
    distributions of input variables

    Args:
        function: Callable
            The function which accepts a number of input variables
        
        input: list of RandomInput
            A list of input distributions of class RandomInput, which
            provides the function with the requried random input values
            See montecarlo.standards and montecarlo.kinds for existing
            RandomInput classes

        samples: int, default = 1000
            Number of samples to draw from the distributions
        
        rng: np.random._generator.Generator or None, default = None
            A random number generator with a chosen seed can be provided
            to generate the samples, otherwise the function creates its own
            
        
        dist: float, default = False
            Whether or not to return the generated samples for the inputs,
            in addition to the calculated output
    
    Returns:
        output: np.ndarray
            The calculated output values of the function when given
            the generated input values
        
        distributions: np.ndarray, optional
            If dist == True, will additionally return an array containing
            each of the sampled arrays from the input distributions, with shape
    
    Raises:
        TypeError("rng is not of type np.random._generator.Generator")
            This means that something other than a valid generator or None
            was provided as rng
    '''
    if rng == None: # Make a generator if none is given
        rng = np.random.default_rng()
    elif type(rng) != np.random._generator.Generator:
        raise TypeError("rng is not of type np.random._generator.Generator")
    
    output = []
    distributions = []

    while len(output) < samples:
        dist_column = [] # A temporary list for the input values

        for var in input: # Input values are chosen according to their class
            dist_column.append( var.sample(rng) )

        output.append( function(*dist_column) ) # Function value is saved
        distributions.append(dist_column) # Input values are saved
    
    output = np.array(output)
    distributions = np.array(distributions)

    if dist == True:    # Outputs the distribution of function values AND the generated distributions of the variables
        return output , distributions
    else:               # Outputs ONLY the distribution of function values
        return output