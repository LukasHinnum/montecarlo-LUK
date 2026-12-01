# Pseudocode for propagate() function:

# def propagate( function() , input , \* , seed = None ):

# function: takes input with N variables
# input: tuple of distribution type and parameters for it
# samples: length of samples to generate
# rng: optional generator from a seed
# pars: whether or not to return mean and std

import numpy as np

def propagate( function , input = [("n",0.0,1.0)] , samples = 1000 , rng = None , pars = False ):

    if rng == None: # Make a generator if none is given
        rng = np.random.default_rng()

    distributions = []

    for var in input: # To generate the correct distribution for each input it checks the first index for a name
        match var[0]:

            case "n" | "N" | "normal" | "Normal":       # Draws normal distribution with 2 inputs: mean and std
                d = rng.normal( var[1] , var[2] , samples )

            case "p" | "P" | "poisson" | "Poisson":     # Draws poisson distribution with only 1 input: lambda
                d = rng.poisson( var[1] , samples )

            case "c" | "C" | "constant" | "Constant":   # Makes a constant array of 1 value
                d = np.repeat( var[1] , samples )

            case "e" | "E" | "empirical" | "Empirical": # Copies all values, except for the first, which is the name
                d = np.array([ *var[1:] ])              # This case is somewhat redundant

            case _: # Copies everything if there is no name given
                d = np.array([ *var ])

        distributions.append(d)

    output = function(*distributions) # when distributions is unpacked, function recieves all the arrays which hopefully has the same shapes
    par1 = output.mean()
    par2 = output.std()

    if pars == True:
        return output , par1 , par2
    else:
        return output