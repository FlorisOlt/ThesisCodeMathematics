import numpy as np
import scipy.optimize as spo
import scipy.special as sps
import scipy.integrate as int
import matplotlib.pyplot as plt
import math as m
import os
import warnings
import sys
warnings.filterwarnings("error")
os.chdir("C:\\Users\\Flori\\Documents\\Master Thesis Code Mathematics")
import DataGeneratorCC as dgCC

## Code created by Floris Olthuis
## The code presented here is written to solve the order parameter equations obtained through the replica analysis of the regularized right-censored Cox model.
## Not all parts of this code are optimal (both in terms of lines of code used and numerical efficiency), but at each sector a comment should be available that
## higlights why certain choices were made.

## Choosing parameters to which the model must correspond and their relevant derived quantities for the model:
a0 = 1
b0 = 1
truebeta1 = 1
bc = 0
p = 150
truebeta2 = np.ones(p)
S2 = np.sqrt(np.sum(np.square(truebeta2))/p)
u_start = 0.1
v_start = 0.1
w_start = 0.99*S2
beta1_start = 0.999*truebeta1
beta2_start = 0.999*truebeta2
a_start = 0.999*a0
b_start = 0.999*b0
zeta_start = 0.1

## Function for the real part of the Lambert W-function
def lambertW(z):
    return sps.lambertw(z).real

## These are the integrals that are present on the right-hand side of the order parameter equations. They are worked out for each parameter.
## For u(tilde)
def uint(t, xi, z, u, v, w, beta1, a, b, z1, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) -(ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*probdist*(Delta*(u**2) - lambertW(insideLambW))**2

## For v
def vint(t, xi, z, u, v, w, beta1, a, b, z1, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*z*probdist*lambertW(insideLambW)

## For w
def wint(t, xi, z, u, v, w, beta1, a, b, z1, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*xi*probdist*(Delta*(u**2) - lambertW(insideLambW))

## For beta1
def beta1int(t, xi, z, u, v, w, beta1, a, b, z1, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*z1*probdist*(Delta*(u**2) - lambertW(insideLambW))

## For a
def aint(t, xi, z, u, v, w, beta1, a, b, z1, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*probdist*(Delta*(u**2) - lambertW(insideLambW))

## For b
def bint(t, xi, z, u, v, w, beta1, a, b, z1, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*probdist*(np.log(t)*(Delta*(u**2) - lambertW(insideLambW))*(b+1) + lambertW(insideLambW))

## In this section, we have a series of functions that work out the equations numerically. To actually solve the integrals involved, the function
## scipy.integrate.nquad is used. The sums over the non-Gaussian parameter and the overfitting parameter are included in the nested for-loops observed in the function.
## It should be noted that scipy.integrate.nquad should perform adaptive Guassian quadrature. The adaptiveness is, in my opinion, somewhat overstated.
## I have manually increased the adaptivity by splitting the integral over time into a series of integrals over different sub-intervals to increase
## the adaptivity. It should also be noted that the integral over time should run from 0 to inf, and those over de Gaussian measures from -inf to inf.
## Doing so, however, is computationally expensive, and the Gaussian measures can be suitably captures by integrating from -5 to 5. The integral over time 
## can also be suitably captured by integrating from 0 to 100 with, as far as has been noticed, competely negligible induced error.
## As a final statement on solving these equations: for the numerical analysis, it is not the parameter zeta that we vary here. Varying the parameter zeta
## Causes a host of problems, since it is then possible to satisfy the ML-equations with u(tilde) = 0 = v. To break this effect, you vary v and calculate zeta. 
## You can then use the equation for v for calculating zeta. This provides the same results without running into the problem of falling into a wrong 
## stable state solution.

## Function for zeta (based on the function for v)
def zetafuncv(v, u, w, beta1, a, b, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(vint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/(2*v*(1 - 2*eta*(u**2)))

## Function for u(tilde): note that these functions have to iteratively be solved for their zero-points in order to obtain the order parameters. 
## This can be seen from the general form of the return-statement.
def uoptimizer(u, v, w, beta1, a, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(uint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(uint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(uint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(uint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(uint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(uint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(uint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2 - zeta*(v**2)

## Function (that is to be optimised) for v. It was a good idea to keep this for testing purposes, although it is no longer used in the final code.
def voptimizer(v, u, w, beta1, a, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(vint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2 + zeta*v*(1 - 2*eta*(u**2))

## Function to optimise for w
def woptimizer(w, u, v, beta1, a, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(wint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(wint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(wint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(wint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(wint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(wint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(wint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2 - 2*eta*zeta*w*(u**2)

## Function to optimise for beta1
def beta1optimizer(beta1, u, v, w, a, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(beta1int, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(beta1int, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(beta1int, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(beta1int, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(beta1int, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(beta1int, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(beta1int, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2 - 2*eta*zeta*beta1*(u**2)

## Function to optimise for a
def aoptimizer(a, u, v, w, beta1, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(aint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(aint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(aint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(aint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(aint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(aint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(aint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2

## Function to optimise for b
def boptimizer(b, u, v, w, beta1, a, zeta, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(bint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(bint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(bint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(bint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(bint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(bint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(bint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2

## This has been a test function for the performance of the iterative fixed point procedure. It no longer serves a functional purpose in the code,
## but is left in regardless as a showcase of work performed. It furthermore provides ample space for explaining how this code works through comments.
def MainTest():
    ## Select starting values for the start of the iterative procedure. Also, choose a value for the regularization parameter eta
    eta = 0.025
    itcounter = 1
    err = 1
    v_start = 0.01
    u_old = 0.01
    v_old = v_start
    w_old = w_start
    beta1_old = 0.99*truebeta1
    a_old = 0.99*a0
    b_old = 0.99*b0
    zeta_start = 0.00001
    zeta_old = zeta_start
    while(err > 1.0e-4):                            ## The iterative procedure runs until the updates to all variables are below an absolute error threshold
        print("This is iteration", itcounter)
        print(zeta_old, u_old, v_old, w_old, beta1_old, a_old, b_old)
        itcounter += 1                              ## The iteration counter, as well as the print statements, are so that I can check how far along the code is while it runs
        print("The error is currently", err)        ## In the next line it is visible that the newton-raphson method is used to iteratively find the roots of the relevant function
        u_new = spo.newton(uoptimizer, u_old, args=(v_old, w_old, beta1_old, a_old, b_old, zeta_old, eta), tol=1.0e-5, maxiter=100)
        print("u has been updated!")
        #v_new = spo.newton(opeqv, v_old, args=(zeta_old, g_old, f_old, u_old, w_old, beta1_old, a_old, b_old, z_vals, xi_vals, times, eta), tol=1.0e-5, maxiter=100)
        #print("v has been updated!")
        w_new = spo.newton(woptimizer, w_old, args=(u_old, v_old, beta1_old, a_old, b_old, zeta_old, eta), tol=1.0e-5, maxiter=100)
        print("w has been updated!")
        beta1_new = spo.newton(beta1optimizer, beta1_old, args=(u_old, v_old, w_old, a_old, b_old, zeta_old, eta), tol=1.0e-5, maxiter=100)
        print("beta1 has been updated!")
        a_new = spo.newton(aoptimizer, a_old, args=(u_old, v_old, w_old, beta1_old, b_old, zeta_old, eta), tol=1.0e-5, maxiter=100)
        print("a has been updated!")
        b_new = spo.newton(boptimizer, b_old, args=(u_old, v_old, w_old, beta1_old, a_old, zeta_old, eta), tol=1.0e-5, maxiter=100)
        print("b has been updated!")
        zeta_new = zetafuncv(v_old, u_new, w_new, beta1_new, a_new, b_new, eta)
        print("zeta has been updated!")

                                    ## Multiple types of error have been tried out. Eventually, the L-infinity norm showed the best tradeoff between speed and accuracy of results.

        err = np.max([np.abs(u_new - u_old), np.abs(zeta_new - zeta_old), np.abs(beta1_new - beta1_old), np.abs(w_new - w_old), np.abs(a_new - a_old), np.abs(b_new - b_old)])
        u_old = u_new
        zeta_old = zeta_new
        #v_old = v_new
        w_old = w_new
        beta1_old = beta1_new
        a_old = a_new
        b_old = b_new


                                    ## The print-statements here were relevant for me to test out code and see if it provided accurate results in limiting cases (such as zeta=0)
    
    print("v:", v_old)
    print("The value of u is", u_new)
    #print("The value of v is", v_new)
    print("The value of w is", w_new, "and the deviation of w from S2 =", S2, "is", np.abs(w_new - S2))
    print("The value of beta1 is", beta1_new, "and its deviation from the true value is", np.abs(beta1_new - truebeta1))
    print("The value of a is", a_new, "and its deviation from the true value is", np.abs(a_new - a0))
    print("The value of b is", b_new, "and its deviation from the true value is", np.abs(b_new - b0))
    print("The value of zeta for these values is given by zeta =", zetafuncv(v_old, u_new, w_new, beta1_new, a_new, b_new, eta))
    print("The L2-regularization constant eta is given by", eta)
    #print("Doublecheck through v: The value of zeta for these values is given by zeta =", zetafuncu(u_old, v_new, w_new, beta1_new, a_new, b_new, eta))
    return 0


## In the following section, the optimization codes are repeated for the case of solely a Gaussian field. This has its own code so as to remove one of the
## for-loops from the equation that is to be optimized, as I want to minimize the amount of operations that the computer has to make. This tradeoff is perhaps
## somewhat suboptimal, as this takes quite a few lines of code while I'm sure there was a more compact way to implement this. In any case, it works.
## The Gaussian field case is implemented by simply keeping z1 and beta1 equal to 0.

     
def zetafuncv_Gaussian(v, u, w, a, b, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(vint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/(v*(1 - 2*eta*(u**2)))

def uoptimizer_Gaussian(u, v, w, a, b, zeta, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(uint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy - zeta*(v**2)

def voptimizer_Gaussian(v, u, w, a, b, zeta, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(vint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy - zeta*v*(1 - 2*eta*(u**2))

def woptimizer_Gaussian(w, u, v, a, b, zeta, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(wint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy - 2*eta*zeta*w*(u**2)


def aoptimizer_Gaussian(a, u, v, w, b, zeta, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(aint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy

def boptimizer_Gaussian(b, u, v, w, a, zeta, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(bint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, 0, a, b, 0, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy


## Here, I also want to explain the reasoning behind the relatively inefficient piece of code here. It was strictly speaking not necessary to 
## define new functions for the integrals of the uncensored case. They could have been implemented analogously to the Gaussian field case,
## namely that a single for-loop is removed in the function that is to be optimised, and that Delta is kept at 0. However, in the uncensored case 
## there are certain terms in the integral equations that drop out. For this reason I wanted to rewrite the integrals, since
## having these terms drop out in advance means less computational processes in total.



def uint_uncensored(t, xi, z, u, v, w, beta1, a, b, z1):
    insideLambW = (u**2)*np.exp((u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) )
    probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*probdist*((u**2) - lambertW(insideLambW))**2

def vint_uncensored(t, xi, z, u, v, w, beta1, a, b, z1):
    insideLambW = (u**2)*np.exp((u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) )
    probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*z*probdist*lambertW(insideLambW)

def wint_uncensored(t, xi, z, u, v, w, beta1, a, b, z1):
    insideLambW = (u**2)*np.exp((u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) )
    probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*xi*probdist*lambertW(insideLambW)

def beta1int_uncensored(t, xi, z, u, v, w, beta1, a, b, z1):
    insideLambW = (u**2)*np.exp((u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) )
    probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*z1*probdist*lambertW(insideLambW)

def aint_uncensored(t, xi, z, u, v, w, beta1, a, b, z1):
    insideLambW = (u**2)*np.exp((u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) )
    probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*probdist*((u**2) - lambertW(insideLambW))

def bint_uncensored(t, xi, z, u, v, w, beta1, a, b, z1):
    insideLambW = (u**2)*np.exp((u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) )
    probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*probdist*(np.log(t)*(u**2)*(b+1) + (1 - np.log(t)*(b+1))*lambertW(insideLambW))

## After the integral functions, the complete functions to be optimized for the uncensored case.

def zetafuncv_uncensored(v, u, w, beta1, a, b, eta):
    dummy = 0
    for i in [-1,1]:
        dummy += int.nquad(vint_uncensored, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_uncensored, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_uncensored, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_uncensored, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_uncensored, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_uncensored, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_uncensored, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/(2*v*(1 - 2*eta*(u**2)))

def zetafuncv_uncensored2(zeta, v, u, w, beta1, a, b, eta):
    dummy = 0
    for i in [-1,1]:
        dummy += int.nquad(vint_uncensored, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_uncensored, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_uncensored, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_uncensored, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_uncensored, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_uncensored, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_uncensored, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2 - zeta*v*(1 - 2*eta*(u**2))

def uoptimizer_uncensored(u, v, w, beta1, a, b, zeta, eta):
    dummy = 0
    for i in [-1,1]:
        dummy += int.nquad(uint_uncensored, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint_uncensored, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint_uncensored, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint_uncensored, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint_uncensored, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint_uncensored, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint_uncensored, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2 - zeta*(v**2)

def woptimizer_uncensored(w, u, v, beta1, a, b, zeta, eta):
    dummy = 0
    for i in [-1,1]:
        dummy += int.nquad(wint_uncensored, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint_uncensored, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint_uncensored, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint_uncensored, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint_uncensored, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint_uncensored, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint_uncensored, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2 + 2*eta*zeta*w*(u**2)

def beta1optimizer_uncensored(beta1, u, v, w, a, b, zeta, eta):
    dummy = 0
    for i in [-1,1]:
        dummy += int.nquad(beta1int_uncensored, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(beta1int_uncensored, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(beta1int_uncensored, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(beta1int_uncensored, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(beta1int_uncensored, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(beta1int_uncensored, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(beta1int_uncensored, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2 + 2*eta*zeta*beta1*(u**2)

def aoptimizer_uncensored(a, u, v, w, beta1, b, zeta, eta):
    dummy = 0
    for i in [-1,1]:
        dummy += int.nquad(aint_uncensored, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint_uncensored, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint_uncensored, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint_uncensored, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint_uncensored, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint_uncensored, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint_uncensored, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2

def boptimizer_uncensored(b, u, v, w, beta1, a, zeta, eta):
    dummy = 0
    for i in [-1,1]:
        dummy += int.nquad(bint_uncensored, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint_uncensored, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint_uncensored, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint_uncensored, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint_uncensored, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint_uncensored, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint_uncensored, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2
     

## For the skewed case the functions to be optimized also had to be written out again. The same integral functions are used as in the base case 
## of the regularized right-censored Cox model with an included non-Gaussian field, but due to the skewed distribution in z1 there are some 
## changes in the order parameter equations that require typing them out again.


def zetafuncv_skewed(v, u, w, beta1, a, b, eta, ac):
    dummy = 0
    for i in [-1,2]:
        for j in [0,1]:
            dummy += (2/3)*(1/np.abs(i))*int.nquad(vint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(vint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(vint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(vint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(vint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(vint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(vint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/(v*(1 - 2*eta*(u**2)))

def uoptimizer_skewed(u, v, w, beta1, a, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,2]:
        for j in [0,1]:
            dummy += (2/3)*(1/np.abs(i))*int.nquad(uint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(uint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(uint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(uint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(uint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(uint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(uint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy - zeta*(v**2)

def woptimizer_skewed(w, u, v, beta1, a, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,2]:
        for j in [0,1]:
            dummy += (2/3)*(1/np.abs(i))*int.nquad(wint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(wint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(wint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(wint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(wint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(wint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(wint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy - 2*eta*zeta*w*(u**2)

def beta1optimizer_skewed(beta1, u, v, w, a, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,2]:
        for j in [0,1]:
            dummy += (2/3)*(1/np.abs(i))*int.nquad(beta1int, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(beta1int, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(beta1int, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(beta1int, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(beta1int, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(beta1int, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(beta1int, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy - 2*eta*zeta*beta1*(u**2)

def aoptimizer_skewed(a, u, v, w, beta1, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,2]:
        for j in [0,1]:
            dummy += (2/3)*(1/np.abs(i))*int.nquad(aint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(aint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(aint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(aint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(aint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(aint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(aint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy

def boptimizer_skewed(b, u, v, w, beta1, a, zeta, eta, ac):
    dummy = 0
    for i in [-1,2]:
        for j in [0,1]:
            dummy += (2/3)*(1/np.abs(i))*int.nquad(bint, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(bint, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(bint, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(bint, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(bint, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(bint, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += (2/3)*(1/np.abs(i))*int.nquad(bint, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy

## For the integrals with the wrong inferred parametrization, the code could definitely have been more efficient. Had I set the hazard rates aside
## as separate functions in this code from the beginning, I could very easily have switched them out instead of defining a whole new integral function.
## In any case, I don't mind the repetition of code chunks all that much myself. However, it should be noted very clearly that it is suboptimal coding,
## and that more efficient options are available in terms of codebase.

def uint_wrongDist(t, xi, z, u, v, w, beta1, a, b, z1, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(t**2 + t**3 + t**4)*np.exp(truebeta1*z1 + S2*xi) -(ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = (2*t + 3*t**2 + 4*t**3)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*probdist*(Delta*(u**2) - lambertW(insideLambW))**2

def vint_wrongDist(t, xi, z, u, v, w, beta1, a, b, z1, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(t**2 + t**3 + t**4)*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = (2*t + 3*t**2 + 4*t**3)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*z*probdist*lambertW(insideLambW)

def wint_wrongDist(t, xi, z, u, v, w, beta1, a, b, z1, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(t**2 + t**3 + t**4)*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = (2*t + 3*t**2 + 4*t**3)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*xi*probdist*(Delta*(u**2) - lambertW(insideLambW))

def beta1int_wrongDist(t, xi, z, u, v, w, beta1, a, b, z1, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(t**2 + t**3 + t**4)*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = (2*t + 3*t**2 + 4*t**3)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*z1*probdist*(Delta*(u**2) - lambertW(insideLambW))

def aint_wrongDist(t, xi, z, u, v, w, beta1, a, b, z1, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(t**2 + t**3 + t**4)*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = (2*t + 3*t**2 + 4*t**3)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*probdist*(Delta*(u**2) - lambertW(insideLambW))

def bint_wrongDist(t, xi, z, u, v, w, beta1, a, b, z1, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(t**2 + t**3 + t**4)*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = (2*t + 3*t**2 + 4*t**3)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/(2*np.pi))*np.exp(-(1/2)*( z**2 + xi**2 ))*probdist*(np.log(t)*(Delta*(u**2) - lambertW(insideLambW))*(b+1) + lambertW(insideLambW))

## The functions to be optimized have to be redone as well for the 'wrong distribution' case, since the integrals have changed. Hence,
## scipy.integrate.nquad has to take a whole different function as its argument.

def zetafuncv_wrongDist(v, u, w, beta1, a, b, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(vint_wrongDist, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint_wrongDist, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint_wrongDist, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint_wrongDist, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint_wrongDist, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint_wrongDist, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint_wrongDist, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/(2*v*(1 - 2*eta*(u**2)))

def uoptimizer_wrongDist(u, v, w, beta1, a, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(uint_wrongDist, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(uint_wrongDist, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(uint_wrongDist, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(uint_wrongDist, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(uint_wrongDist, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(uint_wrongDist, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(uint_wrongDist, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2 - zeta*(v**2)

def voptimizer_wrongDist(v, u, w, beta1, a, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(vint_wrongDist, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint_wrongDist, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint_wrongDist, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint_wrongDist, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint_wrongDist, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint_wrongDist, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(vint_wrongDist, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2 + zeta*v*(1 - 2*eta*(u**2))

def woptimizer_wrongDist(w, u, v, beta1, a, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(wint_wrongDist, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(wint_wrongDist, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(wint_wrongDist, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(wint_wrongDist, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(wint_wrongDist, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(wint_wrongDist, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(wint_wrongDist, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2 - 2*eta*zeta*w*(u**2)

def beta1optimizer_wrongDist(beta1, u, v, w, a, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(beta1int_wrongDist, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(beta1int_wrongDist, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(beta1int_wrongDist, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(beta1int_wrongDist, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(beta1int_wrongDist, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(beta1int_wrongDist, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(beta1int_wrongDist, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2 - 2*eta*zeta*beta1*(u**2)

def aoptimizer_wrongDist(a, u, v, w, beta1, b, zeta, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(aint_wrongDist, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(aint_wrongDist, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(aint_wrongDist, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(aint_wrongDist, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(aint_wrongDist, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(aint_wrongDist, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(aint_wrongDist, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2

def boptimizer_wrongDist(b, u, v, w, beta1, a, zeta, eta, ac):
    dummy = 0
    for i in [-1,1]:
        for j in [0,1]:
            dummy += int.nquad(bint_wrongDist, ([0, 0.1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(bint_wrongDist, ([0.1, 0.5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(bint_wrongDist, ([0.5, 1], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(bint_wrongDist, ([1, 3], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(bint_wrongDist, ([3, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(bint_wrongDist, ([5, 10], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
            dummy += int.nquad(bint_wrongDist, ([10, 100], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, i, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/2

## 'Gaussianbeta1' refers to the case where the non-Gaussian field, whose interaction parameter is beta1, has a Gaussian distribution on its covariate z1. This
## is a definite change in the integrals that are to be solved, as there is suddenly an extra Gaussian measure. Hence, the integral functions are changed again for
## a new case.

def uint_Gaussianbeta1(t, xi, z, z1, u, v, w, beta1, a, b, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) -(ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/((2*np.pi)**(3/2)))*np.exp(-(1/2)*( z**2 + xi**2 + z1**2 ))*probdist*(Delta*(u**2) - lambertW(insideLambW))**2

def vint_Gaussianbeta1(t, xi, z, z1, u, v, w, beta1, a, b, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/((2*np.pi)**(3/2)))*np.exp(-(1/2)*( z**2 + xi**2 + z1**2 ))*z*probdist*lambertW(insideLambW)

def wint_Gaussianbeta1(t, xi, z, z1, u, v, w, beta1, a, b, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/((2*np.pi)**(3/2)))*np.exp(-(1/2)*( z**2 + xi**2 + z1**2 ))*xi*probdist*(Delta*(u**2) - lambertW(insideLambW))

def beta1int_Gaussianbeta1(t, xi, z, z1, u, v, w, beta1, a, b, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/((2*np.pi)**(3/2)))*np.exp(-(1/2)*( z**2 + xi**2 + z1**2 ))*z1*probdist*(Delta*(u**2) - lambertW(insideLambW))

def aint_Gaussianbeta1(t, xi, z, z1, u, v, w, beta1, a, b, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/((2*np.pi)**(3/2)))*np.exp(-(1/2)*( z**2 + xi**2 + z1**2 ))*probdist*(Delta*(u**2) - lambertW(insideLambW))

def bint_Gaussianbeta1(t, xi, z, z1, u, v, w, beta1, a, b, Delta, ac):
    insideLambW = (u**2)*np.exp(Delta*(u**2) + beta1*z1 + w*xi + v*z)*(a/(b+1))*(t**(b+1))
    exponent = np.exp(  -(a0/(b0 + 1))*(t**(b0 + 1))*np.exp(truebeta1*z1 + S2*xi) - (ac/(bc+1))*(t**(bc + 1)) )
    if Delta==0:
        probdist = ac*(t**bc)*exponent
    elif Delta == 1:
        probdist = a0*(t**b0)*np.exp(truebeta1*z1 + S2*xi)*exponent
    return (1/((2*np.pi)**(3/2)))*np.exp(-(1/2)*( z**2 + xi**2 + z1**2 ))*probdist*(np.log(t)*(Delta*(u**2) - lambertW(insideLambW))*(b+1) + lambertW(insideLambW))


## Of course, the functions that are to be optimised must then also be repeated. These equations took longer to optimize, so I removed some of the 
## manually introduced adaptiveness that I had incorporated for numerical stability. It matters less the further away you are from 0, and running the
## time integral to 50 turns out to be more than accurate enough. Note also that a fourth integral has now appeared, which slows down the process of 
## optimization significantly.

def zetafuncv_Gaussianbeta1(v, u, w, beta1, a, b, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(vint_Gaussianbeta1, ([0, 0.5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_Gaussianbeta1, ([0.5, 1], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_Gaussianbeta1, ([1, 5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_Gaussianbeta1, ([5, 50], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy/(v*(1 - 2*eta*(u**2)))

def uoptimizer_Gaussianbeta1(u, v, w, beta1, a, b, zeta, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(uint_Gaussianbeta1, ([0, 0.5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint_Gaussianbeta1, ([0.5, 1], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint_Gaussianbeta1, ([1, 5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(uint_Gaussianbeta1, ([5, 50], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy - zeta*(v**2)

def voptimizer_Gaussianbeta1(v, u, w, beta1, a, b, zeta, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(vint_Gaussianbeta1, ([0, 0.5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_Gaussianbeta1, ([0.5, 1], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_Gaussianbeta1, ([1, 5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(vint_Gaussianbeta1, ([5, 50], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy + zeta*v*(1 - 2*eta*(u**2))

def woptimizer_Gaussianbeta1(w, u, v, beta1, a, b, zeta, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(wint_Gaussianbeta1, ([0, 0.5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint_Gaussianbeta1, ([0.5, 1], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint_Gaussianbeta1, ([1, 5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(wint_Gaussianbeta1, ([5, 50], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy - 2*eta*zeta*w*(u**2)

def beta1optimizer_Gaussianbeta1(beta1, u, v, w, a, b, zeta, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(beta1int_Gaussianbeta1, ([0, 0.5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(beta1int_Gaussianbeta1, ([0.5, 1], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(beta1int_Gaussianbeta1, ([1, 5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(beta1int_Gaussianbeta1, ([5, 50], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy - 2*eta*zeta*beta1*(u**2)

def aoptimizer_Gaussianbeta1(a, u, v, w, beta1, b, zeta, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(aint_Gaussianbeta1, ([0, 0.5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint_Gaussianbeta1, ([0.5, 1], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint_Gaussianbeta1, ([1, 5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(aint_Gaussianbeta1, ([5, 50], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy

def boptimizer_Gaussianbeta1(b, u, v, w, beta1, a, zeta, eta, ac):
    dummy = 0
    for j in [0,1]:
        dummy += int.nquad(bint_Gaussianbeta1, ([0, 0.5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint_Gaussianbeta1, ([0.5, 1], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint_Gaussianbeta1, ([1, 5], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
        dummy += int.nquad(bint_Gaussianbeta1, ([5, 50], [-5, 5], [-5, 5], [-5, 5]), args=(u, v, w, beta1, a, b, j, ac), opts={'limit': 1000000, 'epsrel': 1.1})[0]
    return dummy



## Now we come to the 'Runner' functions. Each Runner function takes a scenario and works out the full behaviour of the system parameters as a function of zeta,
## for a given value of eta (regularization parameter) and a constant censoring hazard ac. I will place comments on this Runner function for the base case with
## a non-Gaussian field, and not for the others. This is because they all essentially work the same, but just for the different cases.
## Since the different cases have their own integral and optimization functions, they get their own Runners, as the Runners refer to these functions.


def Runner_nonGaussian(eta, ac):
    ## Each Runner starts with established starting values. These are (almost) always values that are close to the true values, making the first few values of 
    ## zeta quick to compute. After each value of zeta, it takes the final parameter values of the previous value of zeta as the starting values for
    ## the next value of zeta. This is done for two reasons: first, it saves running time. Second, it is essential to the stability of the code
    ## (especially when using Newton-Raphson) that your starting values aren't too extremely far away from the values you need to obtain.
    ## They don't have to be close per se, but if you start them all out relatively low for each value of zeta, you're going to have problems for higher values of zeta.
    itcounter = 1
    u_old = 0.01
    w_old = 0.99*S2
    beta1_old = 0.99*truebeta1
    a_old = 0.99*a0
    b_old = 0.99*b0
    zeta_old = 0.00001
    ## As stated before, v is varied and zeta is calculated. Hence, we must perform our calculations based on a selection of v-values that provide us with a
    ## suitable range of outcomes in zeta. The values below provide this. Note that the values are different for eta = 0.03. For that regularization value,
    ## the regularization becomes sufficiently strong that higher values of v are not reached. Hence, we take a finer grid of values up to v=3.
    if eta==0:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    elif eta==0.01:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    else:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.75, 2.0, 2.25, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0])
    results = []
    ## The following part is the same as with the previous test code, except it goes past all consecutive values of v. Furthermore, it contains exceptions:
    ## when the code crashes, for whatever reason, you want the results you have up until that point to still be passed on. Even if the code then grows unstable
    ## for high values of zeta, which is known to occur in select cases, you are assured that you have suitable results for further analysis.
    try:
        for v in v_values:
            v_old = v
            err = 1
            while(err > 0.04):
                print("This is iteration", itcounter)
                print(zeta_old, u_old, v_old, w_old, beta1_old, a_old, b_old)
                itcounter += 1
                print("The error is currently", err)
                u_new = spo.newton(uoptimizer, u_old, args=(v_old, w_old, beta1_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("u has been updated!")
                #v_new = spo.newton(opeqv, v_old, args=(zeta_old, g_old, f_old, u_old, w_old, beta1_old, a_old, b_old, z_vals, xi_vals, times, eta), tol=1.0e-5, maxiter=100)
                #print("v has been updated!")
                w_new = spo.newton(woptimizer, w_old, args=(u_old, v_old, beta1_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("w has been updated!")
                beta1_new = spo.newton(beta1optimizer, beta1_old, args=(u_old, v_old, w_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("beta1 has been updated!")
                a_new = spo.newton(aoptimizer, a_old, args=(u_old, v_old, w_old, beta1_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("a has been updated!")
                b_new = spo.newton(boptimizer, b_old, args=(u_old, v_old, w_old, beta1_old, a_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("b has been updated!")
                zeta_new = zetafuncv(v_old, u_new, w_new, beta1_new, a_new, b_new, eta, ac)
                print("zeta has been updated!")

                err = np.max([np.abs(u_new - u_old), 2*np.abs(zeta_new - zeta_old), np.abs(beta1_new - beta1_old), np.abs(w_new - w_old), np.abs(a_new - a_old), np.abs(b_new - b_old)])
                u_old = u_new
                zeta_old = zeta_new
                #v_old = v_new
                w_old = w_new
                beta1_old = beta1_new
                a_old = a_new
                b_old = b_new
            
            print("v:", v_old)
            print("The value of u is", u_new)
            #print("The value of v is", v_new)
            print("The value of w is", w_new, "and the deviation of w from S2 =", S2, "is", np.abs(w_new - S2))
            print("The value of beta1 is", beta1_new, "and its deviation from the true value is", np.abs(beta1_new - truebeta1))
            print("The value of a is", a_new, "and its deviation from the true value is", np.abs(a_new - a0))
            print("The value of b is", b_new, "and its deviation from the true value is", np.abs(b_new - b0))
            print("The value of zeta for these values is given by zeta =", zeta_new)
            print("The L2-regularization constant eta is given by", eta)
            results.append([zeta_new, u_new, v_old, w_new/S2, beta1_new/truebeta1, a_new, b_new])
            itcounter = 1
        ## The Runner returns an array that contains the full spectrum of behaviour of the parameters as functions of zeta.
        return np.array(results)
    ## Warnings are caught for an iterative process that doesn't converge, as well as integrals that take too long for the computer to compute.
    except (RuntimeWarning, RuntimeError, int.IntegrationWarning):
        print("Warning!")
        return np.array(results)

## The runner for the aforementioned case 'Gaussianbeta1', i.e. the case where the covariate of the non-Gaussian field has a Gaussian distribution.
def Runner_Gaussianbeta1(eta, ac):
    itcounter = 1
    u_old = 0.01
    w_old = 0.99*S2
    beta1_old = 0.99*truebeta1
    a_old = 0.99*a0
    b_old = 0.99*b0
    zeta_old = 0.00001
    #v_values = np.append(np.array([0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0]), np.arange(10, 21, 2))
    if eta==0:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    elif eta==0.01:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    else:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.75, 2.0, 2.25, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0])
    results = []
    try:
        for v in v_values:
            v_old = v
            err = 1
            while(err > 0.04):
                print("This is iteration", itcounter)
                print(zeta_old, u_old, v_old, w_old, beta1_old, a_old, b_old)
                itcounter += 1
                print("The error is currently", err)
                u_new = spo.newton(uoptimizer_Gaussianbeta1, u_old, args=(v_old, w_old, beta1_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("u has been updated!")
                #v_new = spo.newton(opeqv, v_old, args=(zeta_old, g_old, f_old, u_old, w_old, beta1_old, a_old, b_old, z_vals, xi_vals, times, eta), tol=1.0e-5, maxiter=100)
                #print("v has been updated!")
                w_new = spo.newton(woptimizer_Gaussianbeta1, w_old, args=(u_old, v_old, beta1_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("w has been updated!")
                beta1_new = spo.newton(beta1optimizer_Gaussianbeta1, beta1_old, args=(u_old, v_old, w_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("beta1 has been updated!")
                a_new = spo.newton(aoptimizer_Gaussianbeta1, a_old, args=(u_old, v_old, w_old, beta1_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("a has been updated!")
                b_new = spo.newton(boptimizer_Gaussianbeta1, b_old, args=(u_old, v_old, w_old, beta1_old, a_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("b has been updated!")
                zeta_new = zetafuncv_Gaussianbeta1(v_old, u_new, w_new, beta1_new, a_new, b_new, eta, ac)
                print("zeta has been updated!")

                err = np.max([np.abs(u_new - u_old), 2*np.abs(zeta_new - zeta_old), np.abs(beta1_new - beta1_old), np.abs(w_new - w_old), np.abs(a_new - a_old), np.abs(b_new - b_old)])
                u_old = u_new
                zeta_old = zeta_new
                #v_old = v_new
                w_old = w_new
                beta1_old = beta1_new
                a_old = a_new
                b_old = b_new
            
            print("v:", v_old)
            print("The value of u is", u_new)
            #print("The value of v is", v_new)
            print("The value of w is", w_new, "and the deviation of w from S2 =", S2, "is", np.abs(w_new - S2))
            print("The value of beta1 is", beta1_new, "and its deviation from the true value is", np.abs(beta1_new - truebeta1))
            print("The value of a is", a_new, "and its deviation from the true value is", np.abs(a_new - a0))
            print("The value of b is", b_new, "and its deviation from the true value is", np.abs(b_new - b0))
            print("The value of zeta for these values is given by zeta =", zeta_new)
            print("The L2-regularization constant eta is given by", eta)
            results.append([zeta_new, u_new, v_old, w_new/S2, beta1_new/truebeta1, a_new, b_new])
            itcounter = 1
        return np.array(results)
            
    except (RuntimeWarning, RuntimeError, int.IntegrationWarning):
        print("Warning!")
        return np.array(results)

## The Runner for the case without the non-Gaussian field.
def Runner_Gaussian(eta, ac):
    itcounter = 1
    u_old = 0.01
    w_old = 0.99*S2
    a_old = 0.99*a0
    b_old = 0.99*b0
    zeta_old = 0.00001
    #v_values = np.append(np.array([0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0]), np.arange(10, 21, 2))
    if eta==0:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    elif eta==0.01:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    else:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.75, 2.0, 2.25, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0])
    results = []
    try:
        for v in v_values:
            v_old = v
            err = 1
            while(err > 0.04):
                print("This is iteration", itcounter)
                print(zeta_old, u_old, v_old, w_old, a_old, b_old)
                itcounter += 1
                print("The error is currently", err)
                u_new = spo.newton(uoptimizer_Gaussian, u_old, args=(v_old, w_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("u has been updated!")
                #v_new = spo.newton(opeqv, v_old, args=(zeta_old, g_old, f_old, u_old, w_old, beta1_old, a_old, b_old, z_vals, xi_vals, times, eta), tol=1.0e-5, maxiter=100)
                #print("v has been updated!")
                w_new = spo.newton(woptimizer_Gaussian, w_old, args=(u_old, v_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("w has been updated!")
                a_new = spo.newton(aoptimizer_Gaussian, a_old, args=(u_old, v_old, w_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("a has been updated!")
                b_new = spo.newton(boptimizer_Gaussian, b_old, args=(u_old, v_old, w_old, a_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("b has been updated!")
                zeta_new = zetafuncv_Gaussian(v_old, u_new, w_new, a_new, b_new, eta, ac)
                print("zeta has been updated!")

                err = np.max([np.abs(u_new - u_old), 2*np.abs(zeta_new - zeta_old), np.abs(w_new - w_old), np.abs(a_new - a_old), np.abs(b_new - b_old)])
                u_old = u_new
                zeta_old = zeta_new
                #v_old = v_new
                w_old = w_new
                a_old = a_new
                b_old = b_new
            
            print("v:", v_old)
            print("The value of u is", u_new)
            #print("The value of v is", v_new)
            print("The value of w is", w_new, "and the deviation of w from S2 =", S2, "is", np.abs(w_new - S2))
            print("The value of a is", a_new, "and its deviation from the true value is", np.abs(a_new - a0))
            print("The value of b is", b_new, "and its deviation from the true value is", np.abs(b_new - b0))
            print("The value of zeta for these values is given by zeta =", zeta_new)
            print("The L2-regularization constant eta is given by", eta)
            results.append([zeta_new, u_new, v_old, w_new/S2, a_new, b_new])
            itcounter = 1
        return np.array(results)
            
    except (RuntimeWarning, RuntimeError, int.IntegrationWarning):
        print("Warning!")
        return np.array(results)


## The Runner for the case where z1, the non-Gaussian field covariate, has a skewed probability distribution.
def Runner_Skewed(eta, ac):
    itcounter = 1
    u_old = 0.01
    w_old = 0.99*S2
    beta1_old = 0.99*truebeta1
    a_old = 0.99*a0
    b_old = 0.99*b0
    zeta_old = 0.00001
    #v_values = np.append(np.array([0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0]), np.arange(10, 21, 2))
    if eta==0:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    elif eta==0.01:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    else:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.75, 2.0, 2.25, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0])
    results = []
    try:
        for v in v_values:
            v_old = v
            err = 1
            while(err > 0.04):
                print("This is iteration", itcounter)
                print(zeta_old, u_old, v_old, w_old, beta1_old, a_old, b_old)
                itcounter += 1
                print("The error is currently", err)
                u_new = spo.newton(uoptimizer_skewed, u_old, args=(v_old, w_old, beta1_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("u has been updated!")
                #v_new = spo.newton(opeqv, v_old, args=(zeta_old, g_old, f_old, u_old, w_old, beta1_old, a_old, b_old, z_vals, xi_vals, times, eta), tol=1.0e-5, maxiter=100)
                #print("v has been updated!")
                w_new = spo.newton(woptimizer_skewed, w_old, args=(u_old, v_old, beta1_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("w has been updated!")
                beta1_new = spo.newton(beta1optimizer_skewed, beta1_old, args=(u_old, v_old, w_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("beta1 has been updated!")
                a_new = spo.newton(aoptimizer_skewed, a_old, args=(u_old, v_old, w_old, beta1_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("a has been updated!")
                b_new = spo.newton(boptimizer_skewed, b_old, args=(u_old, v_old, w_old, beta1_old, a_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("b has been updated!")
                zeta_new = zetafuncv_skewed(v_old, u_new, w_new, beta1_new, a_new, b_new, eta, ac)
                print("zeta has been updated!")

                err = np.max([np.abs(u_new - u_old), 2*np.abs(zeta_new - zeta_old), np.abs(beta1_new - beta1_old), np.abs(w_new - w_old), np.abs(a_new - a_old), np.abs(b_new - b_old)])
                u_old = u_new
                zeta_old = zeta_new
                #v_old = v_new
                w_old = w_new
                beta1_old = beta1_new
                a_old = a_new
                b_old = b_new
            
            print("v:", v_old)
            print("The value of u is", u_new)
            #print("The value of v is", v_new)
            print("The value of w is", w_new, "and the deviation of w from S2 =", S2, "is", np.abs(w_new - S2))
            print("The value of beta1 is", beta1_new, "and its deviation from the true value is", np.abs(beta1_new - truebeta1))
            print("The value of a is", a_new, "and its deviation from the true value is", np.abs(a_new - a0))
            print("The value of b is", b_new, "and its deviation from the true value is", np.abs(b_new - b0))
            print("The value of zeta for these values is given by zeta =", zeta_new)
            print("The L2-regularization constant eta is given by", eta)
            results.append([zeta_new, u_new, v_old, w_new/S2, beta1_new/truebeta1, a_new, b_new])
            itcounter = 1
        return np.array(results)
            
    except (RuntimeWarning, RuntimeError, int.IntegrationWarning):
        print("Warning!")
        return np.array(results)

## The Runner for the case where no censoring is implemented.
def Runner_Uncensored(eta):
    itcounter = 1
    u_old = 0.01
    beta1_old = 0.99*truebeta1
    w_old = 0.99*S2
    a_old = 0.99*a0
    b_old = 0.99*b0
    zeta_old = 0.00001
    #v_values = np.append(np.array([0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0]), np.arange(10, 21, 2))
    if eta==0:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    elif eta==0.01:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    else:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.75, 2.0, 2.25, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0])
    results = []
    try:
        for v in v_values:
            v_old = v
            err = 1
            while(err > 0.04):
                print("This is iteration", itcounter)
                print(zeta_old, u_old, v_old, w_old, beta1_old, a_old, b_old)
                itcounter += 1
                print("The error is currently", err)
                u_new = spo.newton(uoptimizer_uncensored, u_old, args=(v_old, w_old, beta1_old, a_old, b_old, zeta_old, eta), tol=1.0e-5, maxiter=100)
                print("u has been updated!")
                #v_new = spo.newton(opeqv, v_old, args=(zeta_old, g_old, f_old, u_old, w_old, beta1_old, a_old, b_old, z_vals, xi_vals, times, eta), tol=1.0e-5, maxiter=100)
                #print("v has been updated!")
                w_new = spo.newton(woptimizer_uncensored, w_old, args=(u_old, v_old, beta1_old, a_old, b_old, zeta_old, eta), tol=1.0e-5, maxiter=100)
                print("w has been updated!")
                beta1_new = spo.newton(beta1optimizer_uncensored, beta1_old, args=(u_old, v_old, w_old, a_old, b_old, zeta_old, eta), tol=1.0e-5, maxiter=100)
                print("beta1 has been updated!")
                a_new = spo.newton(aoptimizer_uncensored, a_old, args=(u_old, v_old, w_old, beta1_old, b_old, zeta_old, eta), tol=1.0e-5, maxiter=100)
                print("a has been updated!")
                b_new = spo.newton(boptimizer_uncensored, b_old, args=(u_old, v_old, w_old, beta1_old, a_old, zeta_old, eta), tol=1.0e-5, maxiter=100)
                print("b has been updated!")
                zeta_new = zetafuncv_uncensored(v_old, u_new, w_new, beta1_new, a_new, b_new, eta)
                #zeta_new = spo.newton(zetafuncv_uncensored2, zeta_old, args=(v_old, u_old, w_old, beta1_old, a_old, b_old, eta), tol=1.0e-5, maxiter=100)
                print("zeta has been updated!")

                err = np.max([np.abs(u_new - u_old), 2*np.abs(zeta_new - zeta_old), np.abs(w_new - w_old), np.abs(beta1_new - beta1_old), np.abs(a_new - a_old), np.abs(b_new - b_old)])
                u_old = u_new
                zeta_old = zeta_new
                #v_old = v_new
                w_old = w_new
                beta1_old = beta1_new
                a_old = a_new
                b_old = b_new
            
            print("v:", v_old)
            print("The value of u is", u_new)
            #print("The value of v is", v_new)
            print("The value of w is", w_new, "and the deviation of w from S2 =", S2, "is", np.abs(w_new - S2))
            print("The value of beta1 is", beta1_new, "and the deviation from truebeta1 = ", truebeta1, "is", np.abs(beta1_new - truebeta1))
            print("The value of a is", a_new, "and its deviation from the true value is", np.abs(a_new - a0))
            print("The value of b is", b_new, "and its deviation from the true value is", np.abs(b_new - b0))
            print("The value of zeta for these values is given by zeta =", zeta_new)
            print("The L2-regularization constant eta is given by", eta)
            results.append([zeta_new, u_new, v_old, w_new/S2, beta1_new/truebeta1, a_new, b_new])
            itcounter = 1
        return np.array(results)
            
    except (RuntimeWarning, RuntimeError, int.IntegrationWarning):
        print("Warning!")
        return np.array(results)

## The Runner for the case where the wrong parametrized hazard rate is used for inference.
def Runner_wrongDist(eta, ac):
    itcounter = 1
    u_old = 0.01
    w_old = 0.99*S2
    beta1_old = 0.99*truebeta1
    a_old = 0.99*a0
    b_old = 0.99*b0
    zeta_old = 0.00001
    #v_values = np.append(np.array([0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0]), np.arange(10, 21, 2))
    if eta==0:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    elif eta==0.01:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0])
    else:
        v_values = np.array([0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.75, 2.0, 2.25, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0])
    results = []
    try:
        for v in v_values:
            v_old = v
            err = 1
            while(err > 0.04):
                print("This is iteration", itcounter)
                print(zeta_old, u_old, v_old, w_old, beta1_old, a_old, b_old)
                itcounter += 1
                print("The error is currently", err)
                u_new = spo.newton(uoptimizer_wrongDist, u_old, args=(v_old, w_old, beta1_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("u has been updated!")
                #v_new = spo.newton(opeqv, v_old, args=(zeta_old, g_old, f_old, u_old, w_old, beta1_old, a_old, b_old, z_vals, xi_vals, times, eta), tol=1.0e-5, maxiter=100)
                #print("v has been updated!")
                w_new = spo.newton(woptimizer_wrongDist, w_old, args=(u_old, v_old, beta1_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("w has been updated!")
                beta1_new = spo.newton(beta1optimizer_wrongDist, beta1_old, args=(u_old, v_old, w_old, a_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("beta1 has been updated!")
                a_new = spo.newton(aoptimizer_wrongDist, a_old, args=(u_old, v_old, w_old, beta1_old, b_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("a has been updated!")
                b_new = spo.newton(boptimizer_wrongDist, b_old, args=(u_old, v_old, w_old, beta1_old, a_old, zeta_old, eta, ac), tol=1.0e-5, maxiter=100)
                print("b has been updated!")
                zeta_new = zetafuncv_wrongDist(v_old, u_new, w_new, beta1_new, a_new, b_new, eta, ac)
                print("zeta has been updated!")

                err = np.max([np.abs(u_new - u_old), 2*np.abs(zeta_new - zeta_old), np.abs(beta1_new - beta1_old), np.abs(w_new - w_old), np.abs(a_new - a_old), np.abs(b_new - b_old)])
                u_old = u_new
                zeta_old = zeta_new
                #v_old = v_new
                w_old = w_new
                beta1_old = beta1_new
                a_old = a_new
                b_old = b_new
            
            print("v:", v_old)
            print("The value of u is", u_new)
            #print("The value of v is", v_new)
            print("The value of w is", w_new, "and the deviation of w from S2 =", S2, "is", np.abs(w_new - S2))
            print("The value of beta1 is", beta1_new, "and its deviation from the true value is", np.abs(beta1_new - truebeta1))
            print("The value of a is", a_new, "and its deviation from the true value is", np.abs(a_new - a0))
            print("The value of b is", b_new, "and its deviation from the true value is", np.abs(b_new - b0))
            print("The value of zeta for these values is given by zeta =", zeta_new)
            print("The L2-regularization constant eta is given by", eta)
            results.append([zeta_new, u_new, v_old, w_new/S2, beta1_new/truebeta1, a_new, b_new])
            itcounter = 1
        return np.array(results)
            
    except (RuntimeWarning, RuntimeError, int.IntegrationWarning):
        print("Warning!")
        return np.array(results)
    
## Next up are the last two functions, whose function I will broadly sketch here. They hardly require any further comments to specify what they do internally:
## the plotters run Runners for different cases and with different base parameters. They capture these in lists, which are then used to plot the different cases
## (with different accompanying parameters) against each other. Each specific parameter is in a specific row or column in the lists, which can be used to
## conveniently and efficiently call plot-functions. This does require some mental bookkeeping though.



def plotter():
    ac = 0.1
    eta_vals = [0, 0.01, 0.03]
    results_diffEta_nG = []
    results_diffEta_G = []
    results_diffEta_Gaussianbeta1 = []
    results_uncensored = []
    results_skewed = []
    results_wrongDist = []

    results_diffEta_Gaussianbeta1.append(Runner_Gaussianbeta1(eta_vals[1], ac))

    results_diffEta_G.append(Runner_Gaussian(eta_vals[0], ac))
    results_diffEta_G.append(Runner_Gaussian(eta_vals[1], ac))

    ## Gaussian z1 vs. pure Gaussian field (no z1)
    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,1], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,1], label='$\\eta$=0.01, w/o $z_1$', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetaGGbeta1.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,2], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,2], label='$\\eta$=0.01, w/o $z_1$', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetaGGbeta1.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,3], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,3], label='$\\eta$=0.01, w/o $z_1$', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetaGGbeta1.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,5], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,4], label='$\\eta$=0.01, w/o $z_1$', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetaGGbeta1.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,6], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,5], label='$\\eta$=0.01, w/o $z_1$', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetaGGbeta1.png')
    plt.clf()

    ## Plotting w/S2 and beta1/truebeta1 together as a function of zeta, with Gaussian distribution for z1
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,4], label='$\\eta$=0.01, $\\beta_1$', color='g')
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,3], label='$\\eta$=0.01, $w/S_2$', color='r')
    plt.xlabel(chr(950))
    plt.title('$w/S_2 \\text{ vs. } \\beta_1/\\beta^0_1$, Gaussian distribution of $z_1$')
    plt.legend(loc='best')
    plt.savefig('wS2beta1zetaGbeta1.png')
    plt.clf()



    results_diffEta_nG.append(Runner_nonGaussian(eta_vals[0], ac))
    results_diffEta_nG.append(Runner_nonGaussian(eta_vals[1], ac))

    ## The Gaussian model with and without regularization versus the model where z1 is chosen to have a Gaussian distribution and a non-Gaussian distribution
    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,1], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,1], label='$\\eta$=0.01, w/o $z_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,1], label='$\\eta$=0.01, non-Gaussian $z_1$', color='b')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetaGnGGbeta1.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,2], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,2], label='$\\eta$=0.01, w/o $z_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,2], label='$\\eta$=0.01, non-Gaussian $z_1$', color='b')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetaGnGGbeta1.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,3], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,3], label='$\\eta$=0.01, w/o $z_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,3], label='$\\eta$=0.01, non-Gaussian $z_1$', color='b')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetaGnGGbeta1.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,5], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,4], label='$\\eta$=0.01, w/o $z_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,5], label='$\\eta$=0.01, non-Gaussian $z_1$', color='b')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetaGnGGbeta1.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,6], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,5], label='$\\eta$=0.01, w/o $z_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,6], label='$\\eta$=0.01, non-Gaussian $z_1$', color='b')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetaGnGGbeta1.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta, with Gaussian and non-Gaussian variants of z1
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,4], label='$\\eta$=0.01, Gaussian $z_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,4], label='$\\eta$=0.01, non-Gaussian $z_1$', color='b')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetaGbeta1nG.png')
    plt.clf()


    ## Gaussian z1 vs. non-Gaussian z1
    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,1], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,1], label='$\\eta$=0.01, non-Gaussian $z_1$', color='b')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetanGGbeta1.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,2], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,2], label='$\\eta$=0.01, non-Gaussian $z_1$', color='b')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetanGGbeta1.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,3], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,3], label='$\\eta$=0.01, non-Gaussian $z_1$', color='b')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetanGGbeta1.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,5], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,5], label='$\\eta$=0.01, non-Gaussian $z_1$', color='b')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetanGGbeta1.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_Gaussianbeta1[0][:,0], results_diffEta_Gaussianbeta1[0][:,6], label='$\\eta$=0.01, w/ Gaussian $z_1$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,6], label='$\\eta$=0.01, non-Gaussian $z_1$', color='b')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetanGGbeta1.png')
    plt.clf()


    results_diffEta_nG.append(Runner_nonGaussian(eta_vals[2], ac))


    ## Lastly, plots are made for the scenario (regularized, non-Gaussian, censored) where the wrong parametrized form is chosen for the inferred distribution

    results_wrongDist.append(Runner_wrongDist(eta_vals[0], ac))
    results_wrongDist.append(Runner_wrongDist(eta_vals[1], ac))
    results_wrongDist.append(Runner_wrongDist(eta_vals[2], ac))

    ## Plotting u as a function of zeta
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,1], label='$\\eta$=0', color='r')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,1], label='$\\eta$=0.01', color='b')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,1], label='$\\eta$=0.03', color='c')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetawrongDist.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,2], label='$\\eta$=0', color='r')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,2], label='$\\eta$=0.01', color='b')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,2], label='$\\eta$=0.03', color='c')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetawrongDist.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,3], label='$\\eta$=0', color='r')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,3], label='$\\eta$=0.01', color='b')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,3], label='$\\eta$=0.03', color='c')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetawrongDist.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,4], label='$\\eta$=0', color='r')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,4], label='$\\eta$=0.01', color='b')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,4], label='$\\eta$=0.03', color='c')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetawrongDist.png')
    plt.clf()

    ## Plotting w/S2 and beta1/truebeta1 together as a function of zeta, with a wrong parametrized form of the hazard rate
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,3], label='$\\eta$=0, $w/S_2$', color='r')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,3], label='$\\eta$=0.01, $w/S_2$', color='b')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,3], label='$\\eta$=0.03, $w/S_2$', color='c')
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,4], label='$\\eta$=0, $\\beta_1$', color='g')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,4], label='$\\eta$=0.01, $\\beta_1$', color='m')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,4], label='$\\eta$=0.03, $\\beta_1$', color='y')
    plt.xlabel(chr(950))
    plt.title('$w/S_2 \\text{ vs. } \\beta_1/\\beta^0_1$, wrong parametrized $\\lambda$')
    plt.legend(loc='best')
    plt.savefig('wS2beta1zetawrongDist.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,5], label='$\\eta$=0', color='r')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,5], label='$\\eta$=0.01', color='b')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,5], label='$\\eta$=0.03', color='c')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetawrongDist.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,6], label='$\\eta$=0', color='r')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,6], label='$\\eta$=0.01', color='b')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,6], label='$\\eta$=0.03', color='c')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetawrongDist.png')
    plt.clf()

    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,1], label='$\\eta$=0, right $\\lambda$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,1], label='$\\eta$=0.01, right $\\lambda$', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,1], label='$\\eta$=0.03, right $\\lambda$', color='m')
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,1], label='$\\eta$=0, wrong $\\lambda$', color='g')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,1], label='$\\eta$=0.01, wrong $\\lambda$', color='c')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,1], label='$\\eta$=0.03, wrong $\\lambda$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetawrongDistnGcomp.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,2], label='$\\eta$=0, right $\\lambda$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,2], label='$\\eta$=0.01, right $\\lambda$', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,2], label='$\\eta$=0.03, right $\\lambda$', color='m')
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,2], label='$\\eta$=0, wrong $\\lambda$', color='g')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,2], label='$\\eta$=0.01, wrong $\\lambda$', color='c')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,2], label='$\\eta$=0.03, wrong $\\lambda$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetawrongDistnGcomp.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, right $\\lambda$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,3], label='$\\eta$=0.01, right $\\lambda$', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,3], label='$\\eta$=0.03, right $\\lambda$', color='m')
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,3], label='$\\eta$=0, wrong $\\lambda$', color='g')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,3], label='$\\eta$=0.01, wrong $\\lambda$', color='c')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,3], label='$\\eta$=0.03, wrong $\\lambda$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetawrongDistnGcomp.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,4], label='$\\eta$=0, right $\\lambda$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,4], label='$\\eta$=0.01, right $\\lambda$', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,4], label='$\\eta$=0.03, right $\\lambda$', color='m')
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,4], label='$\\eta$=0, wrong $\\lambda$', color='g')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,4], label='$\\eta$=0.01, wrong $\\lambda$', color='c')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,4], label='$\\eta$=0.03, wrong $\\lambda$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetawrongDistnGcomp.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,5], label='$\\eta$=0, right $\\lambda$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,5], label='$\\eta$=0.01, right $\\lambda$', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,5], label='$\\eta$=0.03, right $\\lambda$', color='m')
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,5], label='$\\eta$=0, wrong $\\lambda$', color='g')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,5], label='$\\eta$=0.01, wrong $\\lambda$', color='c')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,5], label='$\\eta$=0.03, wrong $\\lambda$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetawrongDistnGcomp.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,6], label='$\\eta$=0, right $\\lambda$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,6], label='$\\eta$=0.01, right $\\lambda$', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,6], label='$\\eta$=0.03, right $\\lambda$', color='m')
    plt.plot(results_wrongDist[0][:,0], results_wrongDist[0][:,6], label='$\\eta$=0, wrong $\\lambda$', color='g')
    plt.plot(results_wrongDist[1][:,0], results_wrongDist[1][:,6], label='$\\eta$=0.01, wrong $\\lambda$', color='c')
    plt.plot(results_wrongDist[2][:,0], results_wrongDist[2][:,6], label='$\\eta$=0.03, wrong $\\lambda$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetawrongDistnGcomp.png')
    plt.clf()



    results_diffEta_G.append(Runner_Gaussian(eta_vals[2], ac))

    ## non-Gaussian models with and without regularization
    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,1], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,1], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,1], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetanG.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,2], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,2], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,2], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetanG.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,3], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,3], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetanG.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,4], label='$\\eta$=0', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,4], label='$\\eta$=0.01', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,4], label='$\\eta$=0.03', color='c')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetanG.png')
    plt.clf()

    ## Plotting w/S2 and beta1/truebeta1 together as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,4], label='$\\eta$=0, $\\beta_1$', color='r')
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, $w/S_2$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,4], label='$\\eta$=0.01, $\\beta_1$', color='b')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,3], label='$\\eta$=0.01, $w/S_2$', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,4], label='$\\eta$=0.03, $\\beta_1$', color='c')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,3], label='$\\eta$=0.03, $w/S_2$', color='y')
    plt.xlabel(chr(950))
    plt.title('$w/S_2 \\text{ vs. } \\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('wS2beta1zetanG.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,5], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,5], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,5], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetanG.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,6], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,6], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,6], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetanG.png')
    plt.clf()

    ## Gaussian and non-Gaussian models with and without regularization
    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,1], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,1], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,1], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,1], label='$\\eta$=0.01, w/o $\\beta_1$', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,1], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.plot(results_diffEta_G[2][:,0], results_diffEta_G[2][:,1], label='$\\eta$=0.03, w/o $\\beta_1$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetaGnG.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,2], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,2], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,2], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,2], label='$\\eta$=0.01, w/o $\\beta_1$', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,2], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.plot(results_diffEta_G[2][:,0], results_diffEta_G[2][:,2], label='$\\eta$=0.03, w/o $\\beta_1$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetaGnG.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,3], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,3], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,3], label='$\\eta$=0.01, w/o $\\beta_1$', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,3], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.plot(results_diffEta_G[2][:,0], results_diffEta_G[2][:,3], label='$\\eta$=0.03, w/o $\\beta_1$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetaGnG.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,5], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,4], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,5], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,4], label='$\\eta$=0.01, w/o $\\beta_1$', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,5], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.plot(results_diffEta_G[2][:,0], results_diffEta_G[2][:,4], label='$\\eta$=0.03, w/o $\\beta_1$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetaGnG.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,6], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,5], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,6], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,5], label='$\\eta$=0.01, w/o $\\beta_1$', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,6], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.plot(results_diffEta_G[2][:,0], results_diffEta_G[2][:,5], label='$\\eta$=0.03, w/o $\\beta_1$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetaGnG.png')
    plt.clf()


    vdata, vdata_vars, wS2data, wS2data_vars, beta1data, beta1data_vars, adata, adata_vars, bdata, bdata_vars, zetadata = dgCC.Program(a_start, b_start, beta1_start, beta2_start, eta_vals[0])

    ## Plotting the unregularized non-Gaussian censored model together with results from synthetic data (with corresponding error bars) (eta = 0)
    ## Plotting u as a function of zeta

    ## Plotting v as a function of zeta
    plt.plot([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]], results_diffEta_nG[0][:,2][0:len([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]])], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, vdata, vdata_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetawithsynthdata.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]], results_diffEta_nG[0][:,3][0:len([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]])], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, wS2data, wS2data_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetawithsynthdata.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta
    plt.plot([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]], results_diffEta_nG[0][:,4][0:len([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]])], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, beta1data, beta1data_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetawithsynthdata.png')
    plt.clf()

    ## Plotting w/S2 and beta1/truebeta1 together as a function of zeta for eta=0
    plt.plot([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]], results_diffEta_nG[0][:,3][0:len([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]])], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, wS2data, wS2data_vars, linestyle='None', marker='.', label='Synthetic Data $w/S_2$')
    plt.plot([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]], results_diffEta_nG[0][:,4][0:len([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]])], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, beta1data, beta1data_vars, linestyle='None', marker='.', label='Synthetic Data $\\beta_1/\\beta^0_1$')
    plt.xlabel(chr(950))
    plt.title('$w/S_2 \\text{ vs. } \\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('wS2beta1zetawithsynthdata.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]], results_diffEta_nG[0][:,5][0:len([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]])], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, adata, adata_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetawithsynthdata.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]], results_diffEta_nG[0][:,6][0:len([i for i in results_diffEta_nG[0][:,0] if i<zetadata[-1]])], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, bdata, bdata_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetawithsynthdata.png')
    plt.clf()

    ## Gaussian model with censoring and without regularization
    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,1], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzeta.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,2], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzeta.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zeta.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,4], label='$\\eta$=0', color='r')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zeta.png')
    plt.clf()

    ## Plotting w/S2 and beta1/truebeta1 together as a function of zeta for eta=0
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,4], label='$\\eta$=0, $\\beta_1$', color='r')
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, $w/S_2$', color='g')
    plt.xlabel(chr(950))
    plt.title('$w/S_2 \\text{ vs. } \\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('wS2beta1zeta.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,5], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azeta.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,6], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzeta.png')
    plt.clf()




    ## Now, we show the consistency of these methods for the regularized censored non-Gaussian case where eta=0.01 (the first regularization value)
    vdata, vdata_vars, wS2data, wS2data_vars, beta1data, beta1data_vars, adata, adata_vars, bdata, bdata_vars, zetadata = dgCC.Program(a_start, b_start, beta1_start, beta2_start, eta_vals[1])

    ## Plotting:
    ## Plotting v as a function of zeta
    plt.plot([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]], results_diffEta_nG[1][:,2][0:len([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]])], label='$\\eta$=0.01, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, vdata, vdata_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetawithsynthdataeta01.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]], results_diffEta_nG[1][:,3][0:len([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]])], label='$\\eta$=0.01, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, wS2data, wS2data_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetawithsynthdataeta01.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta
    plt.plot([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]], results_diffEta_nG[1][:,4][0:len([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]])], label='$\\eta$=0.01, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, beta1data, beta1data_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetawithsynthdataeta01.png')
    plt.clf()

    ## Plotting w/S2 and beta1/truebeta1 together as a function of zeta for eta=0.01
    plt.plot([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]], results_diffEta_nG[1][:,3][0:len([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]])], label='$\\eta$=0.01, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, wS2data, wS2data_vars, linestyle='None', marker='.', label='Synthetic Data $w/S_2$')
    plt.plot([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]], results_diffEta_nG[1][:,4][0:len([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]])], label='$\\eta$=0.01, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, beta1data, beta1data_vars, linestyle='None', marker='.', label='Synthetic Data $\\beta_1/\\beta^0_1$')
    plt.xlabel(chr(950))
    plt.title('$w/S_2 \\text{ vs. } \\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('wS2beta1zetawithsynthdataeta01.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]], results_diffEta_nG[1][:,5][0:len([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]])], label='$\\eta$=0.01, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, adata, adata_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetawithsynthdataeta01.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]], results_diffEta_nG[1][:,6][0:len([i for i in results_diffEta_nG[1][:,0] if i<zetadata[-1]])], label='$\\eta$=0.01, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, bdata, bdata_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetawithsynthdataeta01.png')
    plt.clf()

    ## And we likewise include the results for the synthetic data in our plot for eta = 0.03 (the second regularization value)
    vdata, vdata_vars, wS2data, wS2data_vars, beta1data, beta1data_vars, adata, adata_vars, bdata, bdata_vars, zetadata = dgCC.Program(a_start, b_start, beta1_start, beta2_start, eta_vals[2])

    ## Plotting:
    ## Plotting v as a function of zeta
    plt.plot([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]], results_diffEta_nG[2][:,2][0:len([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]])], label='$\\eta$=0.03, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, vdata, vdata_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetawithsynthdataeta03.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]], results_diffEta_nG[2][:,3][0:len([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]])], label='$\\eta$=0.03, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, wS2data, wS2data_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetawithsynthdataeta03.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta
    plt.plot([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]], results_diffEta_nG[2][:,4][0:len([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]])], label='$\\eta$=0.03, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, beta1data, beta1data_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetawithsynthdataeta03.png')
    plt.clf()

    ## Plotting w/S2 and beta1/truebeta1 together as a function of zeta for eta=0.03
    plt.plot([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]], results_diffEta_nG[2][:,3][0:len([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]])], label='$\\eta$=0.03, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, wS2data, wS2data_vars, linestyle='None', marker='.', label='Synthetic Data $w/S_2$')
    plt.plot([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]], results_diffEta_nG[2][:,4][0:len([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]])], label='$\\eta$=0.03, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, beta1data, beta1data_vars, linestyle='None', marker='.', label='Synthetic Data $\\beta_1/\\beta^0_1$')
    plt.xlabel(chr(950))
    plt.title('$w/S_2 \\text{ vs. } \\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('wS2beta1zetawithsynthdataeta03.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]], results_diffEta_nG[2][:,5][0:len([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]])], label='$\\eta$=0.03, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, adata, adata_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetawithsynthdataeta03.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]], results_diffEta_nG[2][:,6][0:len([i for i in results_diffEta_nG[2][:,0] if i<zetadata[-1]])], label='$\\eta$=0.03, w/ $\\beta_1$', color='r')
    plt.errorbar(zetadata, bdata, bdata_vars, linestyle='None', marker='.', label='Synthetic Data')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetawithsynthdataeta03.png')
    plt.clf()

    results_uncensored.append(Runner_Uncensored(eta_vals[0]))

    ## Comparison of censored and uncensored numerical solutions with non-Gaussian parameter fields
    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,1], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,1], label='$\\eta$=0, uncensored', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetaCuC.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,2], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,2], label='$\\eta$=0, uncensored', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetaCuC.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,3], label='$\\eta$=0, uncensored', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetaCuC.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,4], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,4], label='$\\eta$=0, uncensored', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetaCuC.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,5], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,5], label='$\\eta$=0, uncensored', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetaCuC.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,6], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,6], label='$\\eta$=0, uncensored', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetaCuC.png')
    plt.clf()

    ## Gaussian and non-Gaussian models with censoring and without regularization
    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,1], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,1], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzeta.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,2], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,2], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzeta.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,3], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zeta.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,4], label='$\\eta$=0', color='r')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zeta.png')
    plt.clf()

    ## Plotting w/S2 and beta1/truebeta1 together as a function of zeta for eta=0
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,4], label='$\\eta$=0, $\\beta_1$', color='r')
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, $w/S_2$', color='g')
    plt.xlabel(chr(950))
    plt.title('$w/S_2 \\text{ vs. } \\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('wS2beta1zeta.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,5], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,4], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azeta.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,6], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,5], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzeta.png')
    plt.clf()

    results_uncensored.append(Runner_Uncensored(eta_vals[1]))
    results_uncensored.append(Runner_Uncensored(eta_vals[2]))

    ## Comparison of censored and uncensored numerical solutions with non-Gaussian parameter fields
    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,1], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,1], label='$\\eta$=0, uncensored', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,1], label='$\\eta$=0.01, censored', color='b')
    plt.plot(results_uncensored[1][:,0], results_uncensored[1][:,1], label='$\\eta$=0.01, uncensored', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,1], label='$\\eta$=0.03, censored', color='c')
    plt.plot(results_uncensored[2][:,0], results_uncensored[2][:,1], label='$\\eta$=0.03, uncensored', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetaCuC.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,2], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,2], label='$\\eta$=0, uncensored', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,2], label='$\\eta$=0.01, censored', color='b')
    plt.plot(results_uncensored[1][:,0], results_uncensored[1][:,2], label='$\\eta$=0.01, uncensored', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,2], label='$\\eta$=0.03, censored', color='c')
    plt.plot(results_uncensored[2][:,0], results_uncensored[2][:,2], label='$\\eta$=0.03, uncensored', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetaCuC.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,3], label='$\\eta$=0, uncensored', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,3], label='$\\eta$=0.01, censored', color='b')
    plt.plot(results_uncensored[1][:,0], results_uncensored[1][:,3], label='$\\eta$=0.01, uncensored', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,3], label='$\\eta$=0.03, censored', color='c')
    plt.plot(results_uncensored[2][:,0], results_uncensored[2][:,3], label='$\\eta$=0.03, uncensored', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetaCuC.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,4], label='$\\eta$=0, censored', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,4], label='$\\eta$=0.01, censored', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,4], label='$\\eta$=0.03, censored', color='c')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,4], label='$\\eta$=0, uncensored', color='g')
    plt.plot(results_uncensored[1][:,0], results_uncensored[1][:,4], label='$\\eta$=0.01, uncensored', color='m')
    plt.plot(results_uncensored[2][:,0], results_uncensored[2][:,4], label='$\\eta$=0.03, uncensored', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetaCuC.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,5], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,5], label='$\\eta$=0, uncensored', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,5], label='$\\eta$=0.01, censored', color='b')
    plt.plot(results_uncensored[1][:,0], results_uncensored[1][:,5], label='$\\eta$=0.01, uncensored', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,5], label='$\\eta$=0.03, censored', color='c')
    plt.plot(results_uncensored[2][:,0], results_uncensored[2][:,5], label='$\\eta$=0.03, uncensored', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetaCuC.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,6], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,6], label='$\\eta$=0, uncensored', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,6], label='$\\eta$=0.01, censored', color='b')
    plt.plot(results_uncensored[1][:,0], results_uncensored[1][:,6], label='$\\eta$=0.01, uncensored', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,6], label='$\\eta$=0.03, censored', color='c')
    plt.plot(results_uncensored[2][:,0], results_uncensored[2][:,6], label='$\\eta$=0.03, uncensored', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetaCuC.png')
    plt.clf()

    ## Next, we plot the results for the skewed distribution of z1:
    results_skewed.append(Runner_Skewed(eta_vals[0], ac))
    results_skewed.append(Runner_Skewed(eta_vals[1], ac))
    results_skewed.append(Runner_Skewed(eta_vals[2], ac))

    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,1], label='$\\eta$=0, unskewed', color='r')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,1], label='$\\eta$=0, skewed', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,1], label='$\\eta$=0.01, unskewed', color='b')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,1], label='$\\eta$=0.01, skewed', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,1], label='$\\eta$=0.03, unskewed', color='c')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,1], label='$\\eta$=0.03, skewed', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetaskewed.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,2], label='$\\eta$=0, unskewed', color='r')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,2], label='$\\eta$=0, skewed', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,2], label='$\\eta$=0.01, unskewed', color='b')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,2], label='$\\eta$=0.01, skewed', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,2], label='$\\eta$=0.03, unskewed', color='c')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,2], label='$\\eta$=0.03, skewed', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetaskewed.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, unskewed', color='r')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,3], label='$\\eta$=0, skewed', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,3], label='$\\eta$=0.01, unskewed', color='b')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,3], label='$\\eta$=0.01, skewed', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,3], label='$\\eta$=0.03, unskewed', color='c')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,3], label='$\\eta$=0.03, skewed', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetaskewed.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta, with the skewed and unskewed variants of z1
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,4], label='$\\eta$=0, unskewed', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,4], label='$\\eta$=0.01, unskewed', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,4], label='$\\eta$=0.03, unskewed', color='c')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,4], label='$\\eta$=0, skewed', color='g')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,4], label='$\\eta$=0.01, skewed', color='m')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,4], label='$\\eta$=0.03, skewed', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetaskewed.png')
    plt.clf()

    ## Plotting w/S2 and beta1/truebeta1 together as a function of zeta, with skewed distribution for z1
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,4], label='$\\eta$=0, $\\beta_1$', color='r')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,3], label='$\\eta$=0, $w/S_2$', color='g')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,4], label='$\\eta$=0.01, $\\beta_1$', color='b')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,3], label='$\\eta$=0.01, $w/S_2$', color='m')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,4], label='$\\eta$=0.03, $\\beta_1$', color='c')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,3], label='$\\eta$=0.03, $w/S_2$', color='y')
    plt.xlabel(chr(950))
    plt.title('$w/S_2 \\text{ vs. } \\beta_1/\\beta^0_1$, skewed distribution of $z_1$')
    plt.legend(loc='best')
    plt.savefig('wS2beta1zetaskewed.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,5], label='$\\eta$=0, unskewed', color='r')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,5], label='$\\eta$=0, skewed', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,5], label='$\\eta$=0.01, unskewed', color='b')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,5], label='$\\eta$=0.01, skewed', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,5], label='$\\eta$=0.03, unskewed', color='c')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,5], label='$\\eta$=0.03, skewed', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetaskewed.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,6], label='$\\eta$=0, unskewed', color='r')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,6], label='$\\eta$=0, skewed', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,6], label='$\\eta$=0.01, unskewed', color='b')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,6], label='$\\eta$=0.01, skewed', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,6], label='$\\eta$=0.03, unskewed', color='c')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,6], label='$\\eta$=0.03, skewed', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetaskewed.png')
    plt.clf()


    return 0

def plotter_diffCensoring():
    results = []
    results.append(Runner_Uncensored(0))
    results.append(Runner_nonGaussian(0, 0.1))
    results.append(Runner_nonGaussian(0, 0.3))
    results.append(Runner_nonGaussian(0, 0.5))

    ## plotting u:
    plt.plot(results[0][:,0], results[0][:,1], label='$a_c$=0 (uncensored)', color='r')
    plt.plot(results[1][:,0], results[1][:,1], label='$a_c$=0.1', color='g')
    plt.plot(results[2][:,0], results[2][:,1], label='$a_c$=0.3', color='b')
    plt.plot(results[3][:,0], results[3][:,1], label='$a_c$=0.5', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetadiffC.png')
    plt.clf()

    ## plotting v:
    plt.plot(results[0][:,0], results[0][:,2], label='$a_c$=0 (uncensored)', color='r')
    plt.plot(results[1][:,0], results[1][:,2], label='$a_c$=0.1', color='g')
    plt.plot(results[2][:,0], results[2][:,2], label='$a_c$=0.3', color='b')
    plt.plot(results[3][:,0], results[3][:,2], label='$a_c$=0.5', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetadiffC.png')
    plt.clf()

    ## plotting w/S2:
    plt.plot(results[0][:,0], results[0][:,3], label='$a_c$=0 (uncensored)', color='r')
    plt.plot(results[1][:,0], results[1][:,3], label='$a_c$=0.1', color='g')
    plt.plot(results[2][:,0], results[2][:,3], label='$a_c$=0.3', color='b')
    plt.plot(results[3][:,0], results[3][:,3], label='$a_c$=0.5', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetadiffC.png')
    plt.clf()

    ## plotting beta1/truebeta1:
    plt.plot(results[0][:,0], results[0][:,4], label='$a_c$=0 (uncensored)', color='r')
    plt.plot(results[1][:,0], results[1][:,4], label='$a_c$=0.1', color='g')
    plt.plot(results[2][:,0], results[2][:,4], label='$a_c$=0.3', color='b')
    plt.plot(results[3][:,0], results[3][:,4], label='$a_c$=0.5', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetadiffC.png')
    plt.clf()

    ## plotting a:
    plt.plot(results[0][:,0], results[0][:,5], label='$a_c$=0 (uncensored)', color='r')
    plt.plot(results[1][:,0], results[1][:,5], label='$a_c$=0.1', color='g')
    plt.plot(results[2][:,0], results[2][:,5], label='$a_c$=0.3', color='b')
    plt.plot(results[3][:,0], results[3][:,5], label='$a_c$=0.5', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetadiffC.png')
    plt.clf()

    ## plotting b:
    plt.plot(results[0][:,0], results[0][:,6], label='$a_c$=0 (uncensored)', color='r')
    plt.plot(results[1][:,0], results[1][:,6], label='$a_c$=0.1', color='g')
    plt.plot(results[2][:,0], results[2][:,6], label='$a_c$=0.3', color='b')
    plt.plot(results[3][:,0], results[3][:,6], label='$a_c$=0.5', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetadiffC.png')
    plt.clf()

    return 0

def plotter_trial():
    ac = 0.1
    eta_vals = [0, 0.01, 0.03]
    results_diffEta_nG = []
    results_diffEta_G = []
    results_uncensored = []
    results_skewed = []

    results_uncensored.append(Runner_Uncensored(eta_vals[0]))
    results_uncensored.append(Runner_Uncensored(eta_vals[1]))
    results_uncensored.append(Runner_Uncensored(eta_vals[2]))

    results_skewed.append(Runner_Skewed(eta_vals[0], ac))
    results_skewed.append(Runner_Skewed(eta_vals[1], ac))
    results_skewed.append(Runner_Skewed(eta_vals[2], ac))

    results_diffEta_nG = results_skewed

    ## Comparison of censored and uncensored numerical solutions with non-Gaussian parameter fields
    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,1], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,1], label='$\\eta$=0, uncensored', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,1], label='$\\eta$=0.01, censored', color='b')
    plt.plot(results_uncensored[1][:,0], results_uncensored[1][:,1], label='$\\eta$=0.01, uncensored', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,1], label='$\\eta$=0.03, censored', color='c')
    plt.plot(results_uncensored[2][:,0], results_uncensored[2][:,1], label='$\\eta$=0.03, uncensored', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetaCuC.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,2], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,2], label='$\\eta$=0, uncensored', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,2], label='$\\eta$=0.01, censored', color='b')
    plt.plot(results_uncensored[1][:,0], results_uncensored[1][:,2], label='$\\eta$=0.01, uncensored', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,2], label='$\\eta$=0.03, censored', color='c')
    plt.plot(results_uncensored[2][:,0], results_uncensored[2][:,2], label='$\\eta$=0.03, uncensored', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetaCuC.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,3], label='$\\eta$=0, uncensored', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,3], label='$\\eta$=0.01, censored', color='b')
    plt.plot(results_uncensored[1][:,0], results_uncensored[1][:,3], label='$\\eta$=0.01, uncensored', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,3], label='$\\eta$=0.03, censored', color='c')
    plt.plot(results_uncensored[2][:,0], results_uncensored[2][:,3], label='$\\eta$=0.03, uncensored', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetaCuC.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,4], label='$\\eta$=0, censored', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,4], label='$\\eta$=0.01, censored', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,4], label='$\\eta$=0.03, censored', color='c')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,4], label='$\\eta$=0, uncensored', color='g')
    plt.plot(results_uncensored[1][:,0], results_uncensored[1][:,4], label='$\\eta$=0.01, uncensored', color='m')
    plt.plot(results_uncensored[2][:,0], results_uncensored[2][:,4], label='$\\eta$=0.03, uncensored', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetaCuC.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,5], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,5], label='$\\eta$=0, uncensored', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,5], label='$\\eta$=0.01, censored', color='b')
    plt.plot(results_uncensored[1][:,0], results_uncensored[1][:,5], label='$\\eta$=0.01, uncensored', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,5], label='$\\eta$=0.03, censored', color='c')
    plt.plot(results_uncensored[2][:,0], results_uncensored[2][:,5], label='$\\eta$=0.03, uncensored', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetaCuC.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,6], label='$\\eta$=0, censored', color='r')
    plt.plot(results_uncensored[0][:,0], results_uncensored[0][:,6], label='$\\eta$=0, uncensored', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,6], label='$\\eta$=0.01, censored', color='b')
    plt.plot(results_uncensored[1][:,0], results_uncensored[1][:,6], label='$\\eta$=0.01, uncensored', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,6], label='$\\eta$=0.03, censored', color='c')
    plt.plot(results_uncensored[2][:,0], results_uncensored[2][:,6], label='$\\eta$=0.03, uncensored', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetaCuC.png')
    plt.clf()


    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,1], label='$\\eta$=0, unskewed', color='r')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,1], label='$\\eta$=0, skewed', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,1], label='$\\eta$=0.01, unskewed', color='b')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,1], label='$\\eta$=0.01, skewed', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,1], label='$\\eta$=0.03, unskewed', color='c')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,1], label='$\\eta$=0.03, skewed', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetaskewed.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,2], label='$\\eta$=0, unskewed', color='r')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,2], label='$\\eta$=0, skewed', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,2], label='$\\eta$=0.01, unskewed', color='b')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,2], label='$\\eta$=0.01, skewed', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,2], label='$\\eta$=0.03, unskewed', color='c')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,2], label='$\\eta$=0.03, skewed', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetaskewed.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, unskewed', color='r')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,3], label='$\\eta$=0, skewed', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,3], label='$\\eta$=0.01, unskewed', color='b')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,3], label='$\\eta$=0.01, skewed', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,3], label='$\\eta$=0.03, unskewed', color='c')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,3], label='$\\eta$=0.03, skewed', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetaskewed.png')
    plt.clf()

    ## Plotting beta1/truebeta1 as a function of zeta, with the skewed and unskewed variants of z1
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,4], label='$\\eta$=0, unskewed', color='r')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,4], label='$\\eta$=0.01, unskewed', color='b')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,4], label='$\\eta$=0.03, unskewed', color='c')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,4], label='$\\eta$=0, skewed', color='g')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,4], label='$\\eta$=0.01, skewed', color='m')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,4], label='$\\eta$=0.03, skewed', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\beta_1/\\beta^0_1$')
    plt.legend(loc='best')
    plt.savefig('beta1zetaskewed.png')
    plt.clf()

    ## Plotting w/S2 and beta1/truebeta1 together as a function of zeta, with skewed distribution for z1
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,4], label='$\\eta$=0, $\\beta_1$', color='r')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,3], label='$\\eta$=0, $w/S_2$', color='g')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,4], label='$\\eta$=0.01, $\\beta_1$', color='b')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,3], label='$\\eta$=0.01, $w/S_2$', color='m')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,4], label='$\\eta$=0.03, $\\beta_1$', color='c')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,3], label='$\\eta$=0.03, $w/S_2$', color='y')
    plt.xlabel(chr(950))
    plt.title('$w/S_2 \\text{ vs. } \\beta_1/\\beta^0_1$, skewed distribution of $z_1$')
    plt.legend(loc='best')
    plt.savefig('wS2beta1zetaskewed.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,5], label='$\\eta$=0, unskewed', color='r')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,5], label='$\\eta$=0, skewed', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,5], label='$\\eta$=0.01, unskewed', color='b')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,5], label='$\\eta$=0.01, skewed', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,5], label='$\\eta$=0.03, unskewed', color='c')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,5], label='$\\eta$=0.03, skewed', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetaskewed.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,6], label='$\\eta$=0, unskewed', color='r')
    plt.plot(results_skewed[0][:,0], results_skewed[0][:,6], label='$\\eta$=0, skewed', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,6], label='$\\eta$=0.01, unskewed', color='b')
    plt.plot(results_skewed[1][:,0], results_skewed[1][:,6], label='$\\eta$=0.01, skewed', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,6], label='$\\eta$=0.03, unskewed', color='c')
    plt.plot(results_skewed[2][:,0], results_skewed[2][:,6], label='$\\eta$=0.03, skewed', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetaskewed.png')
    plt.clf()



    results_diffEta_G.append(Runner_Gaussian(eta_vals[0], ac))
    results_diffEta_G.append(Runner_Gaussian(eta_vals[1], ac))
    results_diffEta_G.append(Runner_Gaussian(eta_vals[2], ac))

    ## Gaussian and non-Gaussian models with and without regularization
    ## Plotting u as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,1], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,1], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,1], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,1], label='$\\eta$=0.01, w/o $\\beta_1$', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,1], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.plot(results_diffEta_G[2][:,0], results_diffEta_G[2][:,1], label='$\\eta$=0.03, w/o $\\beta_1$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$\\tilde{u}$')
    plt.legend(loc='best')
    plt.savefig('uzetaGnG.png')
    plt.clf()

    ## Plotting v as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,2], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,2], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,2], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,2], label='$\\eta$=0.01, w/o $\\beta_1$', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,2], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.plot(results_diffEta_G[2][:,0], results_diffEta_G[2][:,2], label='$\\eta$=0.03, w/o $\\beta_1$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('v')
    plt.legend(loc='best')
    plt.savefig('vzetaGnG.png')
    plt.clf()

    ## Plotting w/S2 as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,3], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,3], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,3], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,3], label='$\\eta$=0.01, w/o $\\beta_1$', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,3], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.plot(results_diffEta_G[2][:,0], results_diffEta_G[2][:,3], label='$\\eta$=0.03, w/o $\\beta_1$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('$w/S_2$')
    plt.legend(loc='best')
    plt.savefig('wS2zetaGnG.png')
    plt.clf()

    ## Plotting a as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,5], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,4], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,5], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,4], label='$\\eta$=0.01, w/o $\\beta_1$', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,5], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.plot(results_diffEta_G[2][:,0], results_diffEta_G[2][:,4], label='$\\eta$=0.03, w/o $\\beta_1$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('a')
    plt.legend(loc='best')
    plt.savefig('azetaGnG.png')
    plt.clf()

    ## Plotting b as a function of zeta
    plt.plot(results_diffEta_nG[0][:,0], results_diffEta_nG[0][:,6], label='$\\eta$=0, w/ $\\beta_1$', color='r')
    plt.plot(results_diffEta_G[0][:,0], results_diffEta_G[0][:,5], label='$\\eta$=0, w/o $\\beta_1$', color='g')
    plt.plot(results_diffEta_nG[1][:,0], results_diffEta_nG[1][:,6], label='$\\eta$=0.01, w/ $\\beta_1$', color='b')
    plt.plot(results_diffEta_G[1][:,0], results_diffEta_G[1][:,5], label='$\\eta$=0.01, w/o $\\beta_1$', color='m')
    plt.plot(results_diffEta_nG[2][:,0], results_diffEta_nG[2][:,6], label='$\\eta$=0.03, w/ $\\beta_1$', color='c')
    plt.plot(results_diffEta_G[2][:,0], results_diffEta_G[2][:,5], label='$\\eta$=0.03, w/o $\\beta_1$', color='y')
    plt.xlabel(chr(950))
    plt.ylabel('b')
    plt.legend(loc='best')
    plt.savefig('bzetaGnG.png')
    plt.clf()

    return 0



plotter()
