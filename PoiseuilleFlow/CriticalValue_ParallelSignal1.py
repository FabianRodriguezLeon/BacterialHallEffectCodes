#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 17 17:14:16 2026

@author: fabianrodriguez
"""
import numpy as np
from scipy.special import factorial, hermite

from scipy.optimize import brentq
from scipy.integrate import quad

#This code produces the numerical value of the critical flow velocity (micrometer per second)
#which define the formation of two major peaks in the laboratory bacterial current.

#Initial parameters (um and s units considered)
V = 27
nu_0 = 0.22
b = 5
alpha = 0.33
lamb = 1.62
d = 3 #Dimension
H = 50
rho_0 = 1

kappa = 1.2 #Inverse proportionality constant

#lp reescaled
lp = 1/(kappa*b)

tau = 19
hattau = nu_0*tau


# b_mn matrix for the linear case
def b_mn(m,n):
    Hn, Hm = hermite(n), hermite(m)
    def integrand(x):
        return np.exp(lamb*x - x**2/2) * Hn(x/np.sqrt(2)) * Hm(x/np.sqrt(2))
    integral, error = quad(integrand, -np.inf, np.inf)
    return (1/np.sqrt(2 * np.pi * 2**(m + n) *factorial(n)*factorial(m))) * integral

# c_mn1 matrix
def c_mn1(m,n,tau):
    delta_mn = 1 if m==n else 0
    result = nu_0*tau*b_mn(m,n)*(1-alpha) + m*delta_mn
    return result

#Sources
def h_n(n, tau):
    delta_1n = 1 if n == 1 else 0
    return - ((nu_0 * tau)**2) * b * delta_1n

def g_n(n, tau):
    delta_0n = 1 if n==0 else 0 
    return -((nu_0 * tau)**2 )* delta_0n

N = 10 #Define the truncation of the linear system (we utilized N = 10 for all plots)

#Construct the matrix elements based on the above analytical expresions
C = np.array([[c_mn1(m, n, tau) for n in range(N)] for m in range(N)])
h = np.array([h_n(n, tau) for n in range(N)])
g = np.array([g_n(n, tau) for n in range(N)])

CC = C @ C
hattau = nu_0 * tau
I = np.eye(N)

#Define vorticity profile for Poiseuille
def omega(z, umax):
    return umax*z/H # we set zeta = z_physical/H

#Microchannel dimensions
z = np.linspace(-H, H, 1000)/H #zeta = z_physical/H

#Define the derivative of the laboratory current as function of flow velocity (um) and position (z)
def DJ(um, z):
    w = omega(z, um)
    
    CC = C @ C
    I = np.eye(N)
    
    O0 = np.zeros_like(w)
    Q0 = np.zeros_like(w)
    P0 = np.zeros_like(w)
    R0 = np.zeros_like(w)
    
    for i, wi in enumerate(w):
        
        A = CC + (wi*tau)**2*I
        
        P = np.linalg.solve(A, g)
        R = np.linalg.solve(A, h)
        O = C @ P / hattau
        Q = C @ R / hattau
        O0[i], Q0[i], P0[i], R0[i] = O[0], Q[0], P[0], R[0]
        
    D_para  = -O0*V**2/(d*nu_0)
    mu_para =  Q0*V**2/(d*hattau)
    D_perp  = -P0*V**2/(d*nu_0**2)*w
    mu_perp =  V**2/(d*nu_0*hattau)*R0*w
    
    z_physical = H*z
    
    #Laboratory current terms
    J1 = um*(1 - z_physical**2/H**2)
    J2 = lp*D_perp*mu_perp/D_para
    J3 = lp*mu_para
    
    #Derived current terms 
    dJ1 = np.gradient(J1, z_physical) #compute the discrete derivative relative to z_physical
    dJ2 = lp*np.gradient(D_perp*mu_perp/D_para, z_physical)
    dJ3 = lp*np.gradient(mu_para, z_physical)

    J  = J1 + J2 + J3
    dJ = dJ1 + dJ2 + dJ3 # Derivative

    return J*lp*mu_perp/D_para + dJ #Note that rho(z) is never zero and it is therefore neglected 
                                    #when looking for critical points. Its only relevant contribution 
                                    # is the lp*mu_perp/D_para factor.

#Evaluate the derivative at the wall (z = 1 or -1) for diferent flow velocity values (um)
def DJ_wall(um):
    return DJ(um, z)[-1]

#Define flow velocity values range
ums = np.linspace(0, 30, 200)   
vals = np.array([DJ_wall(u) for u in ums])

#Assert for the sign change
interval = np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]

#brentq numerical method for critical values
crit = [brentq(DJ_wall, ums[i], ums[i+1], xtol=1e-10) for i in interval]
print("u_critical =", crit)




