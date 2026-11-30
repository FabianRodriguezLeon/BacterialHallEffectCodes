#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 18 11:23:29 2026

@author: fabianrodriguez
"""

from scipy.optimize import root_scalar
from scipy.special import factorial, hermite
from scipy.integrate import quad
from scipy.integrate import simpson
import numpy as np

# Initial parameters (um and s units considered)
V = 27
nu_0 = 0.22
b = 5
alpha = 0.33
lamb = 1.62
d = 3 #Dimension
H = 50
rho_0 = 1
kappa = 3 #Inverse proportionality constant

#lp reescaled

lp = 1/(kappa*b)

#Fixed memory value for E. coli
tau = 19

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

#Flow velocity range
u_maxs = [10, 30, 50, 70]

#Define vorticity profile for Poiseuille
def omega(z, umax):
    return umax*z/H #we set zeta = z_physical/H

#Microchannel dimensions
z = np.linspace(-H, H, 1000)/H #zeta = z_physical/H

#Poisuille critical velocity for ligand gradient along z
def Int(um):
    w = omega(z, um)
    O0 = np.zeros_like(w)
    Q0 = np.zeros_like(w)
    for i, wi in enumerate(w):
        A = CC + (wi * tau) ** 2 * I

        P = np.linalg.solve(A, g)
        R = np.linalg.solve(A, h)

        O = C @ P / hattau
        Q = C @ R / hattau

        O0[i] = O[0]
        Q0[i] = Q[0]

    D_para = -O0 * (V**2) / (d * nu_0)
    mu_para = Q0 * (V**2) / (d * hattau)

    integrand = lp*mu_para/D_para
    z_fis = H * z

    I_val = simpson(integrand, x=z_fis)
    return I_val


#Change of sign
ums = np.linspace(0, 40, 200) 

f_a = Int(ums[0])
f_b = Int(ums[-1])

if f_a * f_b < 0:
    res = root_scalar(Int, bracket=[ums[0], ums[-1]], method="brentq")
    v_crit = res.root
    print(f"v_crit = {v_crit:.4f}")


#Finding the local maxima and local minima points
def mu(z, um):
    w = np.atleast_1d(omega(z, um))
    Q0 = np.zeros_like(w)
    CC = C @ C
    for i, wi in enumerate(w):
        A = CC + (wi * tau)**2 * I
        R = np.linalg.solve(A, h)
        Q = C @ R / hattau
        Q0[i] = Q[0]
        
    mu_para = Q0*(V**2)/(d*hattau)
    return mu_para[0] 

z_pos = z[z >= 0]
for um in u_maxs:
    mu_vals = [mu(zi, um) for zi in z_pos]
    for i in range(len(z_pos) - 1):
        if mu_vals[i] * mu_vals[i + 1] < 0:
            res = root_scalar(mu, args=(um,), bracket=[z_pos[i], z_pos[i + 1]], method="brentq")
            
            #Dimensionless critical positions
            z_crit = res.root
            
            #Vorticity Threshold
            omega_crit = omega(z_crit, um) #its units are 1/s
            dimensionless_omega_crit = omega_crit / nu_0  #Dimensionless threshold
            
            print(f"u_max = {um:.3f} | z_crit = ±{z_crit:.4f} | Omega/nu_0 = {dimensionless_omega_crit:.4f}")
