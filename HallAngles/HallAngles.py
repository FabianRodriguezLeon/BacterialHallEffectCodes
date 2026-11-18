#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Sep  5 00:17:19 2026

@author: fabianrodriguez
"""

import os
os.environ["PATH"] += os.pathsep + "/Library/TeX/texbin"

import numpy as np
import scienceplots
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.special import factorial, hermite
from scipy.integrate import quad


#Initial parameters
V = 1
nu_0 = 1
b = 1
alpha = 1
lamb = 1
d = 3 #Dimension
H = 1
rho_0 = 1

#b reescale

lp = 1/b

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
    result = nu_0*tau*b_mn(m,n) + m*delta_mn
    return result

#Sources

def h_n(n, tau):
    delta_1n = 1 if n == 1 else 0
    return - ((nu_0 * tau)**2) * b * delta_1n

def g_n(n, tau):
    delta_0n = 1 if n==0 else 0 
    return -((nu_0 * tau)**2 )* delta_0n


taus = [0.1, 1, 10]
#Define the range of the vorticity magnitude 
w = np.linspace(-15, 15, 500)


#Dictionaries for transport coefficient values as function of vorticity (w). Each key correspond
#to a diferent memory regime (tau)
mu_para = {}
mu_perp = {}
mu_omega = {}
D_para = {}
D_perp = {}
D_omega = {}
for tau in taus:

    N = 10 #Define the truncation of the linear system (we utilized N = 10 for all plots)

    #Construct the matrix elements based on the above analytical expresions
    C = np.array([[c_mn1(m, n, tau) for n in range(N)] for m in range(N)]) 
    h = np.array([h_n(n, tau) for n in range(N)])
    g = np.array([g_n(n, tau) for n in range(N)])

    #Dimensionless memory parameter
    hattau = nu_0 * tau
    CC = C@C
    I = np.eye(N)
    
    P0 = np.zeros_like(w)
    R0 = np.zeros_like(w)
    O0 = np.zeros_like(w)
    Q0 = np.zeros_like(w)
    S0 = np.zeros_like(w)
    T0 = np.zeros_like(w)
    
    for i, wi in enumerate(w):
        
        #Define the Hermitian A matrix
        A = CC + (wi*tau)**2 * I  
        
        #Solve for each coefficient arragement
        P = np.linalg.solve(A, g)
        R = np.linalg.solve(A, h)
        O = C @ P / hattau
        Q = C @ R / hattau
        S = hattau*np.linalg.solve(C, P)
        T = hattau*np.linalg.solve(C, R)

    #Select the relevant contributions
    
    #Parallel to the signals
        P0[i] = P[0]
        R0[i] = R[0]
    #Perpendicular to the signals
        O0[i] = O[0]
        Q0[i] = Q[0]
        
    #Along the rotation axis
        S0[i] = S[0]
        T0[i] = T[0]
        
 #Define the transport coefficients
    #Diffusions
    D_para[tau] = -O0*(V**2)/(d*nu_0) 
    D_perp[tau] = -P0*(V**2)/(d*nu_0**2)*w
    

    #Mobilities
    mu_para[tau] = Q0*(V**2)/(d*hattau)
    mu_perp[tau] = (V**2)/(d*nu_0*hattau)*R0*w
    

Theta_D_graph = {}    
Theta_mu_graph = {}   
dif_graph = {}
for tau in taus:
    D_para_vals  = D_para[tau] 
    D_perp_vals =  D_perp[tau] 
    mu_para_vals = mu_para[tau] 
    mu_perp_vals = mu_perp[tau]  


    #Hall Angles
    Theta_D_graph[tau] = np.arctan2(D_perp_vals, D_para_vals)
    Theta_mu_graph[tau] = np.arctan2(mu_perp_vals, mu_para_vals)
    
    #Hall angles differences
    dif_graph[tau] = np.arctan2(mu_perp_vals, mu_para_vals) - np.arctan2(D_perp_vals, D_para_vals) 


##########################################################################    

pt = 1./72.27 # Hundreds of years of history... 72.27 points to an inch.

jour_sizes = {"PRE": {"onecol": 246.*pt, "twocol": 510.*pt},
              "CQG": {"onecol": 374.*pt}, # CQG is only one column
              # Add more journals below. Can add more properties to each journal
             }

golden = (1 + 5 ** 0.5) / 2

textwidth = 3.31314
aspect_ratio = golden
scale = 1
figwidth = textwidth * scale
figheight = figwidth * aspect_ratio

plt.style.use(["science"])  # Need SciencePlots pip package
import matplotlib
matplotlib.use("pgf")

matplotlib.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "font.family": "serif",
    "text.usetex": True,
    "pgf.rcfonts": False,
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "pgf.preamble": "\n".join([
        r"\usepackage{siunitx}",
        r"\usepackage{amsmath}",
        r"\usepackage{amssymb}",
    ]),
})


import string
from matplotlib.transforms import ScaledTranslation


#Plot Hall angles

fig, axes = plt.subplots(2, 1, figsize=(figwidth, figheight), sharex=True)
ax1 = axes[0]
ax2= axes[1]

pi = np.pi
tick_positions = np.arange(-pi, pi + pi/4, pi/2)

#labels for multiples of pi
tick_labels = [r'$-\pi$', r'$-\pi/2$',  '0', r'$\pi/2$', r'$\pi$']


#tangent theta_mu
for tau, Theta_mu in Theta_mu_graph.items():
    ax1.plot(w/nu_0, Theta_mu, linewidth=1.2)

ax1.set_ylabel(r'$\theta_{\mu}$', rotation=0, labelpad = 10)
ax1.grid(False)
ax1.margins(x=0)
ax1.axhline(np.pi/2, color='black', lw=0.8, alpha=0.6, linestyle='--')
ax1.axhline(-np.pi/2, color='black', lw=0.8, alpha=0.6, linestyle='--')
ax1.set_yticks(tick_positions)
ax1.set_yticklabels(tick_labels)


#tangent theta_mu - theta_D
for tau, dif in dif_graph.items():
    ax2.plot(w/nu_0, dif, linewidth=1.2)

ax2.set_xlabel(r'$\Omega/\nu_0$')
ax2.set_ylabel(r'$\theta_{\mu} - \theta_{D}$', rotation=0, labelpad = 10)

ax2.grid(False)
ax2.margins(x=0)
ax2.axhline(np.pi/2, color='black', lw=0.8, alpha=0.6, linestyle='--')
ax2.axhline(-np.pi/2, color='black', lw=0.8, alpha=0.6, linestyle='--')
ax2.set_yticks(tick_positions)
ax2.set_yticklabels(tick_labels)


#Labels (a), (b), (c), etc
labels_abc = string.ascii_lowercase
for i, ax in enumerate(axes.flat):    
    ax.text(
        0.0, 1.0, f"({labels_abc[i]})", transform=(
            ax.transAxes + ScaledTranslation(-40/72, -0/72, fig.dpi_scale_trans)))



plt.tight_layout()

plt.savefig('HallAngles.pgf')
plt.savefig('HallAngles.pdf')

plt.close(fig) 
