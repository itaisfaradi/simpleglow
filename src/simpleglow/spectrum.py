from __future__ import annotations
import numpy as np
from astropy.constants import c, m_e, sigma_T, e
from astropy import units as u

# CGS constants (floats)
C = c.cgs.value
me = m_e.cgs.value
sigmaT = sigma_T.cgs.value
qe = e.esu.value

def bpl(nu, fp, nup, beta1, beta2, s):
    """
    Smooth broken power law.

    Parameters
    ----------
    nu : float or array
        Frequency (hz).
    fp : float
        Flux normalization at the break (erg/s/hz/cm^-2).
    nup : float
        Break frequency (hz).
    beta1, beta2 : float
        Power-law indices below/above the break.
    s : float
        Smoothness parameter (defined in Granot and Sari 2002).
        
    Returns
    -------
    float or array
        A two-power-law SED based on the spectral shape defined here
    """
    x = nu / nup
    return fp * (x ** (-beta1 * s) + x ** (-beta2 * s)) ** (-1.0 / s)


######### Calculations of SSA frequency and different spectral regimes all together ######

# evaluating nu_a and nu_c for each spectral regime in Granot and Sari (2002)
def nu_a_calculation(radius, Gamma, B, N, gamma_min, nu_m, gamma_c, nu_c, p, z, dl):
    """
    Calculating all the possible synchrotron self-absorption frequencies
    (spectra 1-5 in Granot and Sari 2002) 

    Parameters
    ----------
    radius : float
        Radius of the shock in cm
    Gamma : float
        Bulk's Lorentz factor
    B : float
        Magnetic field strength in Gauss
    N : float
        Number of emitting electrons
    gamma_min : float
        Minimum Lorentz factor of the electrons
    nu_min : float
        Minimum frequency corresponding to the minimum Lorentz factor of the electrons in Hertz
    gamma_c : float
        Cooling Lorentz factor of the electrons
    nu_c : float
        Cooling frequency corresponding to the cooling Lorentz factor of the electrons in Hertz
    p : float
        Power-law index of the electrons
    z : float
        Redshift to the source
    dl : float
        Luminosity distance to the source in cm
    Returns
    -------
    array
        Array of all the possible SSA frequencies
    """
    f_nu_max = (me*(C**2.)*sigmaT/(3.*qe))*(Gamma*B*N)/(4.*np.pi*(dl**2.))
    # f_nu_max = (np.sqrt(3.)*(qe**3.)*B*N*(Gamma**3.)*(1.+z))/(np.pi*(dl**2.)*me*(c**2.))
    A = ((C**2.)*sigmaT)/(6.*np.pi*qe)
    B0 = (qe/(2.*np.pi*me*C))**(1./2.)
    A1 = (Gamma**2.)*(radius**(-2.))*B*N
    B1 = A1*(Gamma**(1./2.))*(B**(1./2.))
    #spectrum 1
    nu_a1 = (A*A1*(gamma_min**(-1.))*(nu_m**(-1./3.))/((1.+z)**(3.)))**(3./5.)
    nu_ac1 = 0.
    #spectrum 2
    nu_a2 = (A*B0*B1*(nu_m**((p-1.)/2.))/((1.+z)**(3.)))**(2./(p+4.))
    nu_ac2 = 0.
    #spectrum 3
    nu_a3 = (A*B0*B1*(nu_m**((p-1.)/2.))*(nu_c**(1./2.))/((1.+z)**(3.)))**(2./(p+5.))
    nu_ac3 = 0.
    #spectrum 4
    nu_a4 = (A*B0*B1*(nu_c**(1./2.))/((1.+z)**(3.)))**(1./3.)
    nu_ac4 = (A*A1*(gamma_min**(-1.))*(nu_c**(1./2.))*(nu_m**(-5./6.))/((1.+z)**(3.)))**(3./5.)
    if nu_a4 < nu_ac4:
        nu_a4 = nu_ac4
        nu_ac4 = 0.
    #spectrum 5
    nu_a5 = (A*A1*(gamma_c**(-1.))*(nu_c**(-1./3.))/((1.+z)**(3.)))**(3./5.)
    nu_ac5 = (A*A1*(gamma_min**(-1.))*(nu_c**(1./2.))*(nu_m**(-5./6.))/((1.+z)**(3.)))**(3./5.)
    if nu_a5 < nu_ac5:
        nu_a5 = nu_ac5
        nu_ac5 = 0.
    return nu_a1, nu_a2, nu_a3, nu_a4, nu_a5, nu_ac1, nu_ac2, nu_ac3, nu_ac4, nu_ac5

def calc_spectrum_1(frequency, f_nu_max, nu_m, nu_c, nu_a, nu_ac, p):
    """
    Evaluating spectrun #1 from Granot and Sari (2002)

    Parameters
    ----------
    frequency : float or array
        Frequency of observation transformed to an on-axis observer
    f_nu_max : float
        Flux density at the maximum
    nu_m : float
        Minimum frequency corresponding to the minimum Lorentz factor of the electrons in Hertz
    nu_c : float
        Cooling frequency corresponding to the cooling Lorentz factor of the electrons in Hertz
    nu_a : float
        SSA frequency
    nu_ac : float
        nu_ac frequency (defined in Granot and Sari 2002)
    p : float
        Power-law index of the electrons
    Returns
    -------
    flux : float or array
        Flux density in erg/s/Hz/cm^2 (un-smoothed)
    flux_smooth : float or array
        Flux density in erg/s/Hz/cm^2 (smoothed)
    """
    s = 1.76 - 0.38*p
    fp = f_nu_max
    
    mask1 = frequency <= nu_a # nu <= nu_a
    mask2 = (frequency > nu_a) & (frequency <= nu_m) # nu_a < nu <= nu_m
    mask3 = (frequency > nu_a) & (frequency > nu_m) & (frequency <= nu_c) # nu_a < nu_m < nu <= nu_c
    mask4 = (frequency > nu_a) & (frequency > nu_m) & (frequency > nu_c) # nu_a < nu_m < nu_c < nu
    
    freq = np.atleast_1d(frequency).astype(float)
    flux = np.empty_like(freq)
    flux_smooth = np.empty_like(freq)

    flux[mask1] = fp*((nu_a/nu_m)**(1./3.))*((freq[mask1]/nu_a)**(2.))
    flux_smooth[mask1] = bpl(nu=nu_a,fp=fp,nup=nu_m,beta1=1./3.,beta2=-(p-1.)/2.,s=s)*((freq[mask1]/nu_a)**(2.))
    
    flux[mask2] = fp*((freq[mask2]/nu_m)**(1./3.))
    flux_smooth[mask2] = bpl(nu=freq[mask2],fp=fp,nup=nu_m,beta1=1./3.,beta2=-(p-1.)/2.,s=s)
    
    flux[mask3] = fp*((freq[mask3]/nu_m)**(-(p-1.)/2.))
    flux_smooth[mask3] = bpl(nu=freq[mask3],fp=fp,nup=nu_m,beta1=1./3.,beta2=-(p-1.)/2.,s=s)
    
    flux[mask4] = fp*((nu_c/nu_m)**(-(p-1.)/2.))*((freq[mask4]/nu_c)**(-p/2.))
    flux_smooth[mask4] = bpl(nu=nu_c,fp=fp,nup=nu_m,beta1=1./3.,beta2=-(p-1.)/2.,s=s)*((freq[mask4]/nu_c)**(-p/2.))
    return flux, flux_smooth

def calc_spectrum_2(frequency, f_nu_max, nu_m, nu_c, nu_a, nu_ac, p):
    """
    Evaluating spectrun #2 from Granot and Sari (2002)

    Parameters
    ----------
    frequency : float or array
        Frequency of observation transformed to an on-axis observer
    f_nu_max : float
        Flux density at the maximum
    nu_m : float
        Minimum frequency corresponding to the minimum Lorentz factor of the electrons in Hertz
    nu_c : float
        Cooling frequency corresponding to the cooling Lorentz factor of the electrons in Hertz
    nu_a : float
        SSA frequency
    nu_ac : float
        nu_ac frequency (defined in Granot and Sari 2002)
    p : float
        Power-law index of the electrons
    Returns
    -------
    flux : float or array
        Flux density in erg/s/Hz/cm^2 (un-smoothed)
    flux_smooth : float or array
        Flux density in erg/s/Hz/cm^2 (smoothed)
    """
    s = 1.25 - 0.18*p
    fp = f_nu_max*((nu_a/nu_m)**(-(p-1.)/2.))
    
    freq = np.atleast_1d(frequency).astype(float)
    flux = np.empty_like(freq)
    flux_smooth = np.empty_like(freq)
    
    mask1 = freq <= nu_m # nu <= nu_m
    mask2 = (freq > nu_m) & (freq <= nu_a) # nu_m < nu <= nu_a
    mask3 = (freq > nu_m) & (freq > nu_a) & (freq <= nu_c) # nu_m < nu_a < nu <= nu_c
    mask4 = (freq > nu_m) & (freq > nu_a) & (freq > nu_c) # nu_a < nu_m < nu_c < nu
    
    flux[mask1] = fp*((nu_m/nu_a)**(5./2.))*((freq[mask1]/nu_m)**(2.))
    flux_smooth[mask1] = bpl(nu=nu_m,fp=fp,nup=nu_a,beta1=5./2.,beta2=-(p-1.)/2.,s=s)*((freq[mask1]/nu_m)**(2.))
    
    flux[mask2] = fp*((freq[mask2]/nu_a)**(5./2.))
    flux_smooth[mask2] = bpl(nu=freq[mask2],fp=fp,nup=nu_a,beta1=5./2.,beta2=-(p-1.)/2.,s=s)
    
    flux[mask3] = fp*((freq[mask3]/nu_a)**(-(p-1)/2.))
    flux_smooth[mask3] = bpl(nu=freq[mask3],fp=fp,nup=nu_a,beta1=5./2.,beta2=-(p-1.)/2.,s=s)
    
    flux[mask4] = fp*((nu_c/nu_a)**(-(p-1.)/2.))*((freq[mask4]/nu_c)**(-p/2.))
    flux_smooth[mask4] = bpl(nu=nu_c,fp=fp,nup=nu_a,beta1=5./2.,beta2=-(p-1.)/2.,s=s)*((freq[mask4]/nu_c)**(-p/2.))
    return flux, flux_smooth

def calc_spectrum_3(frequency, f_nu_max, nu_m, nu_c, nu_a, nu_ac, p):
    """
    Evaluating spectrun #3 from Granot and Sari (2002)

    Parameters
    ----------
    frequency : float or array
        Frequency of observation transformed to an on-axis observer
    f_nu_max : float
        Flux density at the maximum
    nu_m : float
        Minimum frequency corresponding to the minimum Lorentz factor of the electrons in Hertz
    nu_c : float
        Cooling frequency corresponding to the cooling Lorentz factor of the electrons in Hertz
    nu_a : float
        SSA frequency
    nu_ac : float
        nu_ac frequency (defined in Granot and Sari 2002)
    p : float
        Power-law index of the electrons
    Returns
    -------
    flux : float or array
        Flux density in erg/s/Hz/cm^2 (un-smoothed)
    flux_smooth : float or array
        Flux density in erg/s/Hz/cm^2 (smoothed)
    """
    s = 1.04 - 0.16*p
    fp = f_nu_max*((nu_c/nu_m)**(-(p-1.)/2.))*((nu_a/nu_c)**(-p/2.))
    
    freq = np.atleast_1d(frequency).astype(float)
    flux = np.empty_like(freq)
    flux_smooth = np.empty_like(freq)

    mask1 = freq <= nu_m # nu <= nu_m
    mask2 = (freq > nu_m) & (freq <= nu_a) # nu_m < nu <= nu_a
    mask3 = (freq > nu_m) & (freq > nu_a) # nu_m < nu_a < nu
    
    flux[mask1] = fp*((nu_m/nu_a)**(5./2.))*((freq[mask1]/nu_m)**(2.))
    flux_smooth[mask1] = bpl(nu=nu_m,fp=fp,nup=nu_a,beta1=5./2.,beta2=-(p-1.)/2.,s=s)*((freq[mask1]/nu_m)**(2.))
    
    flux[mask2] = fp*((freq[mask2]/nu_a)**(5./2.))
    flux_smooth[mask2] = bpl(nu=freq[mask2],fp=fp,nup=nu_a,beta1=5./2.,beta2=-p/2.,s=s)

    flux[mask3] = fp*((freq[mask3]/nu_a)**(-p/2.))
    flux_smooth[mask3] = bpl(nu=freq[mask3],fp=fp,nup=nu_a,beta1=5./2.,beta2=-p/2.,s=s)
    return flux, flux_smooth

def calc_spectrum_4(frequency, f_nu_max, nu_m, nu_c, nu_a, nu_ac, p):
    """
    Evaluating spectrun #4 from Granot and Sari (2002)

    Parameters
    ----------
    frequency : float or array
        Frequency of observation transformed to an on-axis observer
    f_nu_max : float
        Flux density at the maximum
    nu_m : float
        Minimum frequency corresponding to the minimum Lorentz factor of the electrons in Hertz
    nu_c : float
        Cooling frequency corresponding to the cooling Lorentz factor of the electrons in Hertz
    nu_a : float
        SSA frequency
    nu_ac : float
        nu_ac frequency (defined in Granot and Sari 2002)
    p : float
        Power-law index of the electrons
    Returns
    -------
    flux : float or array
        Flux density in erg/s/Hz/cm^2 (un-smoothed)
    flux_smooth : float or array
        Flux density in erg/s/Hz/cm^2 (smoothed)
    """
    s = 0.907
    fp = f_nu_max*((nu_a/nu_c)**(-1./2.))
    
    freq = np.atleast_1d(frequency).astype(float)
    flux = np.empty_like(freq)
    flux_smooth = np.empty_like(freq)
    
    mask1 = freq <= nu_ac # nu <= nu_ac
    mask2 = (freq > nu_ac) & (freq <= nu_a) # nu_ac < nu <= nu_a
    mask3 = (freq > nu_ac) & (freq > nu_a) & (freq <= nu_m) # nu_ac < nu_a < nu <= nu_m
    mask4 = (freq > nu_ac) & (freq > nu_a) & (freq > nu_m) # nu_ac < nu_a < nu_m < nu
    
    flux[mask1] = fp*((nu_ac/nu_a)**(11./8.))*((freq[mask1]/nu_ac)**(2.))
    flux_smooth[mask1] = bpl(nu=nu_ac,fp=fp,nup=nu_a,beta1=11./8.,beta2=-1./2.,s=s)*((freq[mask1]/nu_m)**(2.))
    
    flux[mask2] = fp*((freq[mask2]/nu_a)**(11./8.))
    flux_smooth[mask2] = bpl(nu=freq[mask2],fp=fp,nup=nu_a,beta1=11./8.,beta2=-1./2.,s=s)
    
    flux[mask3] = fp*((freq[mask3]/nu_a)**(-1./2.))
    flux_smooth[mask3] = bpl(nu=freq[mask3],fp=fp,nup=nu_a,beta1=11./8.,beta2=-1./2.,s=s)
    
    flux[mask4] = fp*((nu_m/nu_a)**(-1./2.))*((freq[mask4]/nu_m)**(-p/2.))
    flux_smooth[mask4] = bpl(nu=nu_m,fp=fp,nup=nu_a,beta1=11./8.,beta2=-1./2.,s=s)*((freq[mask4]/nu_m)**(-p/2.))
    return flux, flux_smooth

def calc_spectrum_5(frequency, f_nu_max, nu_m, nu_c, nu_a, nu_ac, p):
    """
    Evaluating spectrun #5 from Granot and Sari (2002)

    Parameters
    ----------
    frequency : float or array
        Frequency of observation transformed to an on-axis observer
    f_nu_max : float
        Flux density at the maximum
    nu_m : float
        Minimum frequency corresponding to the minimum Lorentz factor of the electrons in Hertz
    nu_c : float
        Cooling frequency corresponding to the cooling Lorentz factor of the electrons in Hertz
    nu_a : float
        SSA frequency
    nu_ac : float
        nu_ac frequency (defined in Granot and Sari 2002)
    p : float
        Power-law index of the electrons
    Returns
    -------
    flux : float or array
        Flux density in erg/s/Hz/cm^2 (un-smoothed)
    flux_smooth : float or array
        Flux density in erg/s/Hz/cm^2 (smoothed)
    """
    s = 0.597
    fp = f_nu_max
    
    freq = np.atleast_1d(frequency).astype(float)
    flux = np.empty_like(freq)
    flux_smooth = np.empty_like(freq)
    
    mask1 = freq <= nu_ac # nu <= nu_ac
    mask2 = (freq > nu_ac) & (freq <= nu_a) # nu_ac < nu <= nu_a
    mask3 = (freq > nu_ac) & (freq > nu_a) & (freq <= nu_c) # nu_ac < nu_a < nu <= nu_c
    mask4 = (freq > nu_ac) & (freq > nu_a) & (freq > nu_c) & (freq <= nu_m) # nu_ac < nu_a < nu_c < nu <= nu_m
    mask5 = (freq > nu_ac) & (freq > nu_a) & (freq > nu_c) & (freq > nu_m) # nu_ac < nu_a < nu_c < nu_m < nu
    
    flux[mask1] = fp*((nu_a/nu_c)**(1./3.))*((nu_ac/nu_a)**(11./8.))*((freq[mask1]/nu_ac)**(2.))
    flux_smooth[mask1] = bpl(nu=nu_a,fp=fp,nup=nu_c,beta1=1./3.,beta2=-1./2.,s=s)*((nu_ac/nu_a)**(11./8.))*((freq[mask1]/nu_ac)**(2.))

    flux[mask2] = fp*((nu_a/nu_c)**(1./3.))*((freq[mask2]/nu_a)**(11./8.))
    flux_smooth[mask2] = bpl(nu=nu_a,fp=fp,nup=nu_c,beta1=1./3.,beta2=-1./2.,s=s)*((freq[mask2]/nu_a)**(11./8.))
    
    flux[mask3] = fp*((freq[mask3]/nu_c)**(1./3.))
    flux_smooth[mask3] = bpl(nu=freq[mask3],fp=fp,nup=nu_c,beta1=1./3.,beta2=-1./2.,s=s)
    
    flux[mask4] = fp*((freq[mask4]/nu_c)**(-1/2.))
    flux_smooth[mask4] = bpl(nu=freq[mask4],fp=fp,nup=nu_c,beta1=1./3.,beta2=-1./2.,s=s)
    
    flux[mask5] = fp*((nu_m/nu_c)**(-1/2.))*((freq[mask5]/nu_m)**(-p/2.))
    flux_smooth[mask5] = bpl(nu=nu_m,fp=fp,nup=nu_c,beta1=1./3.,beta2=-1./2.,s=s)*((freq[mask5]/nu_m)**(-p/2.))
    return flux, flux_smooth

# synchrotron self absorption calculation and spectrum
def synchrotron_spectrum_func(frequency,f_nu_max,nu_m,nu_c,nu_a,nu_ac,p,spectrum_type):
    """
    Evaluating the correct SED from Granot and Sari (2002)

    Parameters
    ----------
    frequency : float or array
        Frequency of observation transformed to an on-axis observer
    f_nu_max : float
        Flux density at the maximum
    nu_m : float
        Minimum frequency corresponding to the minimum Lorentz factor of the electrons in Hertz
    nu_c : float
        Cooling frequency corresponding to the cooling Lorentz factor of the electrons in Hertz
    nu_a : float
        SSA frequency
    nu_ac : float
        nu_ac frequency (defined in Granot and Sari 2002)
    p : float
        Power-law index of the electrons
    spectrum_type : int
        Used to determine the spectral regime we are in
    Returns
    -------
    flux : float or array
        Flux density in erg/s/Hz/cm^2 (un-smoothed)
    flux_smooth : float or array
        Flux density in erg/s/Hz/cm^2 (smoothed)
    """
    if spectrum_type == 1:
        flux, flux_smooth = calc_spectrum_1(frequency=frequency, f_nu_max=f_nu_max, nu_m=nu_m, nu_c=nu_c, nu_a=nu_a, nu_ac=nu_ac, p=p)
    elif spectrum_type == 2:
        flux, flux_smooth = calc_spectrum_2(frequency=frequency, f_nu_max=f_nu_max, nu_m=nu_m, nu_c=nu_c, nu_a=nu_a, nu_ac=nu_ac, p=p)
    elif spectrum_type == 3:
        flux, flux_smooth = calc_spectrum_3(frequency=frequency, f_nu_max=f_nu_max, nu_m=nu_m, nu_c=nu_c, nu_a=nu_a, nu_ac=nu_ac, p=p)
    elif spectrum_type == 4:
        flux, flux_smooth = calc_spectrum_4(frequency=frequency, f_nu_max=f_nu_max, nu_m=nu_m, nu_c=nu_c, nu_a=nu_a, nu_ac=nu_ac, p=p)
    elif spectrum_type == 5:
        flux, flux_smooth = calc_spectrum_5(frequency=frequency, f_nu_max=f_nu_max, nu_m=nu_m, nu_c=nu_c, nu_a=nu_a, nu_ac=nu_ac, p=p)
    else: # If for some reason that won't work we want to see it in an unphysical output
        flux_smooth = np.nan
        flux = np.nan
    
    return flux, flux_smooth
