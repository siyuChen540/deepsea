"""
Ocean Physics Utilities

Bio-optical models and physical constraints for ocean color remote sensing.
Used for physics-informed training and data validation.

References:
- Lee et al. (2002), QAA algorithm
- Morel & Maritorena (2001), Bio-optical properties of oceanic waters
"""

import numpy as np
from typing import Tuple


# Pure water absorption coefficients (m^-1) at standard wavelengths
PURE_WATER_ABS = {
    412: 0.00473, 443: 0.00700, 488: 0.01500,
    510: 0.03250, 531: 0.04430, 547: 0.05300,
    560: 0.06190, 620: 0.28100, 665: 0.42900,
    674: 0.45200, 681: 0.46200, 709: 0.82700,
}

# Pure water backscattering coefficients (m^-1)
PURE_WATER_BB = {
    412: 0.00345, 443: 0.00261, 488: 0.00182,
    510: 0.00157, 531: 0.00131, 547: 0.00118,
    560: 0.00108, 620: 0.00072, 665: 0.00056,
}


def qaa_v6(
    rrs: np.ndarray,
    wavelengths: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Quasi-Analytical Algorithm (QAA) v6 for deriving IOPs from Rrs.
    
    Simplified implementation for validation and physics constraints.
    
    Args:
        rrs: (..., C) remote sensing reflectance
        wavelengths: (C,) center wavelengths
    Returns:
        a: total absorption
        bb: total backscattering
        aph: phytoplankton absorption
    """
    # Find closest band indices
    def find_band(target_wl):
        return np.argmin(np.abs(wavelengths - target_wl))
    
    i443 = find_band(443)
    i490 = find_band(490)
    i555 = find_band(555) if 555 in wavelengths else find_band(547)
    i670 = find_band(670) if 670 in wavelengths else find_band(667)
    
    # Step 1: rrs below surface
    rrs_below = rrs / (0.52 + 1.7 * rrs)
    
    # Step 2: u = bb / (a + bb)
    g0, g1 = 0.089, 0.1245
    u = (-g0 + np.sqrt(g0**2 + 4 * g1 * rrs_below)) / (2 * g1)
    
    # Step 3: Reference wavelength (555 or 670 nm)
    # Simplified: use empirical relationship
    ref = i555
    a_ref = 0.0596 + 0.2 * (rrs_below[..., i443] / rrs_below[..., ref]) ** (-1.2)
    
    # Step 4: bb at reference
    bb_ref = (u[..., ref] * a_ref) / (1 - u[..., ref])
    
    # Step 5: bb at all wavelengths (power law)
    eta = 2.0 * (1 - 1.2 * np.exp(-0.9 * rrs_below[..., i443] / rrs_below[..., ref]))
    bb = np.zeros_like(rrs)
    for i, wl in enumerate(wavelengths):
        bb[..., i] = bb_ref * (wavelengths[ref] / wl) ** eta
    
    # Step 6: a at all wavelengths
    a = np.zeros_like(rrs)
    for i in range(len(wavelengths)):
        a[..., i] = (1 - u[..., i]) * bb[..., i] / u[..., i]
    
    # Step 7: Phytoplankton absorption (subtract water and CDOM)
    aw = np.array([PURE_WATER_ABS.get(int(wl), 0.05) for wl in wavelengths])
    aph = np.maximum(a - aw, 0)
    
    return a, bb, aph


def estimate_chl_from_rrs(
    rrs: np.ndarray,
    wavelengths: np.ndarray,
    algorithm: str = "oci",
) -> np.ndarray:
    """
    Estimate Chlorophyll-a from Rrs using standard algorithms.
    
    Args:
        rrs: (..., C) remote sensing reflectance
        wavelengths: (C,) center wavelengths
        algorithm: "oci" (NASA OCI), "oc4" (band ratio)
    Returns:
        chl: estimated chlorophyll-a concentration
    """
    def find_band(target_wl):
        return np.argmin(np.abs(wavelengths - target_wl))
    
    if algorithm == "oc4":
        # OC4 band ratio algorithm
        i443 = find_band(443)
        i490 = find_band(490)
        i510 = find_band(510)
        i555 = find_band(555) if 555 in wavelengths else find_band(547)
        
        # Maximum band ratio
        R = np.maximum.reduce([
            np.log10(rrs[..., i443] / rrs[..., i555]),
            np.log10(rrs[..., i490] / rrs[..., i555]),
            np.log10(rrs[..., i510] / rrs[..., i555]),
        ])
        
        # OC4 coefficients
        a = [0.3272, -2.9940, 2.7218, -1.2259, -0.5683]
        log_chl = a[0] + a[1]*R + a[2]*R**2 + a[3]*R**3 + a[4]*R**4
        chl = 10 ** log_chl
        
    elif algorithm == "oci":
        # Simplified OCI (Ocean Color Index)
        i443 = find_band(443)
        i555 = find_band(555) if 555 in wavelengths else find_band(547)
        
        ci = rrs[..., i555] - 0.5 * (rrs[..., i443] + rrs[..., find_band(670)])
        chl = 10 ** (-0.4287 + 230.47 * ci)
        
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    return np.clip(chl, 0.001, 100.0)
