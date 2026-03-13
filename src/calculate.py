import numpy as np

R_E = 6371  # Earth radius in km

# Function to calculate satellite position in 3D space given orbital angle, inclination, and altitude
# Convert orbit elements intoCartesian X Y Z vector
def satellite_position(orb_angle, inclination, alt):
    
    r = R_E + alt
    
    return np.array([
                     r*np.cos(orb_angle),
                     r*np.sin(orb_angle)*np.sin(inclination),
                     r*np.sin(orb_angle)*np.cos(inclination)
                     ])

# Compute satellite coverage footprint in km given altitude and field of view half angle
# Spherical law of sines to find gamma subtended by swath the converts to km
def swath_radius(alt, fov_half):
    
    rho = np.arcsin((R_E / (R_E + alt)) * np.sin(np.pi/2 + fov_half))
    gamma = np.pi - (np.pi/2 + fov_half) - rho
    
    return gamma * R_E

#Returns stright line distance from satellite to edge of swath in km given altitude and field of view half angle
# Derived from same spherical geometry as swath radius but uses law of sines to find slant range instead of arc length
def slant_range(alt, fov_half):
    
    sin_rho = (R_E / (R_E + alt)) * np.sin(np.pi/2 + fov_half)
    rho = np.arcsin(sin_rho)
    gamma = np.pi - (np.pi/2 + fov_half) - rho
    
    return np.sin(gamma + fov_half) / np.sin(fov_half) * (R_E + alt) * np.sin(gamma)