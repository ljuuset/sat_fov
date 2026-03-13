import numpy as np
from calculate import R_E, satellite_postion, swath_radius

def make_earth_sphere(n=60):
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = R_E * np.outer(np.cos(u), np.sin(v))
    y = R_E * np.outer(np.sin(u), np.sin(v))
    z = R_E * np.outer(np.ones(n), np.cos(v))
    return x, y, z

def make_lat_lon_grid(step=20):
    lines = []
    lon = np.linspace(0, 2*np.pi, 200)
    for lat_deg in range(-80, 81, step):
        lat = np.radians(lat_deg)
        lines.append((
            R_E * np.cos(lat) * np.cos(lon),
            R_E * np.cos(lat) * np.sin(lon),
            R_E * np.sin(lat) * np.ones_like(lon)
        ))
    lat = np.linspace(-np.pi/2, np.pi/2, 200)
    for lon_deg in range(0, 360, step):
        l = np.radians(lon_deg)
        lines.append((
            R_E * np.cos(lat) * np.cos(l),
            R_E * np.cos(lat) * np.sin(l),
            R_E * np.sin(lat)
        ))
    return lines

def make_fov_cone(sat_pos, alt, fov_half, n_rays=24):
    nadir = -sat_pos / np.linalg.norm(sat_pos)
    cone_r = np.tan(fov_half) * alt

    world_up = np.array([0, 0, 1])
    if abs(np.dot(nadir, world_up)) > 0.99:
        world_up = np.array([0, 1, 0])
    perp1 = np.cross(nadir, world_up)
    perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(nadir, perp1)

    thetas = np.linspace(0, 2*np.pi, n_rays, endpoint=False)
    rim_pts = []
    rays = []
    for theta in thetas:
        rim = sat_pos + nadir * alt + (perp1 * np.cos(theta) + perp2 * np.sin(theta)) * cone_r
        rim_pts.append(rim)
        rays.append((sat_pos, rim))

    return rays, np.array(rim_pts), perp1, perp2

def make_footprint(sat_pos, alt, fov_half, n=128):
    nadir = -sat_pos / np.linalg.norm(sat_pos)
    swath_angle = swath_radius(alt, fov_half) / R_E  # radians

    world_up = np.array([0, 0, 1])
    if abs(np.dot(nadir, world_up)) > 0.99:
        world_up = np.array([0, 1, 0])
    perp1 = np.cross(nadir, world_up); perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(nadir, perp1)

    pts = []
    for theta in np.linspace(0, 2*np.pi, n):
        tangent = perp1 * np.cos(theta) + perp2 * np.sin(theta)
        tangent /= np.linalg.norm(tangent)
        # Rodrigues rotation: rotate nadir by swath_angle around tangent
        c, s = np.cos(swath_angle), np.sin(swath_angle)
        rotated = (nadir * c
                   + np.cross(tangent, nadir) * s
                   + tangent * np.dot(tangent, nadir) * (1 - c))
        pts.append(-rotated * R_E * 1.002)
    return np.array(pts)

def make_orbit_track(inc, alt, n=200):
    angles = np.linspace(0, 2*np.pi, n)
    return np.array([satellite_postion(a, inc, alt) for a in angles])