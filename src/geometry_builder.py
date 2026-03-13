import numpy as np
import pyvista as pv
from calculate import R_E, satellite_position, swath_radius

def make_cone_basis(satellite_position):

    nadir = -satellite_position / np.linalg.norm(satellite_position)
    world_up = np.array([0, 0, 1])
    if abs(np.dot(nadir, world_up)) > 0.99:
        world_up = np.array([0, 1, 0])

    perp1 = np.cross(nadir, world_up)
    perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(nadir, perp1)

    return nadir, perp1, perp2

def make_earth_mesh():

    return pv.Sphere(radius=R_E, theta_resolution=64, phi_resolution=64)

def make_lat_lon_grid(step=20):

    lines = []
    lon = np.linspace(0, 2*np.pi, 200)
    for lat_deg in range(-80, 81, step):
        lat = np.radians(lat_deg)
        pts = np.column_stack([
            R_E * 1.001 * np.cos(lat) * np.cos(lon),
            R_E * 1.001 * np.cos(lat) * np.sin(lon),
            R_E * 1.001 * np.sin(lat) * np.ones_like(lon)
        ])

    lines.append(pts)
    lat = np.linspace(-np.pi/2, np.pi/2, 200)
    for lon_deg in range(0, 360, step):
        l = np.radians(lon_deg)
        pts = np.column_stack([
            R_E * 1.001 * np.cos(lat) * np.cos(l),
            R_E * 1.001 * np.cos(lat) * np.sin(l),
            R_E * 1.001 * np.sin(lat) * np.ones_like(lat)
        ])
        lines.append(pts)

    return lines

def make_orbit_track(inc, alt, n=200):
    angles = np.linspace(0, 2*np.pi, n)
    return np.array([satellite_position(a, inc, alt) for a in angles])

def make_fov_cone_mesh(sat_pos, alt, fov_half, n_rays=48):
    nadir, perp1, perp2 = make_cone_basis(sat_pos)
    cone_r = np.tan(fov_half) * alt
    rim_pts = []
    for theta in np.linspace(0, 2*np.pi, n_rays, endpoint=False):
        rim = sat_pos + nadir*alt + (perp1*np.cos(theta) + perp2*np.sin(theta)) * cone_r
        rim_pts.append(rim)
    rim_pts = np.array(rim_pts)

    apex = sat_pos
    rim_center = rim_pts.mean(axis=0)
    vertices = np.vstack([apex, rim_center, rim_pts])

    faces = []
    for i in range(n_rays):
        j = (i + 1) % n_rays
        faces += [3, 0, i + 2, j + 2]  # side triangle
        faces += [3, 1, j + 2, i + 2]  # base triangle

    mesh = pv.PolyData()
    mesh.points = vertices
    mesh.faces = np.array(faces)
    return mesh

def make_footprint_mesh(sat_pos, alt, fov_half, n=128):
    nadir, perp1, perp2 = make_cone_basis(sat_pos)
    swath_angle = swath_radius(alt, fov_half) / R_E
    pts = []
    for theta in np.linspace(0, 2*np.pi, n):
        tangent = perp1*np.cos(theta) + perp2*np.sin(theta)
        tangent /= np.linalg.norm(tangent)
        c, s = np.cos(swath_angle), np.sin(swath_angle)
        rotated = (nadir*c
                   + np.cross(tangent, nadir)*s
                   + tangent * np.dot(tangent, nadir) * (1 - c))
        pts.append(-rotated * R_E * 1.002)
    pts.append(pts[0])  # close the loop
    return pv.Spline(np.array(pts), n_points=n)

def make_nadir_line(sat_pos):
    nadir_dir = -sat_pos / np.linalg.norm(sat_pos)
    ground_pt = nadir_dir * R_E
    return pv.Line(sat_pos, ground_pt)

def make_sat_mesh(sat_pos, radius=90):
    return pv.Sphere(radius=radius, center=sat_pos)

def nadir_lat_lon(sat_pos):
    n = -sat_pos / np.linalg.norm(sat_pos)
    lat = np.degrees(np.arcsin(n[2]))
    lon = np.degrees(np.arctan2(n[1], n[0]))
    return lat, lon