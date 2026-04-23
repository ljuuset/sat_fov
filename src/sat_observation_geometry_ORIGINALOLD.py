import sys
import numpy as np
import pyvista as pv
from pyvistaqt import BackgroundPlotter
from PyQt5.QtWidgets import QApplication

R_E = 6371  # km

# --- Orbital mechanics ---

def sat_position(orb_angle, inclination, alt):
    r = R_E + alt
    return np.array([
        r * np.cos(orb_angle),
        r * np.sin(orb_angle) * np.sin(inclination),
        r * np.sin(orb_angle) * np.cos(inclination)
    ])

def swath_radius(alt, fov_half):
    rho = np.arcsin((R_E / (R_E + alt)) * np.sin(np.pi/2 + fov_half))
    gamma = np.pi - (np.pi/2 + fov_half) - rho
    return gamma * R_E

def slant_range(alt, fov_half):
    sin_rho = (R_E / (R_E + alt)) * np.sin(np.pi/2 + fov_half)
    rho = np.arcsin(sin_rho)
    gamma = np.pi - (np.pi/2 + fov_half) - rho
    return np.sin(gamma + fov_half) / np.sin(fov_half) * (R_E + alt) * np.sin(gamma)

# --- Geometry builders ---

def make_cone_basis(sat_pos):
    nadir = -sat_pos / np.linalg.norm(sat_pos)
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
            R_E * 1.001 * np.sin(lat)
        ])
        lines.append(pts)
    return lines

def make_orbit_track(inc, alt, n=200):
    angles = np.linspace(0, 2*np.pi, n)
    return np.array([sat_position(a, inc, alt) for a in angles])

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

# --- Main simulation ---

def run_simulation(alt=600, fov_deg=25, inc_deg=51, n_frames=120):
    fov = np.radians(fov_deg)
    inc = np.radians(inc_deg)

    pl = BackgroundPlotter(window_size=(900, 700), title='Satellite FOV Coverage Cone')
    pl.set_background('#0d1117')

    # Earth
    pl.add_mesh(make_earth_mesh(), color='#1a4d80', opacity=0.85, smooth_shading=True)

    # Lat/lon grid
    for pts in make_lat_lon_grid():
        spline = pv.Spline(pts, n_points=len(pts))
        pl.add_mesh(spline, color='#2a6090', opacity=0.4, line_width=1)

    # Orbit track
    orbit_pts = make_orbit_track(inc, alt)
    orbit_pts = np.vstack([orbit_pts, orbit_pts[0]])
    orbit_spline = pv.Spline(orbit_pts, n_points=400)
    pl.add_mesh(orbit_spline, color='#555555', opacity=0.5, line_width=1)

    # Mutable state dict
    state = {
        'orb_angle':   0.0,
        'sat_actor':   None,
        'cone_actor':  None,
        'foot_actor':  None,
        'nadir_actor': None,
        'txt_actor':   None,
    }

    def add_dynamic_actors(sat_pos):
        sr       = swath_radius(alt, fov)
        sl       = slant_range(alt, fov)
        lat, lon = nadir_lat_lon(sat_pos)

        label = (f"Alt:          {alt} km\n"
                 f"FOV half:     {fov_deg}°\n"
                 f"Swath radius: {sr:.0f} km\n"
                 f"Slant range:  {sl:.0f} km\n"
                 f"Footprint:    {np.pi*sr**2/1e6:.2f} M km²\n"
                 f"Nadir:        {lat:.1f}°, {lon:.1f}°")

        state['sat_actor']   = pl.add_mesh(make_sat_mesh(sat_pos),
                                           color='white', opacity=1.0,
                                           smooth_shading=True)
        state['cone_actor']  = pl.add_mesh(make_fov_cone_mesh(sat_pos, alt, fov),
                                           color='#ea6c3a', opacity=0.25,
                                           smooth_shading=False, show_edges=False)
        state['foot_actor']  = pl.add_mesh(make_footprint_mesh(sat_pos, alt, fov),
                                           color='#ea6c3a', opacity=0.9, line_width=2)
        state['nadir_actor'] = pl.add_mesh(make_nadir_line(sat_pos),
                                           color='white', opacity=0.4,
                                           line_width=1, style='wireframe')

        if state['txt_actor'] is None:
            state['txt_actor'] = pl.add_text(
                label,
                position='upper_left', font_size=10, color='#aaaaaa', font='courier'
            )
        else:
            state['txt_actor'].SetText(2, label)
            pl.render()

    def remove_dynamic_actors():
        for key in ('sat_actor', 'cone_actor', 'foot_actor', 'nadir_actor'):
            if state[key] is not None:
                pl.remove_actor(state[key])
                state[key] = None

    def update_frame():
        state['orb_angle'] = (state['orb_angle'] + (2*np.pi / n_frames)) % (2*np.pi)
        sat_pos = sat_position(state['orb_angle'], inc, alt)
        remove_dynamic_actors()
        add_dynamic_actors(sat_pos)

    # Draw initial frame
    add_dynamic_actors(sat_position(0.0, inc, alt))

    pl.add_callback(update_frame, interval=40)

    app = QApplication.instance() or QApplication(sys.argv)
    sys.exit(app.exec_())


if __name__ == '__main__':
    run_simulation(alt=600, fov_deg=25, inc_deg=51, n_frames=120)