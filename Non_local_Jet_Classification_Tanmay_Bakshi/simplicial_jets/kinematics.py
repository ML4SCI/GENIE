"""Per-constituent and per-jet kinematics from raw four-momenta (px, py, pz, E).

All functions are plain numpy and operate on ONE jet at a time.
"""
import numpy as np

EPS = 1e-8

NODE_FEATURES = [
    "log_pt",        # log transverse momentum of the particle
    "log_e",         # log energy of the particle
    "log_pt_rel",    # log(pT / pT_jet): fraction of the jet's pT carried
    "log_e_rel",     # log(E / E_jet)
    "deta",          # pseudorapidity relative to jet axis
    "dphi",          # azimuth relative to jet axis, wrapped to [-pi, pi]
    "dr",            # angular distance to jet axis sqrt(deta^2 + dphi^2)
]

JET_FEATURES = [
    "log_jet_pt",
    "log_jet_e",
    "jet_mass",
    "n_constituents",
    "girth",         # pT-weighted mean distance of particles from the axis
]


def wrap_phi(dphi):
    """Wrap an angle difference into [-pi, pi)."""
    return (np.asarray(dphi) + np.pi) % (2 * np.pi) - np.pi


def pt_eta_phi(px, py, pz):
    px, py, pz = (np.asarray(a, dtype=np.float64) for a in (px, py, pz))
    pt = np.hypot(px, py)
    eta = np.arcsinh(pz / np.maximum(pt, EPS))
    phi = np.arctan2(py, px)
    return pt, eta, phi


def invariant_mass_sq(e, px, py, pz):
    return e ** 2 - px ** 2 - py ** 2 - pz ** 2


def jet_kinematics(px, py, pz, e):
    """Return (node_feats [N,7], jet_feats [5], deta, dphi, pt, e_arr) for one jet.

    `deta`/`dphi` are returned separately because they are the coordinates
    on which the simplicial complex is built.
    """
    px, py, pz, e = (np.asarray(a, dtype=np.float64) for a in (px, py, pz, e))
    pt, eta, phi = pt_eta_phi(px, py, pz)

    jpx, jpy, jpz, je = px.sum(), py.sum(), pz.sum(), e.sum()
    jpt, jeta, jphi = pt_eta_phi(jpx, jpy, jpz)
    jm2 = invariant_mass_sq(je, jpx, jpy, jpz)
    jmass = np.sqrt(max(jm2, 0.0))

    deta = eta - jeta
    dphi = wrap_phi(phi - jphi)
    dr = np.hypot(deta, dphi)

    node = np.stack([
        np.log(np.maximum(pt, EPS)),
        np.log(np.maximum(e, EPS)),
        np.log(np.maximum(pt, EPS) / jpt),
        np.log(np.maximum(e, EPS) / je),
        deta,
        dphi,
        dr,
    ], axis=1).astype(np.float32)

    jet = np.array([
        np.log(jpt),
        np.log(je),
        jmass,
        float(len(pt)),
        float((pt * dr).sum() / jpt),
    ], dtype=np.float32)
    return node, jet, deta, dphi, pt, (px, py, pz, e)
