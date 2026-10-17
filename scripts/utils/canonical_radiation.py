"""Exact endpoint bookkeeping fixed by tep-rules.md, Rule 16.

Observer convention A_0=1, cosmological endpoint redshift 1+z=A_0/A_e.
These maps implement the stipulated theory. They are not a waveform derivation
or a population likelihood, and do not make GW-derived redshifts independent.
No tunable coupling or expansion history enters these ratios.
"""
import numpy as np

MODEL_ID = 'TEP_RULE16_EXACT_ENDPOINT_V1'


def siren_distance_ratio(z):
    """Xi = d_L^GW/d_L^matter = A_e = 1/(1+z)."""
    z = np.asarray(z, dtype=float)
    if np.any(~np.isfinite(z)) or np.any(z <= -1):
        raise ValueError('Endpoint redshift must be finite and greater than -1')
    return 1. / (1. + z)


def _physical_value(value):
    value = np.asarray(value, dtype=float)
    if np.any(~np.isfinite(value)) or np.any(value < 0):
        raise ValueError('Mass or distance must be finite and nonnegative')
    return value


def einstein_frame_source_mass(matter_mass, z):
    return _physical_value(matter_mass) * siren_distance_ratio(z)


def gr_detector_frame_mass(matter_mass, z):
    return einstein_frame_source_mass(matter_mass, z)


def gr_reported_source_mass(matter_mass, z):
    return _physical_value(matter_mass) * siren_distance_ratio(z)**2


def matter_mass_from_gr_reported_source_mass(gr_source_mass, z):
    return _physical_value(gr_source_mass) / siren_distance_ratio(z)**2


def matter_mass_from_catalog_source_mass(gr_source_mass, z_catalog, z_true):
    return (_physical_value(gr_source_mass) / siren_distance_ratio(z_catalog)
            / siren_distance_ratio(z_true))


def matter_distance_from_gr_siren_distance(gr_distance, z):
    return _physical_value(gr_distance) / siren_distance_ratio(z)


def event_identity(event):
    name = event.get('event_name') or event.get('commonName') or event.get('event')
    if not name or name == 'unknown':
        raise ValueError('Event identity is required; do not silently merge unknown events')
    return str(name)


def redshift_provenance(event):
    """Classify cached inputs without treating a host posterior as raw galaxy data."""
    source = str(event.get('redshift_source') or '')
    if event.get('redshift') is None:
        return 'missing'
    if 'GWOSC' in source.upper() or 'CIRCULAR' in source.upper():
        return 'circular_gw_distance_redshift'
    if source.startswith('bright_siren:'):
        return 'independent_bright_siren'
    if source.startswith('dark_siren:GLADE') or source.startswith('dark_siren:DESI'):
        return 'host_catalog_requires_joint_likelihood'
    return 'unverified'
