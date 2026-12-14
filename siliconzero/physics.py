from dataclasses import dataclass
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

@dataclass(frozen=True)
class Optics:
    wavelength_nm: float = 193.0
    numerical_aperture: float = 0.75
    pixel_nm: float = 20.0
    resist_threshold: float = 0.35

    def __post_init__(self):
        if not all(np.isfinite([self.wavelength_nm, self.numerical_aperture, self.pixel_nm, self.resist_threshold])) or not (self.wavelength_nm > 0 and 0 < self.numerical_aperture <= 1 and self.pixel_nm > 0 and self.resist_threshold > 0):
            raise ValueError('Invalid optical parameters')
        if self.pixel_nm > self.wavelength_nm / (4 * self.numerical_aperture):
            raise ValueError('Grid undersamples coherent intensity bandwidth')

def aerial(mask, focus_nm=0.0, optics=Optics()):
    """Scalar coherent Fourier imaging; periodic boundaries, ideal circular pupil.

    Binary amplitude mask; paraxial defocus, vacuum wavelength, n=1.
    No per-image normalization: a uniformly transparent mask has unit intensity.
    This is neither a calibrated DUV scanner nor a full EUV simulation.
    """
    m = np.asarray(mask, dtype=float)
    if m.ndim != 2 or not m.size or not np.isfinite(m).all() or np.any((m < 0) | (m > 1)) or not np.isfinite(focus_nm):
        raise ValueError('Expected finite 2-D amplitude mask in [0,1] and finite focus')
    fy = np.fft.fftfreq(m.shape[0], optics.pixel_nm)[:, None]
    fx = np.fft.fftfreq(m.shape[1], optics.pixel_nm)[None, :]
    f2 = fx**2 + fy**2
    pupil = (f2 <= (optics.numerical_aperture / optics.wavelength_nm)**2)
    phase = np.exp(-1j * np.pi * optics.wavelength_nm * focus_nm * f2)
    field = np.fft.ifft2(np.fft.fft2(m) * pupil * phase)
    return np.abs(field)**2

def develop(intensity, dose, optics=Optics()):
    """Threshold proxy for an exposed opening; dose is a relative multiplier."""
    if not np.isfinite(dose) or dose <= 0:
        raise ValueError('Dose must be positive and finite')
    a = np.asarray(intensity)
    if a.ndim != 2 or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError('Expected finite nonnegative 2-D intensity')
    return dose * a >= optics.resist_threshold

def etch_proxy(opening, bias_px):
    """2-D signed lateral bias proxy, not plasma or depth simulation."""
    a = np.asarray(opening, dtype=bool)
    if a.ndim != 2 or bias_px not in (-1, 0, 1):
        raise ValueError('Expected a 2-D opening and bias in {-1,0,1}')
    return binary_erosion(a) if bias_px == -1 else binary_dilation(a) if bias_px == 1 else a.copy()

def metrics(target, printed):
    a, b = np.asarray(target, bool), np.asarray(printed, bool)
    if a.shape != b.shape or a.ndim != 2 or not a.size:
        raise ValueError('Shape mismatch or empty arrays')
    union = np.count_nonzero(a | b)
    return {'iou': float(np.count_nonzero(a & b) / union) if union else 1.0,
            'mismatch_pixels': int(np.count_nonzero(a ^ b)),
            'missing_pixels': int(np.count_nonzero(a & ~b)),
            'extra_pixels': int(np.count_nonzero(~a & b))}
