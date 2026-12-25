from __future__ import annotations

import warnings
from collections.abc import Iterator

import h5py
import numpy as np
import torch
from torch import nn

from BIBgen.features import N_SCALAR_FEATURES
from BIBgen.preprocessing import Sphering

def generate_sphered(
    model : nn.Module,
    n_members : int,
    device : torch.device,
    schedule : torch.Tensor | None = None,
    demo : bool = False,
    verbosity : int = 0
):
    """
    Run the denoising procedure on white noise.
    Does not reverse the preprocessing on the output in any way.
    Requires a fixed number of hits

    Parameters
    ----------
    model : nn.Module
        Denoising model
    n_members : int
        Number of hits to appear in this event
    device : torch.Device
        device on which to perform, usually torch.device("cuda") or torch.device("cpu")
    schedule : torch.Tensor | None
        If model does not predict variances, then the noise schedule msut be provided in lieu of it
    demo : bool
        While denoising, whether to sample from N(mu, std) or just choose mu. Note setting the latter often risks collapse of the distribution.
    verbosity : bool
        Print diagnostics for white noise and step wise results

    Returns
    -------
    event : torch.Tensor
        The generated event with shape (n_members, N_SCALAR_FEATURES)

    Raises
    ------
    ValueError
        If model does not predict variances and schedule is not provided
    RuntimeError
        If variances predicted by model become non-finite
    """
    model = model.to(device)
    current_event = torch.normal(mean=0, std=1, size=(n_members, N_SCALAR_FEATURES), device=device)
    if verbosity >= 1:
        print("White noise:", current_event[:10])

    with torch.inference_mode():
        for tau in torch.arange(model.n_timesteps-1, -1, -1, device=device):
            result = model(current_event, tau)

            if schedule is None:
                if len(result) != 2:
                    raise ValueError("If schedule is not provided, result should be mu and var")
                mu, var = result
                if not torch.isfinite(var).all():
                    print("Non-finite var at tau", tau, flush=True)
                    raise RuntimeError("var has NaN/Inf")
                if (var <= 0).any():
                    print("Non-positive var at tau", tau, "min", var.min().item(), flush=True)
            else:
                mu = result
                var = schedule[tau]

            current_event = torch.normal(mean=mu, std=torch.sqrt(var)) if not demo else mu

            if verbosity >= 2:
                print("tau", tau,
                "mu mean", mu.abs().mean().item(), "mu max", mu.abs().max().item(),
                "var mean", var.mean().item(), "var max", var.max().item(),
                "x max", current_event.abs().max().item(),
                "x mean", current_event.abs().mean().item(),
                flush=True)
                print("    per-column |x| max", current_event.abs().amax(dim=0).tolist(),
                "| mu max", mu.abs().amax(dim=0).tolist(),
                "| var max", (var.amax(dim=0).tolist() if var.dim() > 0 else var.item()),
                flush=True)

    return current_event

class Generator:
    """
    Generate an arbitrary number of events in physical units, with sizes drawn from
    the empirical hit-count distribution of a training file.

    The hit-count distribution, the sphering transformation and the `log_energy` and
    `log_time` flags are computed once with `calculate_cache` and stored with `save_cache`, so
    generation jobs only need the small `.npz` cache, not the (large) training HDF5.
    """

    def __init__(self) -> None:
        self.model: nn.Module | None = None
        self.schedule: torch.Tensor | None = None
        self.device: torch.device | None = None

        self.sphering: Sphering | None = None
        self.log_energy: bool | None = None
        self.log_time: bool | None = None
        self.sorted_nhits: np.ndarray | None = None

    def infer_log_energy(self):
        return bool(self.sphering.mu[0] < 0)

    def _resolve_log_time(self, stored_log_time, path: str) -> bool:
        """Return the stored `log_time` flag, refusing to guess it for data that has a time feature."""
        if stored_log_time is not None:
            return bool(stored_log_time)
        if len(self.sphering.mu) > 4:
            msg = (f"{path} has a time feature but no log_time flag; recalculate the cache "
                   "from a raw_* training file that stores it")
            raise ValueError(msg)
        return False

    def infer_phi_bound(self) -> float:
        """
        Infer the half-width of the training phi slice from the sphering.

        Assumes the slice is `|phi| <= phi_bound` and uniformly populated, for which
        `std(phi) = phi_bound / sqrt(3)`.

        Returns
        -------
        phi_bound : float
            Estimated half-width of the slice in radians, at most pi

        Raises
        ------
        ValueError
            If the cache has not been calculated or loaded
        """
        if self.sphering is None:
            msg = "Cache must be calculated or loaded before inferring the phi bound"
            raise ValueError(msg)
        return min(float(np.sqrt(3) * self.sphering.std[1]), np.pi)

    def load_model(self, model: nn.Module, device: torch.device, schedule: torch.Tensor | None = None) -> None:
        """
        Attach a trained denoiser.

        Parameters
        ----------
        model : nn.Module
            Denoising model
        device : torch.device
            Device on which to generate
        schedule : torch.Tensor | None
            Noise schedule; required if the model does not predict variances
        """
        self.model = model
        self.schedule = schedule
        self.device = device

    def calculate_cache(self, training_file: str) -> None:
        """
        Read the hit-count distribution, sphering and log flags from a training file.

        Only dataset shapes are read, so no hit data is loaded into memory. If the file
        predates the `log_energy` attribute, the flag is inferred with `infer_log_energy`
        and a warning is issued.

        Parameters
        ----------
        training_file : str
            Path to a `raw_*` or `diffused_*` HDF5 file with `training`, `validation`
            and `transformation` groups

        Raises
        ------
        ValueError
            If the file has a time feature but no `log_time` attribute (as in `diffused_*` files)
        """
        assert training_file.endswith(".hdf5")
        nhits: list[int] = []
        with h5py.File(training_file, "r") as f:
            for group in ("training", "validation"):
                nhits.extend(f[group][evt]["tau0"].shape[0] for evt in f[group])

            mu = np.array(f["transformation/mu"])
            std = np.array(f["transformation/std"])
            stored_log_energy = f["transformation"].attrs.get("log_energy")
            stored_log_time = f["transformation"].attrs.get("log_time")

        self.sphering = Sphering(mu, std)
        if stored_log_energy is None:
            self.log_energy = self.infer_log_energy()
            warnings.warn(
                f"{training_file} has no log_energy attribute; inferred log_energy={self.log_energy} "
                f"from energy mean {mu[0]:.3g}",
                stacklevel=2,
            )
        else:
            self.log_energy = bool(stored_log_energy)
        self.log_time = self._resolve_log_time(stored_log_time, training_file)
        self.sorted_nhits = np.sort(np.array(nhits))

    def save_cache(self, outpath: str) -> None:
        """
        Save the hit-count distribution, sphering and log flags to an `.npz` file.

        Raises
        ------
        ValueError
            If `calculate_cache` or `load_cache` has not been run
        """
        if self.sorted_nhits is None or self.sphering is None or self.log_energy is None:
            msg = "No cache to be saved; run calculate_cache or load_cache first"
            raise ValueError(msg)
        assert outpath.endswith(".npz")
        np.savez(
            outpath,
            sorted_nhits=self.sorted_nhits,
            mu=self.sphering.mu,
            std=self.sphering.std,
            log_energy=self.log_energy,
            log_time=bool(self.log_time),
        )

    def load_cache(self, inpath: str) -> None:
        """
        Load a cache written by `save_cache`.

        Caches written before `log_energy` was stored have it inferred with
        `infer_log_energy`, with a warning.

        Raises
        ------
        ValueError
            If the cache has a time feature but predates the `log_time` flag
        """
        assert inpath.endswith(".npz")
        with np.load(inpath) as fin:
            self.sorted_nhits = fin["sorted_nhits"]
            mu = fin["mu"]
            self.sphering = Sphering(mu, fin["std"])
            if "log_energy" in fin.files:
                self.log_energy = bool(fin["log_energy"])
            else:
                self.log_energy = self.infer_log_energy()
                warnings.warn(
                    f"{inpath} has no log_energy entry; inferred log_energy={self.log_energy}",
                    stacklevel=2,
                )
            stored_log_time = fin["log_time"] if "log_time" in fin.files else None
            self.log_time = self._resolve_log_time(stored_log_time, inpath)

    def unsphere(self, sphered: torch.Tensor) -> np.ndarray:
        """
        Map a sphered event back to physical units `(E [GeV], phi, s [mm], z [mm], t [ns])`.

        Undoes the sphering, then inverts ln(E) and ln(1+t) if the features were stored as such.

        Parameters
        ----------
        sphered : torch.Tensor
            Sphered event of shape `(n_hits, N_SCALAR_FEATURES)`

        Returns
        -------
        event : numpy.ndarray
            Event of shape `(n_hits, N_SCALAR_FEATURES)` in physical units, float32
        """
        if self.sphering is None or self.log_energy is None:
            msg = "Cache must be calculated or loaded before unsphering"
            raise ValueError(msg)
        mu = np.asarray(self.sphering.mu, dtype=np.float64)
        std = np.asarray(self.sphering.std, dtype=np.float64)
        event = std * sphered.cpu().numpy().astype(np.float64) + mu  # Sphering.untransform
        if self.log_energy:
            event[:, 0] = np.exp(event[:, 0])
        if self.log_time:
            event[:, 4] = np.expm1(event[:, 4])
        return event.astype(np.float32)

    def generate_files(self, nevents: int, rng: np.random.Generator | None = None) -> Iterator[np.ndarray]:
        """
        Generate events lazily, one at a time, so that memory does not grow with `nevents`.

        Event sizes are sampled from a piecewise-linear interpolation of the empirical
        quantile function of the cached hit counts. Each event is unsphered with `unsphere`,
        so the output is directly comparable to the `test` group with `exp` applied to
        its energy if `log_energy` is set.

        Parameters
        ----------
        nevents : int
            Number of events to generate
        rng : numpy.random.Generator | None
            Source of randomness for the event sizes (fresh entropy if None)

        Yields
        ------
        event : numpy.ndarray
            Event of shape `(n_hits, N_SCALAR_FEATURES)` in physical units
            `(E [GeV], phi, s [mm], z [mm], t [ns])`
        """
        if self.sorted_nhits is None or self.sphering is None or self.log_energy is None:
            msg = "Cache must be calculated or loaded before generating"
            raise ValueError(msg)
        if self.model is None or self.device is None:
            msg = "Model must be loaded before generating"
            raise ValueError(msg)
        rng = rng if rng is not None else np.random.default_rng()

        n_training_events = len(self.sorted_nhits)
        cum_prob = (np.arange(n_training_events) + 0.5) / n_training_events
        gen_nhits = np.interp(rng.uniform(size=nevents), cum_prob, self.sorted_nhits).round().astype(int)

        for n in gen_nhits:
            yield self.unsphere(generate_sphered(self.model, int(n), self.device, self.schedule))

    def generate_bx(
        self,
        nfiles : int = 1666,
        rng: np.random.Generator | None = None,
        phi_bound : float | None = None,
        n_staves : int = 12,
    ) -> np.ndarray:
        """
        Generate a full-azimuth bunch crossing by overlaying `nfiles` generated files.

        From each file, a window exactly one stave wide is cut at a random phi and copied
        onto all `n_staves` staves, which tiles the full azimuth. Copies are rotated by whole
        numbers of staves, so every hit keeps its `s`-phi relation. The window centre is
        uniform over one stave width about phi = 0, so the seams between copies are uniform
        in phi over many files, and windows never reach past `|phi| = 2*pi / n_staves`,
        which keeps them clear of the edges of the trained slice.

        Parameters
        ----------
        phi_bound : float | None
            Half-width of the trained phi slice (inferred with `infer_phi_bound` if None)
        nfiles : int
            Number of files to overlay
        rng : numpy.random.Generator | None
            Source of randomness for event sizes and window positions (fresh entropy if None)
        n_staves : int
            Number of identical staves around the barrel

        Returns
        -------
        bx : numpy.ndarray
            Hits of shape `(n_hits, N_SCALAR_FEATURES)` in physical units
            `(E [GeV], phi, s [mm], z [mm], t [ns])`

        Raises
        ------
        ValueError
            If the trained slice is not wider than two staves, the reach of the windows
        """
        rng = rng if rng is not None else np.random.default_rng()
        files_iter = self.generate_files(nfiles, rng)

        if phi_bound is None:
            phi_bound = self.infer_phi_bound()

        stave_width = 2 * np.pi / n_staves
        if phi_bound <= stave_width:
            msg = f"phi_bound={phi_bound:.3g} must exceed the stave width {stave_width:.3g}"
            raise ValueError(msg)
        window_starts = rng.uniform(-stave_width, 0, size=nfiles)

        to_overlay = []
        for ifile, file in enumerate(files_iter):
            start = window_starts[ifile]
            window = file[(file[:,1] >= start) & (file[:,1] < start + stave_width)]
            for istave in range(n_staves):
                rotated = window.astype(np.float64)
                rotated[:,1] += istave * stave_width
                # Wrap into [-pi, pi) however many turns out of range phi is
                rotated[:,1] = (rotated[:,1] + np.pi) % (2*np.pi) - np.pi
                to_overlay.append(rotated)

        return np.concatenate(to_overlay)
