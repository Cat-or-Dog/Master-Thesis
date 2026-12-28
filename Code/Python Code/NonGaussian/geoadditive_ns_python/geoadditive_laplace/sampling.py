"""Static and dynamic Dynesty 3.2.0 runs, native periodic checkpoints and result files."""

from __future__ import annotations

import math
import os
import pickle
import tempfile
import warnings
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import dynesty
import numpy as np
from threadpoolctl import threadpool_limits

from .model import GeoadditiveModel, NumericalError


def _versions():
    if dynesty.__version__ != "3.2.0":
        raise ImportError("Use dynesty==3.2.0")
    out = {
        "dynesty": dynesty.__version__,
        "numpy": np.__version__,
        "scipy": version("scipy"),
    }
    try:
        out["scikit-sparse"] = version("scikit-sparse")
    except PackageNotFoundError:
        pass
    return out


@dataclass
class _Job:
    """Picklable callbacks keep the same model and counters across process restarts."""

    model: GeoadditiveModel
    signature: str
    settings: dict
    versions: dict = field(default_factory=_versions)
    like_calls: int = 0
    like_seconds: float = 0.0
    prior_calls: int = 0
    prior_seconds: float = 0.0
    failures: int = 0
    newton_iterations: int = 0
    largest_correction: float = 0.0
    constraint_error: float = 0.0
    failure_examples: list = field(default_factory=list)
    seconds: float = 0.0
    started: float | None = None

    def elapsed(self):
        return self.seconds + (
            perf_counter() - self.started if self.started is not None else 0.0
        )

    def __getstate__(self):
        # Exclude downtime between stopping and resuming.
        return {**self.__dict__, "seconds": self.elapsed(), "started": None}

    def loglike(self, theta):
        t = perf_counter()
        self.like_calls += 1
        try:
            c = self.model.evaluate(theta)
            self.newton_iterations += c.iterations
            self.largest_correction = max(self.largest_correction, c.correction)
            self.constraint_error = max(self.constraint_error, c.constraint_error)
            return c.loglike
        except NumericalError as exc:
            self.failures += 1
            if len(self.failure_examples) < 10:
                self.failure_examples.append(str(exc))
            if self.settings["on_failure"] == "raise":
                raise
            if self.failures == 1:
                warnings.warn(
                    f"Rejected a numerical failure. Check the run's failure count. {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return -np.inf
        finally:
            self.like_seconds += perf_counter() - t

    def transform(self, u):
        t = perf_counter()
        self.prior_calls += 1
        try:
            return self.model.prior_transform(u)
        finally:
            self.prior_seconds += perf_counter() - t

    def report(self, results):
        return {
            "versions": self.versions,
            "settings": self.settings,
            "fingerprint": self.signature,
            "wall_seconds": self.elapsed(),
            "like_calls": self.like_calls,
            "like_seconds": self.like_seconds,
            "seconds_per_like": self.like_seconds / max(1, self.like_calls),
            "prior_calls": self.prior_calls,
            "prior_seconds": self.prior_seconds,
            "seconds_per_prior": self.prior_seconds / max(1, self.prior_calls),
            "dynesty_ncall_sum": int(np.sum(results.ncall)),
            "failures": self.failures,
            "failure_examples": self.failure_examples,
            "mean_newton_iterations": self.newton_iterations / max(1, self.like_calls),
            "largest_correction": self.largest_correction,
            "max_constraint_error": self.constraint_error,
            "mean_only": self.model.mean_only,
            "backend": self.model.backend,
            "epsilon": self.model.epsilon,
            "theta_names": self.model.theta_names,
            "logz": float(results.logz[-1]),
            "logzerr": float(results.logzerr[-1]),
        }


def _run(engine, path, every, progress, restoring):
    job = engine._geo_job
    cfg = job.settings
    dynamic = cfg["sampler"] == "dynamic"
    finished = (
        engine.internal_state.name == "RUN_DONE" if dynamic else engine.added_live
    )
    if not finished:
        if job.started is None:
            job.started = perf_counter()
        args = {
            "checkpoint_file": path,
            "checkpoint_every": every,
            "resume": restoring,
            "print_progress": progress,
        }
        if dynamic:
            args.update(
                nlive_init=cfg["nlive"],
                nlive_batch=cfg["nlive_batch"],
                n_effective=cfg["n_effective"],
                dlogz_init=cfg["dlogz"],
                maxbatch=cfg["maxbatch"],
            )
        else:
            args.update(dlogz=cfg["dlogz"])
        # Keep Dynesty's last consistent iteration on interruption. Never serialize
        # a half-updated sampler from inside an exception handler.
        with threadpool_limits(limits=1, user_api="blas"):
            engine.run_nested(**args)
        job.seconds = job.elapsed()
        job.started = None
    results = engine.results
    return job.model, results, job.report(results)


def _path(checkpoint_file, checkpoint_every):
    if not math.isfinite(checkpoint_every) or checkpoint_every < 0:
        raise ValueError("checkpoint_every must be a nonnegative number of seconds")
    if checkpoint_file is None:
        return None
    path = Path(checkpoint_file)
    if path.is_dir():
        raise IsADirectoryError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def _restore(path):
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(f"No checkpoint at {path!r}")
    # Dynesty 3.2's public restore() reads both static and dynamic checkpoint files.
    engine = dynesty.NestedSampler.restore(path)
    job = getattr(engine, "_geo_job", None)
    if job is None or job.versions != _versions():
        raise ValueError(
            "Use a checkpoint from this package with the same dependency versions"
        )
    if job.model.fingerprint() != job.signature:
        raise ValueError("Stored model does not match the checkpoint fingerprint")
    return engine


def resume_nested(checkpoint_file, *, checkpoint_every=60.0, print_progress=True):
    """Continue a trusted checkpoint using all original settings. Return model,results,timing.

    A finished checkpoint simply returns its results. No input data are needed.
    """
    path = _path(checkpoint_file, checkpoint_every)
    return _run(_restore(path), path, checkpoint_every, print_progress, True)


def run_nested(
    model,
    *,
    sampler="static",
    nlive=300,
    dlogz=0.05,
    bound="multi",
    sample="rslice",
    seed=2026,
    nlive_batch=None,
    n_effective=None,
    maxbatch=None,
    checkpoint_file=None,
    checkpoint_every=60.0,
    resume=False,
    print_progress=True,
    on_failure="raise",
):
    """Return (Dynesty Results, timing). Set resume=True with identical options to continue.

    A new run refuses to overwrite a checkpoint. To resume without recreating the
    model, use resume_nested(checkpoint_file). The sampler is serial.
    """
    if sampler not in {"static", "dynamic"} or on_failure not in {"raise", "reject"}:
        raise ValueError(
            "Use sampler='static' or 'dynamic' and on_failure='raise' or 'reject'"
        )
    if (
        not isinstance(nlive, (int, np.integer))
        or nlive < 2
        or not (np.isfinite(dlogz) and dlogz > 0)
    ):
        raise ValueError("nlive must be an integer >= 2 and dlogz must be positive")
    if sampler == "static" and any(
        v is not None for v in (nlive_batch, n_effective, maxbatch)
    ):
        raise ValueError(
            "nlive_batch, n_effective and maxbatch are dynamic-only options"
        )
    for value, minimum in ((nlive_batch, 2), (n_effective, 1), (maxbatch, 0)):
        if value is not None and (
            not isinstance(value, (int, np.integer)) or value < minimum
        ):
            raise ValueError(
                "Invalid dynamic batch size, effective sample target or batch limit"
            )
    path = _path(checkpoint_file, checkpoint_every)
    opts = {
        "sampler": sampler,
        "nlive": int(nlive),
        "dlogz": float(dlogz),
        "bound": bound,
        "sample": sample,
        "seed": seed,
        "nlive_batch": nlive_batch,
        "n_effective": n_effective,
        "maxbatch": maxbatch,
        "on_failure": on_failure,
    }
    if resume:
        engine = _restore(path)
        if (
            engine._geo_job.signature != model.fingerprint()
            or engine._geo_job.settings != opts
        ):
            raise ValueError(
                "Model or run settings changed. Use the original configuration or a fresh path."
            )
    else:
        if path is not None and Path(path).exists():
            raise FileExistsError(
                f"Checkpoint exists at {path}. Resume it or use a new path."
            )
        job = _Job(model, model.fingerprint(), opts)
        cls = (
            dynesty.NestedSampler
            if sampler == "static"
            else dynesty.DynamicNestedSampler
        )
        job.started = perf_counter()
        with threadpool_limits(limits=1, user_api="blas"):
            engine = cls(
                job.loglike,
                job.transform,
                model.ndim,
                nlive=nlive,
                bound=bound,
                sample=sample,
                rstate=np.random.default_rng(seed),
            )
        engine._geo_job = job
        # A static sampler has its live points immediately. A dynamic sampler
        # initializes inside run_nested, so wait for its first timed checkpoint.
        if path is not None and sampler == "static":
            engine.save(path)
    _, results, timing = _run(engine, path, checkpoint_every, print_progress, resume)
    return results, timing


def save_results(path, model, results, timing):
    """Save a final, reloadable fit separately from the sampler checkpoint."""
    if model.fingerprint() != timing["fingerprint"]:
        raise ValueError("The fitted model has changed")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            pickle.dump(
                ("geoadditive-laplace-1", model, results, timing),
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def load_results(path):
    """Load a trusted result file. The return order is model,results,timing."""
    with open(path, "rb") as f:
        version, model, results, timing = pickle.load(f)
    if version != "geoadditive-laplace-1" or _versions() != timing["versions"]:
        raise ValueError("Unexpected results format or dependency versions")
    if model.fingerprint() != timing["fingerprint"]:
        raise ValueError("Saved model fingerprint mismatch")
    return model, results, timing
