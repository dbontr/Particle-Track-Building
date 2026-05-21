from __future__ import annotations

import copy
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd
from trackml.score import score_event

import trackml_reco.data as trk_data
import trackml_reco.metrics as trk_metrics
from trackml_reco.app.cli import build_parser
from trackml_reco.app.constants import BRANCHER_MAP
from trackml_reco.app.events import resolve_event_paths
from trackml_reco.app.logging_utils import apply_plotting_guard, setup_logging
from trackml_reco.app.reporting import EventSummary, RunSummary
from trackml_reco.config import (
    export_legacy_payload,
    inject_layer_surfaces,
    load_runtime_config,
    runtime_brancher_params,
)
from trackml_reco.optimization.core import optimize_brancher
from trackml_reco.parallel_track_builder import CollaborativeParallelTrackBuilder
from trackml_reco.profiling import prof
from trackml_reco.track_builder import TrackBuilder


def compute_layer_surfaces(
    hits: pd.DataFrame,
) -> Dict[Tuple[int, int], Mapping[str, float | np.ndarray]]:
    surfaces: Dict[Tuple[int, int], Mapping[str, float | np.ndarray]] = {}
    grouped = hits.groupby(["volume_id", "layer_id"], sort=False)
    for (vol, lay), g in grouped:
        z = g["z"].to_numpy(dtype=float, copy=False)
        x = g["x"].to_numpy(dtype=float, copy=False)
        y = g["y"].to_numpy(dtype=float, copy=False)
        r = np.sqrt(x * x + y * y)
        z_span = float(np.max(z) - np.min(z))
        r_span = float(np.max(r) - np.min(r))
        if z_span < 0.1 * max(r_span, 1e-12):
            z0 = float(np.mean(z))
            surfaces[(vol, lay)] = {
                "type": "disk",
                "n": np.array([0.0, 0.0, 1.0], dtype=float),
                "p": np.array([0.0, 0.0, z0], dtype=float),
            }
        else:
            surfaces[(vol, lay)] = {"type": "cylinder", "R": float(np.mean(r))}
    return surfaces


def _deep_update(d: dict, u: dict) -> dict:
    out = dict(d)
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def run(argv: List[str] | None = None) -> RunSummary:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    event_paths = resolve_event_paths(args.file, args.n_events)
    if not event_paths:
        raise FileNotFoundError(f"No event files matched: {args.file}")

    if args.optimize and len(event_paths) > 1:
        logging.warning(
            "Optimize mode uses only the first event (%s); ignoring %d others.",
            event_paths[0].name,
            len(event_paths) - 1,
        )
        event_paths = event_paths[:1]

    apply_plotting_guard(args.plot or args.extra_plots)

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    runtime_cfg = load_runtime_config(cfg_path)

    if args.optimize:
        brancher_key = args.brancher
        ev_path = event_paths[0]
        particles, truth, hits, cells, pt_cut_hits = trk_data.load_and_preprocess(
            str(ev_path), n_events=1, pt_threshold=args.pt
        )
        layer_surfaces = compute_layer_surfaces(hits)
        cfg_with_surfaces = inject_layer_surfaces(runtime_cfg, layer_surfaces)
        legacy_cfg = export_legacy_payload(cfg_with_surfaces)

        result = optimize_brancher(
            brancher_key=brancher_key,
            trees=trk_data.layer_trees,
            layer_surfaces=layer_surfaces,
            particles=particles,
            truth=truth,
            cfg=legacy_cfg,
            metric=args.opt_metric,
            n_iters=args.opt_iterations,
            n_init=args.opt_n_init,
            space_path=Path(args.opt_space),
            max_seeds=args.opt_max_seeds,
            use_parallel_builder=args.opt_parallel,
            parallel_time_budget_s=args.opt_parallel_time_budget,
            random_seed=args.opt_seed,
            history_out=Path(args.opt_history) if args.opt_history else None,
            skopt_kind=args.opt_skopt_kind,
            plot_out=Path(args.opt_plot) if args.opt_plot else None,
            metric_aggregator=args.opt_aggregator,
            n_best_tracks=args.opt_n_best_tracks,
            tol=args.opt_tol,
        )

        logging.info("Optimization done: best %s=%.6f", args.opt_metric, result.best_value)
        logging.info("Best params: %s", result.best_params)

        if args.opt_out:
            out_cfg = copy.deepcopy(legacy_cfg)
            key_map = {
                "ekf": "ekf_config",
                "astar": "ekfastar_config",
                "aco": "ekfaco_config",
                "pso": "ekfpso_config",
                "sa": "ekfsa_config",
                "ga": "ekfga_config",
                "hungarian": "ekfhungarian_config",
            }
            cfg_key = key_map[brancher_key]
            out_cfg[cfg_key] = _deep_update(out_cfg.get(cfg_key, {}), result.best_params)
            Path(args.opt_out).write_text(json.dumps(out_cfg, indent=2))
            logging.info("Wrote best config to %s", args.opt_out)

        return RunSummary(events=[])

    event_summaries: list[EventSummary] = []

    for idx, ev_path in enumerate(event_paths, start=1):
        logging.info("[%d/%d] Processing event: %s", idx, len(event_paths), ev_path)

        t_load0 = time.time()
        particles, truth, hits, cells, pt_cut_hits = trk_data.load_and_preprocess(
            str(ev_path), n_events=1, pt_threshold=args.pt
        )
        t_load1 = time.time()

        layer_surfaces = compute_layer_surfaces(hits)
        t_surf1 = time.time()

        cfg_local = inject_layer_surfaces(copy.deepcopy(runtime_cfg), layer_surfaces)

        brancher_key = args.brancher
        brancher_cls = BRANCHER_MAP[brancher_key]

        builder_cls = CollaborativeParallelTrackBuilder if args.parallel else TrackBuilder
        logging.info(
            "Building with brancher=%s (%s), parallel=%s",
            brancher_key,
            brancher_cls.__name__,
            args.parallel,
        )

        brancher_cfg = runtime_brancher_params(cfg_local, brancher_key)
        ekf_defaults = runtime_brancher_params(cfg_local, "ekf")
        brancher_cfg = {**ekf_defaults, **brancher_cfg}

        track_builder = builder_cls(
            hits=hits,
            truth=truth,
            brancher_cls=brancher_cls,
            brancher_kwargs=brancher_cfg,
        )

        t_build0 = time.time()
        with prof(args.profile, out_path=args.profile_out):
            tracks = track_builder.build_tracks_from_truth(
                max_seeds=args.debug_n,
                max_tracks_per_seed=int(brancher_cfg.get("num_branches", 30)),
                max_branches=int(brancher_cfg.get("survive_top", 12)),
                jitter_sigma=0.0,
            )
        t_build1 = time.time()

        if idx == 1 and args.plot:
            import trackml_reco.plotting as trk_plot  # noqa: WPS433

            trk_plot.plot_seeds(track_builder, show=True, max_seeds=args.debug_n)

        stats = track_builder.get_track_statistics()
        logging.info(
            "Built %d tracks (%d completed)", stats["total_tracks"], stats["completed_tracks"]
        )

        all_hit_ids: List[int] = []
        mses: List[float] = []
        pct_hits_list: List[float] = []

        top_tracks = track_builder.get_best_tracks(n=5)
        truth_xyz_by_pid = {
            int(pid): g[["x", "y", "z"]].to_numpy(dtype=float, copy=False)
            for pid, g in truth.groupby("particle_id", sort=False)
        }
        truth_rows_by_pid = {int(pid): g for pid, g in truth.groupby("particle_id", sort=False)}

        t_eval0 = time.time()
        for i, track in enumerate(top_tracks, start=1):
            traj = np.asarray(track.trajectory, dtype=float)
            pid = int(track.particle_id)
            truth_xyz = truth_xyz_by_pid.get(pid)
            truth_particle = truth_rows_by_pid.get(pid)
            if truth_xyz is None or truth_particle is None or truth_xyz.size == 0:
                logging.warning("No truth hits for PID=%s", track.particle_id)
                continue

            m = trk_metrics.compute_metrics(
                traj, truth_xyz, tol=0.005, names=("mse", "recall", "precision", "f1")
            )
            mse, recall, precision, f1 = trk_metrics.unpack(m, "mse", "recall", "precision", "f1")

            mses.append(float(mse))
            pct_hits_list.append(float(recall))

            logging.info(
                "Track %d (PID=%s): MSE=%.3f | recall=%.1f%% | precision=%.1f%% | F1=%.1f%%",
                i,
                track.particle_id,
                mse,
                recall,
                precision,
                f1,
            )

            for hid in track.hit_ids:
                all_hit_ids.append(int(hid))

            if idx == 1 and args.plot and i <= 3:
                import trackml_reco.plotting as trk_plot  # noqa: WPS433

                trk_plot.plot_best_track_3d(track_builder, track, truth_particle, i)

        t_eval1 = time.time()

        if not all_hit_ids:
            if idx == 1 and args.plot:
                import trackml_reco.plotting as trk_plot  # noqa: WPS433

                timing = {
                    "load+preprocess": t_load1 - t_load0,
                    "layer surfaces": t_surf1 - t_load1,
                    "build": t_build1 - t_build0,
                    "evaluation": t_eval1 - t_eval0,
                }
                trk_plot.plot_timing_summary(timing, title=f"Pipeline timing ({ev_path.name})")

            logging.warning("No tracks were successfully built for event %s.", ev_path.name)
            event_summaries.append(
                EventSummary(event_name=ev_path.name, score=0.0, avg_mse=None, avg_pct_hits=None)
            )
            continue

        submission_df = pd.DataFrame(
            {
                "hit_id": np.asarray(all_hit_ids, dtype=np.int64),
                "track_id": np.ones(len(all_hit_ids), dtype=np.int64),
            }
        ).drop_duplicates(subset=["hit_id"], keep="first")

        score = float(score_event(truth, submission_df))

        avg_mse = float(np.mean(mses)) if mses else None
        avg_pct_hits = float(np.mean(pct_hits_list)) if pct_hits_list else None

        if avg_mse is not None:
            logging.info(
                "Event %s: Average MSE over %d tracks: %.3f", ev_path.name, len(mses), avg_mse
            )
        if avg_pct_hits is not None:
            logging.info(
                "Event %s: Average %%hits over %d tracks: %.1f%%",
                ev_path.name,
                len(pct_hits_list),
                avg_pct_hits,
            )
        logging.info("Event %s: Score: %s", ev_path.name, score)

        if idx == 1 and args.plot:
            import trackml_reco.plotting as trk_plot  # noqa: WPS433

            timing = {
                "load+preprocess": t_load1 - t_load0,
                "layer surfaces": t_surf1 - t_load1,
                "build": t_build1 - t_build0,
                "evaluation": t_eval1 - t_eval0,
            }
            trk_plot.plot_timing_summary(timing, title=f"Pipeline timing ({ev_path.name})")

        event_summaries.append(
            EventSummary(
                event_name=ev_path.name,
                score=score,
                avg_mse=avg_mse,
                avg_pct_hits=avg_pct_hits,
            )
        )

    summary = RunSummary(events=event_summaries)
    if summary.events:
        logging.info("==== Aggregate over %d event(s) ====" % len(summary.events))
        logging.info("Mean score: %.6f", summary.mean_score)
        if summary.mean_event_mse is not None:
            logging.info("Mean of per-event avg MSE: %.6f", summary.mean_event_mse)
        if summary.mean_event_pct_hits is not None:
            logging.info("Mean of per-event avg %%hits: %.3f%%", summary.mean_event_pct_hits)
    return summary


def main(argv: List[str] | None = None) -> None:
    run(argv)


__all__ = ["build_parser", "compute_layer_surfaces", "run", "main"]
