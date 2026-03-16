import os
import sys
import uuid
import json
from random import randint
from argparse import ArgumentParser, Namespace

import torch
from tqdm import tqdm

from utils.loss_utils import l1_loss, ssim
from utils.image_utils import psnr
from utils.general_utils import safe_state, get_expon_lr_func
from gaussian_renderer import render, network_gui
from scene import Scene, GaussianModel
from arguments import ModelParams, PipelineParams, OptimizationParams

# -------------------------------------------------------------------------
# Optional dependencies
# -------------------------------------------------------------------------

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except Exception:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except Exception:
    SPARSE_ADAM_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("[WARN] Pillow not installed; PNG eval outputs disabled. "
          "Install with: pip install pillow")

try:
    import wandb
    WANDB_FOUND = True
except ImportError:
    WANDB_FOUND = False
    wandb = None

# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------

def save_image_tensor_as_png(img_tensor: torch.Tensor, save_path: str):
    """
    Save a [C,H,W] float tensor in [0,1] as PNG.
    """
    if not PIL_AVAILABLE:
        return

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img = img_tensor.clamp(0.0, 1.0)
    img = (img * 255.0).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(img).save(save_path)


# -------------------------------------------------------------------------
# Training loop
# -------------------------------------------------------------------------

def training(dataset, opt, pipe,
             testing_iterations,
             saving_iterations,
             checkpoint_iterations,
             checkpoint,
             debug_from):

    if opt.optimizer_type == "sparse_adam" and not SPARSE_ADAM_AVAILABLE:
        sys.exit(
            "Trying to use sparse adam but it is not installed. "
            "Install 3dgs_accel via pip (pip install 3dgs_accel)."
        )

    # ----------------------------
    # Counters
    # ----------------------------
    densify_event_count = 0
    ga_last_applied_state = {"done": False}
    ga_applied_this_iter = {"it": -1}

    total_densify_events = 0
    if opt.densification_interval > 0 and opt.densify_until_iter > opt.densify_from_iter:
        total_densify_events = int((opt.densify_until_iter - opt.densify_from_iter) // opt.densification_interval)
        total_densify_events = max(1, total_densify_events)

    # ----------------------------
    # Historical snapshot buffer
    # ----------------------------
    # Snapshot zamanlaması eğitimin en başında tamamen önceden hesaplanır:
    #   1. GA hangi iterasyonlarda çalışacak? → opacity_reset_interval katları
    #      (ve/veya ga_when=last ise son iterasyon)
    #   2. Her GA iterasyonu için geriye pop_size adet, snapshot_interval adımlık
    #      hangi iterasyonlarda snapshot alınacağı hesaplanır.
    #   3. Bu iterasyonlar bir set'e alınır; training loop'ta sadece bu iterasyonlarda
    #      snapshot kaydedilir → sıfır gereksiz kayıt.
    #
    # Her snapshot: {"iter": int, "xyz": Tensor[N,3], "s": Tensor[N,3], "o": Tensor[N,1]}
    # CPU'da tutulur (GPU VRAM korunur). GA başlarken GPU'ya alınır.
    import collections

    _ga_use_hist   = bool(getattr(opt, "ga_use_historical_init", False))
    _snap_interval = max(1, int(getattr(opt, "ga_snapshot_interval", 10)))
    _snap_max      = max(1, int(getattr(opt, "ga_snapshot_max", 64)))

    # snapshot iter → snapshot dict (CPU tensors)
    _snapshot_store: dict = {}   # key: iter (int), value: snapshot dict

    # GA'nın çalışacağı iterasyonları hesapla (opacity_reset + last)
    def _compute_ga_iters() -> list:
        ga_iters = []
        _ga_enabled        = bool(getattr(opt, "ga_enabled", False))
        _ga_when           = str(getattr(opt, "ga_when", "after")).lower()
        _opr_interval      = int(opt.opacity_reset_interval)
        _total_iters       = int(opt.iterations)
        _densify_until     = int(opt.densify_until_iter)
        _opacity_reset_mode = bool(getattr(opt, "ga_on_opacity_reset", False))

        if not _ga_enabled or not _ga_use_hist:
            return ga_iters

        # opacity_reset tetiklenen iterasyonlar (train.py mantığıyla aynı)
        if _opacity_reset_mode:
            # GA sadece opacity_reset anında
            it = _opr_interval
            while it <= _densify_until:
                ga_iters.append(it)
                it += _opr_interval
        elif _ga_when == "last":
            ga_iters.append(_total_iters - 1)
        else:
            # densify eventlerinde — hepsini ekle (conservative: tümü)
            _dn_interval = int(opt.densification_interval)
            _dn_from     = int(opt.densify_from_iter)
            every_n      = max(1, int(getattr(opt, "ga_every_n_densify", 10)))
            count = 0
            it = _dn_from + _dn_interval
            while it <= _densify_until:
                count += 1
                if (count % every_n) == 0:
                    ga_iters.append(it)
                it += _dn_interval

        return sorted(set(ga_iters))

    # Her GA iterasyonu için gereken snapshot iterasyonlarını hesapla
    def _compute_snapshot_iters(ga_iters: list) -> set:
        needed = set()
        for ga_it in ga_iters:
            for i in range(_snap_max):
                snap_it = ga_it - i * _snap_interval
                if snap_it >= 1:
                    needed.add(snap_it)
        return needed

    _ga_iters_list   = _compute_ga_iters()
    _snapshot_needed = _compute_snapshot_iters(_ga_iters_list)

    # GA çağrısı sırasında o iterasyon için gereken snapshot listesini döndürür
    def _get_snapshots_for_ga(current_iter: int) -> list:
        """
        current_iter'dan geriye snap_max adet, snap_interval adımlık
        snapshot'ları döndürür. Mevcut olmayanlar atlanır (hibrit → gaussian_model
        tarafında mutasyonla doldurulacak).
        Dönen liste: yeni → eski sıralı (index 0 = en yakın geçmiş).
        """
        if not _ga_use_hist:
            return None
        result = []
        for i in range(_snap_max):
            snap_it = current_iter - i * _snap_interval
            if snap_it in _snapshot_store:
                result.append(_snapshot_store[snap_it])
        return result if result else None

    if _ga_use_hist:
        print(f"[HistPop] Historical init AKTIF")
        print(f"[HistPop] GA çalışacak iter'lar: {_ga_iters_list[:10]}{'...' if len(_ga_iters_list)>10 else ''}")
        print(f"[HistPop] Snapshot alınacak iter sayısı: {len(_snapshot_needed)}")
        print(f"[HistPop] snapshot_interval={_snap_interval}, snap_max={_snap_max}")

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)

    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    train_cameras = scene.getTrainCameras()
    test_cameras = scene.getTestCameras()

    print(f"[Scene] Train cameras: {len(train_cameras)}")
    print(f"[Scene] Test  cameras: {len(test_cameras)}")

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    use_sparse_adam = (opt.optimizer_type == "sparse_adam") and SPARSE_ADAM_AVAILABLE
    depth_l1_weight = get_expon_lr_func(
        opt.depth_l1_weight_init,
        opt.depth_l1_weight_final,
        max_steps=opt.iterations
    )

    viewpoint_stack = train_cameras.copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    # ✅ Opacity-reset-only mode
    ga_on_opacity_reset_mode = bool(getattr(opt, "ga_on_opacity_reset", False))
    if ga_on_opacity_reset_mode:
        print("[GA MODE] ga_on_opacity_reset=True -> GA will run ONLY at opacity reset, NOT during densification.")

    # -----------------------------------------------------------------------
    # Rotating camera feature log
    # -----------------------------------------------------------------------
    _ga_cam_rotate_every = int(getattr(opt, "ga_cam_rotate_every", 0))
    if _ga_cam_rotate_every > 0:
        print(f"[GA] Rotating eval cameras ENABLED: new set every {_ga_cam_rotate_every} GA generations")
    else:
        print("[GA] Rotating eval cameras DISABLED (fixed camera set throughout GA)")

    for iteration in range(first_iter, opt.iterations + 1):

        # GUI connection
        if network_gui.conn is None:
            network_gui.try_connect()
        while network_gui.conn is not None:
            try:
                net_image_bytes = None
                (custom_cam,
                 do_training,
                 pipe.convert_SHs_python,
                 pipe.compute_cov3D_python,
                 keep_alive,
                 scaling_modifier) = network_gui.receive()

                if custom_cam is not None:
                    net_image = render(
                        custom_cam,
                        gaussians,
                        pipe,
                        background,
                        scaling_modifier=scaling_modifier,
                        use_trained_exp=dataset.train_test_exp,
                        separate_sh=SPARSE_ADAM_AVAILABLE
                    )["render"]
                    net_image_bytes = memoryview(
                        (torch.clamp(net_image, 0.0, 1.0) * 255)
                        .byte()
                        .permute(1, 2, 0)
                        .contiguous()
                        .cpu()
                        .numpy()
                    )

                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception:
                network_gui.conn = None

        iter_start.record()

        # ----------------------------
        # Gaussian snapshot (historical init için)
        # ----------------------------
        # Yalnızca önceden hesaplanan _snapshot_needed set'inde olan
        # iterasyonlarda snapshot alır — sıfır gereksiz kayıt.
        if _ga_use_hist and (iteration in _snapshot_needed):
            with torch.no_grad():
                snap = {
                    "iter": int(iteration),
                    "xyz": gaussians._xyz.detach().cpu().clone(),
                    "s":   gaussians._scaling.detach().cpu().clone()
                           if hasattr(gaussians, "_scaling") else None,
                    "o":   gaussians._opacity.detach().cpu().clone()
                           if hasattr(gaussians, "_opacity") else None,
                }
            _snapshot_store[int(iteration)] = snap

        # LR update
        gaussians.update_learning_rate(iteration)

        # SH degree increment
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Random train camera select
        if not viewpoint_stack:
            viewpoint_stack = train_cameras.copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        _ = viewpoint_indices.pop(rand_idx)

        # Debug switch
        if (iteration - 1) == debug_from:
            pipe.debug = True

        # Background
        bg = torch.rand((3), device="cuda") if opt.random_background else background

        # Render
        render_pkg = render(
            viewpoint_cam,
            gaussians,
            pipe,
            bg,
            use_trained_exp=dataset.train_test_exp,
            separate_sh=SPARSE_ADAM_AVAILABLE
        )
        image = render_pkg["render"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image *= alpha_mask

        # RGB loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)

        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        psnr_value = psnr(image, gt_image)
        if torch.is_tensor(psnr_value) and psnr_value.numel() > 1:
            psnr_value = psnr_value.mean()

        # Depth regularization
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and getattr(viewpoint_cam, "depth_reliable", False):
            invDepth = render_pkg["depth"]
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()

            Ll1depth_pure = torch.abs((invDepth - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure
            loss += Ll1depth
            Ll1depth = Ll1depth.item()
        else:
            Ll1depth = 0.0

        # Backprop
        loss.backward()
        iter_end.record()

        with torch.no_grad():
            # EMA log
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log

            # Progress bar
            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss_for_log:.7f}",
                    "Depth Loss": f"{ema_Ll1depth_for_log:.7f}"
                })
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # W&B
            if WANDB_FOUND and wandb is not None and wandb.run is not None:
                wandb.log(
                    {
                        "train/iteration": int(iteration),
                        "train/l1_loss": float(Ll1.item()),
                        "train/total_loss": float(loss.item()),
                        "train/psnr": float(psnr_value.item() if hasattr(psnr_value, "item") else psnr_value),
                        "train/ssim": float(ssim_value.item() if hasattr(ssim_value, "item") else ssim_value),
                        "train/iter_time_ms": float(iter_start.elapsed_time(iter_end)),
                        "gaussians/count": int(gaussians.get_xyz.shape[0]),
                    }
                )

            # GA at last iteration
            if (str(getattr(opt, "ga_when", "")).lower() == "last") and (iteration == int(opt.iterations) - 1):
                print(f"\n🧬 GA(last): running at iter={iteration} (max_iter-1)")

                oldN = int(gaussians._xyz.shape[0])

                stats_last = gaussians.ga_refine_after_densify_loss_based(
                    render_fn=render,
                    scene=scene,
                    pipe=pipe,
                    bg=background,
                    l1_loss_fn=l1_loss,
                    ssim_fn=ssim,
                    lambda_dssim=float(opt.lambda_dssim),
                    ga_variant=str(getattr(opt, "ga_variant", "population")),
                    select_pct=float(getattr(opt, "ga_select_pct", 0.05)),
                    select_mode=str(getattr(opt, "ga_select_mode", "eval_visible")),
                    visibility_filter=visibility_filter,
                    oldN_before_densify=oldN,
                    ga_generations=int(getattr(opt, "ga_generations", 2)),
                    pop_size=int(getattr(opt, "ga_pop_size", 16)),
                    tournament_k=int(getattr(opt, "tournament_k", 10)),
                    elite_frac=float(getattr(opt, "ga_elite_frac", 0.10)),
                    crossover_rate=float(getattr(opt, "ga_crossover_rate", 0.7)),
                    mutation_rate=float(getattr(opt, "ga_mutation_rate", 0.15)),
                    crossover_type=str(getattr(opt, "ga_crossover_type", "one_point")),
                    crossover_n_points=int(getattr(opt, "ga_crossover_n_points", 2)),
                    eval_views=int(getattr(opt, "ga_eval_views", 1)),
                    eval_view_mode=str(getattr(opt, "ga_eval_view_mode", "uniform_train")),
                    eval_cam_select_mode=str(getattr(opt, "ga_eval_cam_select_mode", "deterministic")),
                    # ── YENİ PARAMETRE ──
                    ga_cam_rotate_every=int(getattr(opt, "ga_cam_rotate_every", 0)),
                    seed=int(getattr(opt, "seed", 42)),
                    use_piecewise_rates=bool(getattr(opt, "use_piecewise_rates", True)),
                    ga_phase1=float(getattr(opt, "ga_phase1", 0.30)),
                    ga_phase2=float(getattr(opt, "ga_phase2", 0.70)),
                    ga_cross_start=float(getattr(opt, "ga_cross_start", 0.85)),
                    ga_cross_mid=float(getattr(opt, "ga_cross_mid", 0.75)),
                    ga_cross_end=float(getattr(opt, "ga_cross_end", 0.65)),
                    ga_mut_start=float(getattr(opt, "ga_mut_start", 0.25)),
                    ga_mut_mid=float(getattr(opt, "ga_mut_mid", 0.15)),
                    ga_mut_end=float(getattr(opt, "ga_mut_end", 0.08)),
                    do_timing=True,
                    do_plot=bool(getattr(opt, "ga_do_plot", False)),
                    plot_dir=str(getattr(opt, "ga_plot_dir", "ga_debug")),
                    plot_tag=f"last_iter_{iteration}",
                    wandb_run=(wandb.run if (WANDB_FOUND and wandb is not None and wandb.run is not None) else None),
                    ga_step_base=int(1e9),

                    guided_selection=bool(getattr(opt, "ga_guided_selection", False)),
                    guided_top_q=float(getattr(opt, "ga_guided_top_q", 0.90)),
                    guided_score_pow=float(getattr(opt, "ga_guided_score_pow", 1.0)),
                    guided_mix_uniform=float(getattr(opt, "ga_guided_mix_uniform", 0.0)),
                    guided_save_error_maps=bool(getattr(opt, "ga_guided_save_error_maps", False)),
                    guided_save_every=int(getattr(opt, "ga_guided_save_every", 10)),
                    guided_error_dir=str(getattr(opt, "ga_guided_error_dir", "ga_guided_error_maps")),
                    # ── YENİ PARAMETRE ──
                    historical_snapshots=_get_snapshots_for_ga(iteration),
                )

                if stats_last is not None:
                    best_psnr = float(stats_last.get("ga_best_psnr", 0.0))
                    print(f"✅ GA(last) best_psnr={best_psnr:.4f}")

                    if WANDB_FOUND and wandb is not None and wandb.run is not None:
                        wandb.log(
                            {
                                "train/iteration": int(iteration),
                                "train_ga_last/best_psnr": best_psnr,
                                "train_ga_last/best_loss": float(stats_last.get("ga_best_loss", 0.0)),
                            }
                        )

            # Eval/report
            training_report(
                tb_writer,
                iteration,
                Ll1,
                loss,
                l1_loss,
                iter_start.elapsed_time(iter_end),
                testing_iterations,
                scene,
                render,
                (pipe, background, 1.0, SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp),
                dataset.train_test_exp,
                train_cameras,
                test_cameras
            )

            # Save point cloud
            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)

            # ----------------------------
            # DENSIFICATION
            # ----------------------------
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter]
                )
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                do_densify_now = (iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0)

                if do_densify_now:
                    densify_event_count += 1

                    oldN = int(gaussians._xyz.shape[0])
                    next_iter = iteration + int(opt.densification_interval)
                    is_last_densify = (next_iter >= opt.densify_until_iter)

                    # ✅ if ga_on_opacity_reset_mode=True -> do NOT run GA here
                    if not ga_on_opacity_reset_mode:
                        # GA BEFORE
                        maybe_run_ga_for_densify(
                            gaussians=gaussians,
                            iteration=iteration,
                            densify_event_count=densify_event_count,
                            is_last_densify=is_last_densify,
                            opt=opt,
                            render_fn=render,
                            scene=scene,
                            pipe=pipe,
                            background=background,
                            l1_loss_fn=l1_loss,
                            ssim_fn=ssim,
                            visibility_filter=visibility_filter,
                            radii=radii,
                            oldN_before_densify=oldN,
                            stage="before",
                            ga_last_applied_state=ga_last_applied_state,
                            total_densify_events=total_densify_events,
                            ga_applied_this_iter=ga_applied_this_iter,

                            guided_selection=bool(getattr(opt, "ga_guided_selection", False)),
                            guided_top_q=float(getattr(opt, "ga_guided_top_q", 0.90)),
                            guided_score_pow=float(getattr(opt, "ga_guided_score_pow", 1.0)),
                            guided_mix_uniform=float(getattr(opt, "ga_guided_mix_uniform", 0.0)),
                            guided_save_error_maps=bool(getattr(opt, "ga_guided_save_error_maps", False)),
                            guided_save_every=int(getattr(opt, "ga_guided_save_every", 10)),
                            guided_error_dir=str(getattr(opt, "ga_guided_error_dir", "ga_guided_error_maps")),
                            historical_snapshots=_get_snapshots_for_ga(iteration),
                        )

                    # densify itself
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold,
                        0.005,
                        scene.cameras_extent,
                        size_threshold,
                        radii
                    )

                    if not ga_on_opacity_reset_mode:
                        # GA AFTER PRUNE
                        maybe_run_ga_for_densify(
                            gaussians=gaussians,
                            iteration=iteration,
                            densify_event_count=densify_event_count,
                            is_last_densify=is_last_densify,
                            opt=opt,
                            render_fn=render,
                            scene=scene,
                            pipe=pipe,
                            background=background,
                            l1_loss_fn=l1_loss,
                            ssim_fn=ssim,
                            visibility_filter=visibility_filter,
                            radii=radii,
                            oldN_before_densify=oldN,
                            stage="after_prune",
                            ga_last_applied_state=ga_last_applied_state,
                            total_densify_events=total_densify_events,
                            ga_applied_this_iter=ga_applied_this_iter,

                            guided_selection=bool(getattr(opt, "ga_guided_selection", False)),
                            guided_top_q=float(getattr(opt, "ga_guided_top_q", 0.90)),
                            guided_score_pow=float(getattr(opt, "ga_guided_score_pow", 1.0)),
                            guided_mix_uniform=float(getattr(opt, "ga_guided_mix_uniform", 0.0)),
                            guided_save_error_maps=bool(getattr(opt, "ga_guided_save_error_maps", False)),
                            guided_save_every=int(getattr(opt, "ga_guided_save_every", 10)),
                            guided_error_dir=str(getattr(opt, "ga_guided_error_dir", "ga_guided_error_maps")),
                            historical_snapshots=_get_snapshots_for_ga(iteration),
                        )

                        # GA AFTER
                        stats = maybe_run_ga_for_densify(
                            gaussians=gaussians,
                            iteration=iteration,
                            densify_event_count=densify_event_count,
                            is_last_densify=is_last_densify,
                            opt=opt,
                            render_fn=render,
                            scene=scene,
                            pipe=pipe,
                            background=background,
                            l1_loss_fn=l1_loss,
                            ssim_fn=ssim,
                            visibility_filter=visibility_filter,
                            radii=radii,
                            oldN_before_densify=oldN,
                            stage="after",
                            ga_last_applied_state=ga_last_applied_state,
                            total_densify_events=total_densify_events,
                            ga_applied_this_iter=ga_applied_this_iter,

                            guided_selection=bool(getattr(opt, "ga_guided_selection", False)),
                            guided_top_q=float(getattr(opt, "ga_guided_top_q", 0.90)),
                            guided_score_pow=float(getattr(opt, "ga_guided_score_pow", 1.0)),
                            guided_mix_uniform=float(getattr(opt, "ga_guided_mix_uniform", 0.0)),
                            guided_save_error_maps=bool(getattr(opt, "ga_guided_save_error_maps", False)),
                            guided_save_every=int(getattr(opt, "ga_guided_save_every", 10)),
                            guided_error_dir=str(getattr(opt, "ga_guided_error_dir", "ga_guided_error_maps")),
                            historical_snapshots=_get_snapshots_for_ga(iteration),
                        )

                        # W&B log
                        if stats is not None and WANDB_FOUND and wandb is not None and wandb.run is not None:
                            wandb.log(
                                {
                                    "train/iteration": int(iteration),
                                    "train_ga/best_loss": float(stats.get("ga_best_loss", 0.0)),
                                    "train_ga/best_psnr": float(stats.get("ga_best_psnr", 0.0)),
                                },
                            )

            # ----------------------------
            # OPACITY RESET (separate from densification)
            # ----------------------------
            if iteration < opt.densify_until_iter:
                if (iteration % opt.opacity_reset_interval == 0 or
                        (dataset.white_background and iteration == opt.densify_from_iter)):

                    gaussians.reset_opacity()

                    # ✅ ONLY run GA on opacity reset if ga_on_opacity_reset is TRUE
                    if ga_on_opacity_reset_mode:
                        # do not double-run GA in same iter
                        if ga_applied_this_iter.get("it", -1) != int(iteration):

                            print(f"\n🧬 GA(opacity_reset): running at iter={iteration}")

                            oldN = int(gaussians._xyz.shape[0])

                            stats_reset = gaussians.ga_refine_after_densify_loss_based(
                                render_fn=render,
                                scene=scene,
                                pipe=pipe,
                                bg=background,
                                l1_loss_fn=l1_loss,
                                ssim_fn=ssim,
                                lambda_dssim=float(opt.lambda_dssim),
                                ga_variant=str(getattr(opt, "ga_variant", "population")),
                                select_pct=float(getattr(opt, "ga_select_pct", 0.05)),
                                select_mode=str(getattr(opt, "ga_select_mode", "eval_visible")),
                                visibility_filter=visibility_filter,
                                oldN_before_densify=oldN,
                                ga_generations=int(getattr(opt, "ga_generations", 2)),
                                pop_size=int(getattr(opt, "ga_pop_size", 16)),
                                tournament_k=int(getattr(opt, "tournament_k", 10)),
                                elite_frac=float(getattr(opt, "ga_elite_frac", 0.10)),
                                crossover_rate=float(getattr(opt, "ga_crossover_rate", 0.7)),
                                mutation_rate=float(getattr(opt, "ga_mutation_rate", 0.15)),
                                crossover_type=str(getattr(opt, "ga_crossover_type", "one_point")),
                    crossover_n_points=int(getattr(opt, "ga_crossover_n_points", 2)),
                                eval_views=int(getattr(opt, "ga_eval_views", 1)),
                                eval_view_mode=str(getattr(opt, "ga_eval_view_mode", "uniform_train")),
                                eval_cam_select_mode=str(getattr(opt, "ga_eval_cam_select_mode", "deterministic")),
                                # ── YENİ PARAMETRE ──
                                ga_cam_rotate_every=int(getattr(opt, "ga_cam_rotate_every", 0)),
                                seed=int(getattr(opt, "seed", 42)),
                                use_piecewise_rates=bool(getattr(opt, "use_piecewise_rates", True)),
                                ga_phase1=float(getattr(opt, "ga_phase1", 0.30)),
                                ga_phase2=float(getattr(opt, "ga_phase2", 0.70)),
                                ga_cross_start=float(getattr(opt, "ga_cross_start", 0.85)),
                                ga_cross_mid=float(getattr(opt, "ga_cross_mid", 0.70)),
                                ga_cross_end=float(getattr(opt, "ga_cross_end", 0.50)),
                                ga_mut_start=float(getattr(opt, "ga_mut_start", 0.25)),
                                ga_mut_mid=float(getattr(opt, "ga_mut_mid", 0.12)),
                                ga_mut_end=float(getattr(opt, "ga_mut_end", 0.06)),
                                do_timing=True,
                                do_plot=bool(getattr(opt, "ga_do_plot", False)),
                                plot_dir=str(getattr(opt, "ga_plot_dir", "ga_debug")),
                                plot_tag=f"opacity_reset_iter_{iteration}",
                                wandb_run=(wandb.run if (WANDB_FOUND and wandb is not None and wandb.run is not None) else None),
                                ga_step_base=int(2_000_000_000 + iteration),

                                guided_selection=bool(getattr(opt, "ga_guided_selection", False)),
                                guided_top_q=float(getattr(opt, "ga_guided_top_q", 0.90)),
                                guided_score_pow=float(getattr(opt, "ga_guided_score_pow", 1.0)),
                                guided_mix_uniform=float(getattr(opt, "ga_guided_mix_uniform", 0.0)),
                                guided_save_error_maps=bool(getattr(opt, "ga_guided_save_error_maps", False)),
                                guided_save_every=int(getattr(opt, "ga_guided_save_every", 10)),
                                guided_error_dir=str(getattr(opt, "ga_guided_error_dir", "ga_guided_error_maps")),
                                # ── YENİ PARAMETRE ──
                                historical_snapshots=_get_snapshots_for_ga(iteration),
                            )

                            ga_applied_this_iter["it"] = int(iteration)

                            if stats_reset is not None and WANDB_FOUND and wandb is not None and wandb.run is not None:
                                wandb.log({
                                    "train/iteration": int(iteration),
                                    "train_ga_opacity_reset/best_loss": float(stats_reset.get("ga_best_loss", 0.0)),
                                    "train_ga_opacity_reset/best_psnr": float(stats_reset.get("ga_best_psnr", 0.0)),
                                })

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none=True)

                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none=True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none=True)

            # Checkpoint
            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save(
                    (gaussians.capture(), iteration),
                    os.path.join(scene.model_path, f"chkpnt{iteration}.pth")
                )


# -------------------------------------------------------------------------
# Logging / TensorBoard
# -------------------------------------------------------------------------

def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv("OAR_JOB_ID"):
            unique_str = os.getenv("OAR_JOB_ID")
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    print(f"Output folder: {args.model_path}")
    os.makedirs(args.model_path, exist_ok=True)

    with open(os.path.join(args.model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")

    # Weights & Biases init
    if getattr(args, "use_wandb", False):
        if WANDB_FOUND and wandb is not None:
            config_dict = vars(args).copy()
            wandb.init(
                project=getattr(args, "wandb_project", "gaussian-splatting"),
                name=os.path.basename(args.model_path),
                config=config_dict,
                dir=args.model_path
            )

            wandb.define_metric("train/iteration")
            wandb.define_metric("train/*", step_metric="train/iteration")
            wandb.define_metric("gaussians/*", step_metric="train/iteration")
            wandb.define_metric("train_ga/*", step_metric="train/iteration")
            wandb.define_metric("ga/step")
            wandb.define_metric("ga/*", step_metric="ga/step")

            print("Weights & Biases logging enabled")
        else:
            print("Weights & Biases not available: install with `python -m pip install wandb`")

    return tb_writer


# -------------------------------------------------------------------------
# Eval / metrics
# -------------------------------------------------------------------------

def training_report(tb_writer,
                    iteration,
                    Ll1,
                    loss,
                    l1_loss_fn,
                    elapsed,
                    testing_iterations,
                    scene: Scene,
                    renderFunc,
                    renderArgs,
                    train_test_exp,
                    train_cameras,
                    test_cameras):

    # Train loss scalars
    if tb_writer:
        tb_writer.add_scalar("train_loss_patches/l1_loss", Ll1.item(), iteration)
        tb_writer.add_scalar("train_loss_patches/total_loss", loss.item(), iteration)
        tb_writer.add_scalar("iter_time", elapsed, iteration)

    if iteration not in testing_iterations:
        return

    torch.cuda.empty_cache()

    model_path = getattr(scene, "model_path", "./output")
    iter_tag = f"iter_{iteration:06d}"
    eval_root = os.path.join(model_path, "eval", iter_tag)

    validation_configs = [
        {"name": "train", "cameras": train_cameras},
        {"name": "test", "cameras": test_cameras},
    ]

    for config in validation_configs:
        split_name = config["name"]
        cams = config["cameras"]

        if not cams:
            print(f"[ITER {iteration}] Split '{split_name}' has 0 cameras, skipping.")
            continue

        split_dir = os.path.join(eval_root, split_name)
        os.makedirs(split_dir, exist_ok=True)

        print(f"\n[ITER {iteration}] Evaluating split '{split_name}' "
              f"with {len(cams)} views (FULL).")

        sum_l1 = 0.0
        sum_psnr = 0.0
        sum_ssim = 0.0
        per_view_stats = []

        for idx, viewpoint in enumerate(cams):
            image = torch.clamp(
                renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"],
                0.0,
                1.0
            )
            gt_image = torch.clamp(
                viewpoint.original_image.to("cuda"),
                0.0,
                1.0
            )

            if train_test_exp:
                image = image[..., image.shape[-1] // 2:]
                gt_image = gt_image[..., gt_image.shape[-1] // 2:]

            l1_val = l1_loss_fn(image, gt_image).mean().double()
            psnr_val = psnr(image, gt_image).mean().double()

            if FUSED_SSIM_AVAILABLE:
                ssim_val = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0)).double()
            else:
                ssim_val = ssim(image, gt_image).double()

            sum_l1 += l1_val
            sum_psnr += psnr_val
            sum_ssim += ssim_val

            img_name = getattr(viewpoint, "image_name", f"{split_name}_{idx}")
            per_view_stats.append({
                "image_name": img_name,
                "L1": float(l1_val),
                "PSNR": float(psnr_val),
                "SSIM": float(ssim_val),
            })

            save_image_tensor_as_png(
                image,
                os.path.join(split_dir, f"{img_name}_render.png")
            )
            save_image_tensor_as_png(
                gt_image,
                os.path.join(split_dir, f"{img_name}_gt.png")
            )

            if tb_writer and idx < 5:
                tb_writer.add_images(
                    f"{split_name}_view_{img_name}/render",
                    image[None],
                    global_step=iteration
                )
                if iteration == testing_iterations[0]:
                    tb_writer.add_images(
                        f"{split_name}_view_{img_name}/ground_truth",
                        gt_image[None],
                        global_step=iteration
                    )

        mean_l1 = (sum_l1 / len(cams)).item()
        mean_psnr = (sum_psnr / len(cams)).item()
        mean_ssim = (sum_ssim / len(cams)).item()

        print(f"[ITER {iteration}] {split_name} Mean L1  : {mean_l1:.6f}")
        print(f"[ITER {iteration}] {split_name} Mean PSNR: {mean_psnr:.4f} dB")
        print(f"[ITER {iteration}] {split_name} Mean SSIM: {mean_ssim:.4f}")

        if tb_writer:
            tb_writer.add_scalar(
                f"{split_name}/loss_viewpoint - l1_loss",
                mean_l1,
                iteration
            )
            tb_writer.add_scalar(
                f"{split_name}/loss_viewpoint - psnr",
                mean_psnr,
                iteration
            )
            tb_writer.add_scalar(
                f"{split_name}/loss_viewpoint - ssim",
                mean_ssim,
                iteration
            )

        metrics_txt_path = os.path.join(split_dir, "metrics.txt")
        with open(metrics_txt_path, "w") as f:
            f.write(f"Iteration: {iteration}\n")
            f.write(f"Split    : {split_name}\n")
            f.write(f"#Views   : {len(cams)}\n")
            f.write(f"Mean L1  : {mean_l1:.6f}\n")
            f.write(f"Mean PSNR: {mean_psnr:.4f} dB\n")
            f.write(f"Mean SSIM: {mean_ssim:.4f}\n\n")
            f.write("Per-view metrics:\n")
            f.write("image_name, L1, PSNR(dB), SSIM\n")
            for s in per_view_stats:
                f.write(f"{s['image_name']}, {s['L1']:.6f}, {s['PSNR']:.4f}, {s['SSIM']:.4f}\n")

        metrics_json_path = os.path.join(split_dir, "metrics.json")
        with open(metrics_json_path, "w") as f:
            json.dump(
                {
                    "iteration": iteration,
                    "split": split_name,
                    "num_views": len(cams),
                    "mean_L1": mean_l1,
                    "mean_PSNR": mean_psnr,
                    "mean_SSIM": mean_ssim,
                    "per_view": per_view_stats,
                },
                f,
                indent=2
            )

    if tb_writer:
        tb_writer.add_histogram(
            "scene/opacity_histogram",
            scene.gaussians.get_opacity,
            iteration
        )
        tb_writer.add_scalar(
            "total_points",
            scene.gaussians.get_xyz.shape[0],
            iteration
        )

    torch.cuda.empty_cache()


# -------------------------------------------------------------------------
# maybe_run_ga_for_densify helper
# -------------------------------------------------------------------------

def maybe_run_ga_for_densify(
        *,
        gaussians,
        iteration: int,
        densify_event_count: int,
        is_last_densify: bool,
        opt,
        render_fn,
        scene,
        pipe,
        background,
        l1_loss_fn,
        ssim_fn,
        visibility_filter,
        radii,
        oldN_before_densify: int,
        stage: str,
        ga_last_applied_state: dict,
        ga_applied_this_iter: dict,
        total_densify_events: int = 0,
        # guided selection (forwarded)
        guided_selection: bool = False,
        guided_top_q: float = 0.90,
        guided_score_pow: float = 1.0,
        guided_mix_uniform: float = 0.0,
        guided_save_error_maps: bool = False,
        guided_save_every: int = 10,
        guided_error_dir: str = "ga_guided_error_maps",
        # historical init (forwarded)
        historical_snapshots: list = None,
    ):

    if not getattr(opt, "ga_enabled", False):
        return None

    if ga_applied_this_iter is not None and ga_applied_this_iter.get("it", -1) == int(iteration):
        return None

    ga_when = str(getattr(opt, "ga_when", "after")).lower()
    every_n = max(1, int(getattr(opt, "ga_every_n_densify", 10)))

    # mode routing
    if ga_when == "before":
        if stage != "before":
            return None
        if (densify_event_count % every_n) != 0:
            return None

    elif ga_when == "after":
        if stage != "after":
            return None
        if (densify_event_count % every_n) != 0:
            return None

    elif ga_when == "after_prune":
        if stage != "after_prune":
            return None
        if (densify_event_count % every_n) != 0:
            return None

    elif ga_when == "last_after":
        if stage != "after":
            return None
        if not is_last_densify:
            return None
        if ga_last_applied_state.get("done", False):
            return None
        ga_last_applied_state["done"] = True

    elif ga_when == "last_before":
        if stage != "before":
            return None
        if not is_last_densify:
            return None
        if ga_last_applied_state.get("done", False):
            return None
        ga_last_applied_state["done"] = True

    else:
        return None

    stats = gaussians.ga_refine_after_densify_loss_based(
        render_fn=render_fn,
        scene=scene,
        pipe=pipe,
        bg=background,
        l1_loss_fn=l1_loss_fn,
        ssim_fn=ssim_fn,
        lambda_dssim=float(opt.lambda_dssim),
        ga_variant=str(getattr(opt, "ga_variant", "population")),
        select_pct=float(getattr(opt, "ga_select_pct", 0.05)),
        select_mode=str(getattr(opt, "ga_select_mode", "eval_visible")),
        visibility_filter=visibility_filter,
        oldN_before_densify=int(oldN_before_densify),
        ga_generations=int(getattr(opt, "ga_generations", 2)),
        pop_size=int(getattr(opt, "ga_pop_size", 16)),
        crossover_rate=float(getattr(opt, "ga_crossover_rate", 0.7)),
        mutation_rate=float(getattr(opt, "ga_mutation_rate", 0.15)),
        crossover_type=str(getattr(opt, "ga_crossover_type", "mean")),
        crossover_n_points=int(getattr(opt, "ga_crossover_n_points", 2)),
        tournament_k=int(getattr(opt, "tournament_k", 10)),
        elite_frac=float(getattr(opt, "elite_frac", 0.10)),
        eval_views=int(getattr(opt, "ga_eval_views", 1)),
        eval_view_mode=str(getattr(opt, "ga_eval_view_mode", "uniform_train")),
        eval_cam_select_mode=str(getattr(opt, "ga_eval_cam_select_mode", "deterministic")),
        # ── YENİ PARAMETRE ──
        ga_cam_rotate_every=int(getattr(opt, "ga_cam_rotate_every", 0)),

        guided_selection=bool(guided_selection),
        guided_top_q=float(guided_top_q),
        guided_score_pow=float(guided_score_pow),
        guided_mix_uniform=float(guided_mix_uniform),
        guided_save_error_maps=bool(guided_save_error_maps),
        guided_save_every=int(guided_save_every),
        guided_error_dir=str(guided_error_dir),
        # ── YENİ PARAMETRE ──
        historical_snapshots=historical_snapshots,

        seed=int(getattr(opt, "seed", 42)),
        use_piecewise_rates=bool(getattr(opt, "use_piecewise_rates", True)),
        ga_phase1=float(getattr(opt, "ga_phase1", 0.30)),
        ga_phase2=float(getattr(opt, "ga_phase2", 0.70)),
        ga_cross_start=float(getattr(opt, "ga_cross_start", 0.85)),
        ga_cross_mid=float(getattr(opt, "ga_cross_mid", 0.75)),
        ga_cross_end=float(getattr(opt, "ga_cross_end", 0.65)),
        ga_mut_start=float(getattr(opt, "ga_mut_start", 0.25)),
        ga_mut_mid=float(getattr(opt, "ga_mut_mid", 0.15)),
        ga_mut_end=float(getattr(opt, "ga_mut_end", 0.08)),
        do_timing=True,
        do_plot=bool(getattr(opt, "ga_do_plot", False)),
        plot_dir=str(getattr(opt, "ga_plot_dir", "ga_debug")),
        plot_cam_mode="random_one",
        plot_max_res=int(getattr(opt, "ga_plot_max_res", 1024)),
        plot_tag=f"{ga_when}_{stage}_iter_{iteration}",
        progress_cur=int(densify_event_count),
        progress_total=int(total_densify_events) if int(total_densify_events) > 0 else 0,
        wandb_run=(wandb.run if (WANDB_FOUND and wandb is not None and wandb.run is not None) else None),
        ga_step_base=int(((densify_event_count - 1) * 2 + (0 if stage == "before" else 1)) * int(getattr(opt, "ga_generations", 2))),
    )

    if ga_applied_this_iter is not None:
        ga_applied_this_iter["it"] = int(iteration)

    return stats


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")

    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)

    parser.add_argument(
        "--test_iterations",
        nargs="+",
        type=int,
        default=[30000]
    )
    parser.add_argument(
        "--save_iterations",
        nargs="+",
        type=int,
        default=[30000]
    )

    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--disable_viewer", action="store_true", default=False)
    parser.add_argument(
        "--checkpoint_iterations",
        nargs="+",
        type=int,
        default=[]
    )
    parser.add_argument(
        "--start_checkpoint",
        type=str,
        default=None
    )

    parser.add_argument("--use_wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb_project", type=str, default="gaussian-splatting", help="W&B project name")

    # ✅ THE FLAG YOU WANT
    parser.add_argument(
        "--ga_on_opacity_reset",
        action="store_true",
        default=False,
        help="Run GA ONLY on opacity reset, not during densification"
    )

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    safe_state(args.quiet)

    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    dataset = lp.extract(args)
    setattr(dataset, "use_wandb", args.use_wandb)
    setattr(dataset, "wandb_project", args.wandb_project)

    # ✅ IMPORTANT: make sure opt receives the flag
    opt_obj = op.extract(args)
    setattr(opt_obj, "ga_on_opacity_reset", bool(args.ga_on_opacity_reset))

    if bool(getattr(opt_obj, "ga_guided_selection", False)):
        print(
            f"[GA] Guided gaussian selection: ON | "
            f"top_q={float(getattr(opt_obj, 'ga_guided_top_q', 0.90)):.2f} | "
            f"save_maps={bool(getattr(opt_obj, 'ga_guided_save_error_maps', False))} | "
            f"save_every={int(getattr(opt_obj, 'ga_guided_save_every', 10))}"
        )

    training(
        dataset,
        opt_obj,
        pp.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from
    )

    if WANDB_FOUND and wandb is not None and wandb.run is not None:
        wandb.finish()

    print("\nTraining complete.")
