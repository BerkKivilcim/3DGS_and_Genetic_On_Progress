#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._depths = ""
        self._resolution = -1
        self._white_background = False
        self.train_test_exp = False
        self.data_device = "cuda"
        self.eval = False
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        self.antialiasing = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser: ArgumentParser):
            # ----------------------------
            # Original 3DGS optimization defaults
            # ----------------------------
            self.iterations = 30_000

            self.position_lr_init = 0.00016
            self.position_lr_final = 0.0000016
            self.position_lr_delay_mult = 0.01
            self.position_lr_max_steps = 30_000

            self.feature_lr = 0.0025
            self.opacity_lr = 0.025
            self.scaling_lr = 0.005
            self.rotation_lr = 0.001

            self.exposure_lr_init = 0.01
            self.exposure_lr_final = 0.001
            self.exposure_lr_delay_steps = 0
            self.exposure_lr_delay_mult = 0.0

            self.percent_dense = 0.01
            self.lambda_dssim = 0.2

            self.densification_interval = 100
            self.opacity_reset_interval = 3000
            self.densify_from_iter = 500
            self.densify_until_iter = 15_000
            self.densify_grad_threshold = 0.0002

            self.depth_l1_weight_init = 1.0
            self.depth_l1_weight_final = 0.01

            self.random_background = False
            self.optimizer_type = "default"

            # ============================================================
            # GA (Genetic Algorithm) hyperparams (NEW)
            # ============================================================

            # master switch
            self.ga_enabled = False
            #self.ga_on_opacity_reset = False
            self.ga_variant = "population"
            self.seed = 42

            # when to run GA relative to densify
            # before:  densify_and_prune'dan önce
            # after:   densify_and_prune'dan sonra
            # last_after: sadece son densify'dan sonra 1 kere
            self.ga_when = "after"  # "before" | "after" | "last_after"
            self.ga_every_n_densify = 10  # before/after modunda her N densify event'te 1

            # ============================================================
            # Guided GA selection (ONLY gaussian selection becomes guided)
            # ============================================================
            self.ga_guided_selection = False         # master switch for guided selection
            self.ga_guided_top_q = 0.90             # top 10% error pixels
            self.ga_guided_score_pow = 1.0          # optional sharpening: 1.0 = no extra sharpening
            self.ga_guided_mix_uniform = 0.0        # 0.0 = fully guided, >0 mixes random/uniform mass
            self.ga_guided_save_error_maps = False  # save masked GT pngs during GA loop
            self.ga_guided_save_every = 10          # save every N GA generations
            self.ga_guided_error_dir = "ga_guided_error_maps"

            # selection (%)
            self.ga_select_pct = 0.05
            # eval_visible: eval kameralarından görünen gauss havuzundan seç
            # visible: sadece current render'da görünenlerden seç (visibility_filter)
            # all: tüm gausslardan seç
            # new_only: sadece son densify ile eklenenlerden seç (oldN_before_densify gerekir)
            self.ga_select_mode = "eval_visible"  # "eval_visible" | "visible" | "all" | "new_only"

            # eval camera choice
            self.ga_eval_views = 1
            self.ga_eval_view_mode = "uniform_train"  # "uniform_train" | "random_train"
            self.ga_eval_cam_select_mode = "random_one"

            # ============================================================
            # ROTATING EVAL CAMERAS (NEW FEATURE)
            # ============================================================
            # Her ga_cam_rotate_every genetik iterasyonda (generation) kamera seti
            # yeniden random seçilir. 0 veya negatif = devre dışı (sabit kameralar).
            # Örnek: ga_eval_views=6, ga_cam_rotate_every=25
            #   -> Gen 0..24:  ilk 6 kamera seti
            #   -> Gen 25..49: yeni rastgele 6 kamera seti
            #   -> Gen 50..74: tekrar yeni 6 kamera seti
            #   -> ...
            self.ga_cam_rotate_every = 0  # 0 = devre dışı (orijinal davranış)

            # ============================================================
            # HISTORICAL POPULATION INIT (NEW FEATURE)
            # ============================================================
            # Aktif olduğunda GA'nın initial populasyonu mevcut state'i mutasyonla
            # bozmak yerine geçmiş iterasyonlardan alınan gerçek gaussian
            # snapshot'larından oluşturulur.
            #
            # ga_use_historical_init: True ise aktif
            # ga_snapshot_interval:   Her kaç train iterasyonunda bir snapshot alınsın
            #                         Örn: 10 → iter 3000, 2990, 2980, ...
            #                         Örn: 20 → iter 3000, 2980, 2960, ...
            # ga_snapshot_max:        Bellekte tutulacak maksimum snapshot sayısı
            #                         (pop_size kadar ayarlamak yeterli)
            self.ga_use_historical_init = False
            self.ga_snapshot_interval   = 10
            self.ga_snapshot_max        = 64

            # GA loop controls
            self.ga_generations = 2
            self.ga_pop_size = 16
            self.ga_elite_frac = 0.20
            self.ga_crossover_rate = 0.7
            self.ga_mutation_rate = 0.15

            # crossover type
            # "mean"      : ağırlıklı ortalama + gürültü
            # "one_point" : tek noktadan böl/karıştır
            # "n_point"   : N noktadan böl/karıştır (ga_crossover_n_points ile)
            # "uniform"   : her gaussian için bağımsız %50 ihtimalle seç
            self.ga_crossover_type     = "one_point"
            self.ga_crossover_n_points = 2  # n_point için kesim noktası sayısı

            self.use_piecewise_rates = True
            self.ga_phase1 = 0.30
            self.ga_phase2 = 0.70

            self.ga_cross_start = 0.85
            self.ga_cross_mid   = 0.75
            self.ga_cross_end   = 0.65

            self.ga_mut_start = 0.25
            self.ga_mut_mid   = 0.15
            self.ga_mut_end   = 0.08

            # tournament selection (optional)
            self.ga_use_tournament = False
            self.tournament_k = 3
            self.elite_frac = 0.10

            # plotting
            self.ga_do_plot = False
            self.ga_plot_dir = "ga_debug"
            self.ga_plot_max_res = 1024  # -1/0 => no downsample (senin kodun buna göre davranıyorsa)

            # ParamGroup -> argparse'a otomatik aktarım
            super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
