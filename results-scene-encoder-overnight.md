# Scene encoder overnight report

- protocol: 60 epochs, batch<=32, seed 20261021, VICReg-style (honest label; cov off-diag SUM/d, w 1/1/.04), grad clip 1.0, final-epoch checkpoint only
- train SSL: {'train_loss': 0.5824582074817858, 'train_inv': 0.05724472248632657, 'train_var': 0.40209480178983587, 'train_cov': 3.0779671449410286}  val SSL: {'ssl_val_loss': 0.5693900883197784, 'val_inv': 0.03707253746688366, 'val_var': 0.40281954407691956, 'val_cov': 3.2374496459960938}
- collapse pretrain trained (32D body descriptors): {'mean_std': 0.4723342426424858, 'min_std': 0.0, 'frac_dims_std_gt_0.05': 0.625, 'rank_sv_above_1pct_top': 8, 'top_sv': 117.30636507519407, 'sv10': [117.30636507519407, 48.250630688451764, 12.281246175692171, 7.186991459717751, 6.262915868915932, 2.2121254581590954, 1.2995669566485137, 1.2268911722001161, 0.933423995969301, 0.6356082346862445]} — note: min_std 0 means some body dims are dead ReLU outputs; NOT all 32 dims nonzero
- collapse exported trained (projected 8D): {'mean_std': 0.6351200708414061, 'min_std': 0.03369633663533252, 'frac_dims_std_gt_0.05': 0.75, 'rank_sv_above_1pct_top': 7, 'top_sv': 31.681709235540904, 'sv10': [31.681709235540904, 13.380860013316635, 3.8827341915961275, 3.286633245369768, 1.555121765863867, 0.7187132976351641, 0.38299702713800826, 0.2982217758615731]} — rank here = count of singular values above 1% of top (cutoff heuristic, not entropy rank)
- matched view retrieval (held ssl_val, 63 pairs) trained: {'n_val_pairs': 63, 'top1': 44, 'top1_rate': 0.6984126984126984, 'chance_rate': 0.015873015873015872} random: {'n_val_pairs': 63, 'top1': 48, 'top1_rate': 0.7619047619047619, 'chance_rate': 0.015873015873015872}
- params: 20608 epochs: 60 batch: 32 seed: 20261021 total_steps: 1140
- exported 123 trained / 123 random; missing: []
- elapsed 98.1s peak VRAM 0.066 GB (cap 0.4); env: torch2.14.1+cu126 Pillow12.1.0 threadpoolctl3.6.0 overlay overnight-v1/python-deps; torchCPUthreads1 BLAS1
- checkpoint selection: final epoch only; never human performance
- ONNX: not exported (offline teacher feature; no native speed claim)
