# Toy Workflow

A 2D toy dataset for testing the diffusion workflow quickly: each event is a Poisson number of
Gaussian clusters of hits, with two position coordinates per hit and no energy.

```bash
./run_toys.sh [outdir]
```

runs every step below on a small sample and writes everything to ``outdir`` (default
``toy_run``). See the header of ``run_toys.sh`` for its knobs (``SPLIT``, ``EPOCHS``, ...).

The steps, which reuse the main scripts wherever they are data-agnostic:

```bash
python make_toys.py -o raw_toys.hdf5 -s [train,val,test]
python ../diffuse.py raw_toys.hdf5 [noise_schedule] -o diffused_toys.hdf5
python ../training/train.py diffused_toys.hdf5 [noise_schedule] ../../config/models/toy_denoiser.json -e [epochs] -b [batch_size] -t toy
python ../generation/write_test_sizes.py raw_toys.hdf5 -o test_sizes_toys.csv
python ../generation/generate_like.py denoiser_toy.pth ../../config/models/toy_denoiser.json [noise_schedule] test_sizes_toys.csv -t toy
python plot_toys.py raw_toys.hdf5 toy_like.hdf5,Generated -o plots
```

``make_toys.py`` writes the same layout as ``make_training_data.py``, with an identity
``transformation`` since the toys are already roughly standardized. ``ToyDenoiser`` is the
2-feature counterpart of ``EquivariantDenoiser``. ``plot_toys.py`` replaces
``plot_comparison.py``, which assumes ``(E, phi, s, z)`` hits: it draws event displays and
compares x, y, nearest-neighbor distance (a measure of clustering) and hits per event, writing
a Wasserstein distance for each. ``write_generator_cache.py`` and ``from_cache.py`` also work on
toys, as do the ``submit_train*`` and ``submit_generate_like*`` scripts.
