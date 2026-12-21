# NYU Depth V2 data

The training pipeline reads the MATLAB v7.3 `nyu_depth_v2_labeled.mat` file
directly with HDF5; it does not unpack or copy the 2.9 GB file. The default
configuration expects the file beside the repository:

```text
Multi task/
├── nyu_depth_v2_labeled.mat
└── Investigating-Task-Relationships-and-Knowledge-Transfer-in-Multi-Task-Deep-Visual-Learning/
```

Alternatively, edit `data.path` in a config file or pass an absolute path there.
The file is intentionally excluded from Git. Obtain the dataset from the
[official NYU Depth V2 page](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html)
and follow its terms of use.

Run `python -m scripts.preprocess_data` to inspect its HDF5 keys and create
reproducible train/validation/test sample-index splits. The supplied labeled file has a `labels` map with 894 native semantic IDs;
the default configs use all 894 classes. For standard NYU-40 benchmarking, use
a file containing `labels40` or supply a JSON `class_mapping` whose keys are
raw IDs and whose values are zero-based NYU-40 class IDs, then set
`num_classes: 40`. IDs not listed in the mapping are ignored. Depth-derived
surface normals are computed on demand from the depth maps.
