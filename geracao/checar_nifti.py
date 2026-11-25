"""
Diagnóstico de arquivos NIfTI "estranhos" do UMD (extensão .nii.gz sem estar compactado,
tipo de dado incomum etc.).

Uso:
    python checar_nifti.py ..\\UMD\\UMD_221129_045\\UMD_221129_045_seq.nii.gz ..\\UMD\\UMD_221129_001\\UMD_221129_001_seg.nii.gz
"""
import gzip
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

for f in sys.argv[1:]:
    raw = Path(f).read_bytes()
    compactado = raw[:2] == b"\x1f\x8b"
    if compactado:
        raw = gzip.decompress(raw)
    img = nib.Nifti1Image.from_bytes(raw)
    h = img.header
    print("=" * 70)
    print(f)
    print(f"  gzip de verdade? {compactado} | bytes (descompactado): {len(raw)}")
    print(f"  forma: {img.shape} | tipo: {h.get_data_dtype()} | código datatype: {int(h['datatype'])}")
    data = np.asarray(img.dataobj)
    if data.dtype.names:  # tipo estruturado (ex.: RGB24 -> campos R, G, B)
        print(f"  tipo estruturado, campos: {data.dtype.names}")
        for c in data.dtype.names:
            u = np.unique(data[c])
            print(f"    canal {c}: {len(u)} valores distintos, primeiros: {u[:10]}")
        cores, cont = np.unique(np.stack([data[c] for c in data.dtype.names], -1).reshape(-1, len(data.dtype.names)),
                                axis=0, return_counts=True)
        print(f"  cores distintas (R,G,B): {len(cores)}")
        for c, n in list(zip(cores.tolist(), cont.tolist()))[:12]:
            print(f"    {c}: {n} voxels")
    else:
        u, n = np.unique(data, return_counts=True)
        print(f"  {len(u)} valores distintos | primeiros: {dict(zip(u[:10].tolist(), n[:10].tolist()))}")
