#!/usr/bin/env python3
import argparse
from pathlib import Path
import SimpleITK as sitk

def convert_series(dicom_dir: Path, out_file: Path):
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(str(dicom_dir))
    if not files:
        raise RuntimeError(f"No DICOM files in {dicom_dir}")
    reader.SetFileNames(files)
    img = reader.Execute()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(out_file))
    print(f"Wrote: {out_file}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom", required=True, help="DICOM series directory")
    ap.add_argument("--out", required=True, help="Output NIfTI path (.nii.gz)")
    args = ap.parse_args()
    convert_series(Path(args.dicom), Path(args.out))


