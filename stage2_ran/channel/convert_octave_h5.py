"""Octave가 저장한 채널 파일(HDF5, group/value 구조)을 원저자 Python 코드가 읽는
형식(루트에 target_cell_power 데이터셋)으로 바꾼다. 이미 바뀐 파일은 건너뛴다.

사용법: python stage2_ran/channel/convert_octave_h5.py [결과 폴더]
기본 폴더: stage2_ran/external/nahum/mult_slice_channel_generation/results
"""
import glob
import os
import sys

import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, "..", "external", "nahum", "mult_slice_channel_generation", "results")
files = glob.glob(os.path.join(root, "**", "target_cell_power.mat"), recursive=True)
done = 0
for path in files:
    with h5py.File(path, "r") as f:
        node = f["target_cell_power"]
        if isinstance(node, h5py.Dataset):
            continue
        data = node["value"][()]
    with h5py.File(path, "w") as g:
        g.create_dataset("target_cell_power", data=data, compression="gzip")
    done += 1
print(f"변환 {done}개 / 전체 {len(files)}개")
