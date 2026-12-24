"""2倍 AI 超解像（Real-ESRGAN Compact 構造）の重みを、assets/ai/compact-upscaler.js 用の1ファイルに書き出す。
使い方: python tools/export_compact2x.py 入力.safetensors 出力.bin
  形式: float16（リトルエンディアン）を並べただけ。畳み込みごとに 重み(H,W,入力,出力) → バイアス → PReLU の傾き（最後の畳み込みは無し）。
  最後の畳み込みは PixelShuffle の並び（色ごと）を TensorFlow の depthToSpace の並び（位置ごと）に入れ替えてある。
元モデル（Philip Hofmann / CC-BY-4.0）: huggingface.co/Phips
"""
import sys
import numpy as np
from safetensors.numpy import load_file

sd = load_file(sys.argv[1])
sd = {k.removeprefix('params_ema.').removeprefix('params.'): v for k, v in sd.items()}
ids = sorted({int(k.split('.')[1]) for k in sd})
out, n_conv = [], 0
for i in ids:
    w = sd[f'body.{i}.weight'].astype('f4')
    if w.ndim == 4:
        b = sd[f'body.{i}.bias'].astype('f4')
        if i == ids[-1]:                       # 色 c・位置 r（4か所）: c*4+r → r*3+c
            order = [c * 4 + r for r in range(4) for c in range(3)]
            w, b = w[order], b[order]
        out += [w.transpose(2, 3, 1, 0), b]
        n_conv += 1
    else:
        out.append(w)
data = np.concatenate([a.ravel() for a in out]).astype('<f2')
assert np.isfinite(data).all()
data.tofile(sys.argv[2])
print(f'{sys.argv[2]}: 畳み込み {n_conv} 層・{data.size} 個・{data.nbytes / 1e6:.2f} MB')
