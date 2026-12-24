# -*- coding: utf-8 -*-
"""
generateTextures.py

程序化生成印章纹理图片，输出为灰度 PNG，供 sealGenerateShapes.py 使用。
不需要额外素材，运行后会在 wl_images 目录下生成纹理图。

用法：
    python generateTextures.py
    python generateTextures.py --count 8 --out-dir wl_images --width 400 --height 500 --seed 42
"""

import argparse
import os
import random
from math import cos, sin, pi

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def smooth_noise(width, height, cell, rng):
    """生成低频平滑随机噪声，取值范围 0~1。"""
    sw = max(2, int(round(width / cell)))
    sh = max(2, int(round(height / cell)))
    arr = rng.random((sh, sw)).astype(np.float32)
    img = Image.fromarray((arr * 255).astype(np.uint8), 'L')
    img = img.resize((width, height), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def generate_procedural_texture(width=400, height=500, seed=None):
    """生成一张印章磨损/油墨不均匀纹理，返回灰度 Image。"""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    # 多尺度噪声：大块油墨浓淡 + 中等斑驳 + 细微颗粒
    coarse = smooth_noise(width, height, 120, rng)
    medium = smooth_noise(width, height, 35, rng)
    fine = smooth_noise(width, height, 6, rng)
    base = 0.58 + 0.42 * (0.55 * coarse + 0.30 * medium + 0.15 * fine)
    grain = rng.random((height, width)).astype(np.float32)
    base = np.clip(base - (grain - 0.5) * 0.06, 0.0, 1.0)

    tex = Image.fromarray((base * 255).astype(np.uint8), 'L')
    draw = ImageDraw.Draw(tex)

    # 油墨偏淡的小块区域（保持较弱的对比度，避免出现明显规则圆斑）
    for _ in range(py_rng.randint(12, 24)):
        x = py_rng.randint(0, width - 1)
        y = py_rng.randint(0, height - 1)
        rx = py_rng.randint(8, 26)
        ry = py_rng.randint(8, 26)
        gray = py_rng.randint(155, 210)
        draw.ellipse((x - rx, y - ry, x + rx, y + ry), fill=gray)

    # 划痕
    for _ in range(py_rng.randint(12, 28)):
        x1 = py_rng.uniform(0, width)
        y1 = py_rng.uniform(0, height)
        angle = py_rng.uniform(0, 2 * pi)
        length = py_rng.uniform(30, 240)
        x2 = x1 + cos(angle) * length
        y2 = y1 + sin(angle) * length
        gray = py_rng.randint(40, 135)
        draw.line((x1, y1, x2, y2), fill=gray, width=py_rng.choice([1, 1, 2]))

    # 细小噪点/缺墨点
    for _ in range(py_rng.randint(80, 180)):
        x = py_rng.randint(0, width - 1)
        y = py_rng.randint(0, height - 1)
        r = py_rng.choice([1, 1, 1, 2])
        gray = py_rng.randint(30, 125)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=gray)

    # 轻微模糊，让纹理过渡自然
    tex = tex.filter(ImageFilter.GaussianBlur(py_rng.uniform(0.6, 1.2)))
    return tex


def main():
    parser = argparse.ArgumentParser(description='生成印章程序化纹理图片')
    parser.add_argument('--out-dir', default='wl_images', help='纹理输出目录')
    parser.add_argument('--count', type=int, default=6, help='生成纹理数量')
    parser.add_argument('--width', type=int, default=400, help='纹理宽度')
    parser.add_argument('--height', type=int, default=500, help='纹理高度')
    parser.add_argument('--seed', type=int, default=2024, help='随机种子')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for i in range(args.count):
        tex = generate_procedural_texture(args.width, args.height, seed=args.seed + i)
        save_path = os.path.join(args.out_dir, f'wl_gen_{i}.png')
        tex.save(save_path)
        print(f'已生成纹理: {save_path}')


if __name__ == '__main__':
    main()
