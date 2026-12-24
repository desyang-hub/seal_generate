# -*- coding: utf-8 -*-
"""
sealGenerateShapes.py

在 sealGenerateTxt.py 基础上扩展：
1. 上环文字直接读取标题 txt（每行一个印章标题），一个标题生成一个印章；
2. 中部小标题从指定小标题 txt 中随机选取一行；
3. 下环数字保持随机生成；
4. 按配置比例生成圆形印章和椭圆印章；
5. 椭圆印章支持三种布局：
   - upper_only：标题沿上环展开
   - upper_mid：标题沿上环展开 + 中间一行文本
   - mid_only：无上环，中间一行印章标题
   椭圆印章同样保留下环随机数字。
6. 红/蓝印章按比例生成，每张印章颜色随机变化，并叠加纹理磨损效果；
7. 使用 multiprocessing.Pool 多进程并发生成，提升批量生成效率；
8. 输出结构：纯印章保存到 {make_path}/seals/{index}.jpg，
   合成印章保存到 {make_path}/images/{index}.jpg，二者文件名同名且尺寸一致；
   同时生成 {make_path}/labels.txt，每行格式为：文件名,标签（每个印章仅一行，不带目录路径）。

运行：
    python sealGenerateShapes.py
"""

import os
import random
import colorsys
from bisect import bisect_left
from math import pi, cos, sin, tan, atan2, degrees, hypot
from multiprocessing import get_context
import numpy as np
from PIL import Image, ImageFont, ImageDraw, ImageFilter


# 获取文件夹下文件列表
def get_files_list(path):
    files = os.listdir(path)
    files = [os.path.join(path, file) for file in files]
    return files


# 读取文本文件，每行一个有效条目，跳过空行
def load_lines(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'文件不存在: {path}')
    with open(path, 'r', encoding='utf-8-sig') as f:
        lines = [line.strip() for line in f]
    lines = [line for line in lines if line]
    if not lines:
        raise ValueError(f'文件为空: {path}')
    return lines


# 计算五角星各个顶点
# int R:五角星的长轴
# int x, y:五角星的中心点
# int yDegree:长轴与y轴的夹角
def pentagram(x, y, R, yDegree=0):
    rad = pi / 180  # 每度的弧度值
    r = R * sin(18 * rad) / cos(36 * rad)  # 五角星短轴的长度

    # 求取外圈点坐标
    RVertex = [(x - (R * cos((90 + k * 72 + yDegree) * rad)), y - (R * sin((90 + k * 72 + yDegree) * rad))) for k in
               range(5)]
    # 求取内圈点坐标
    rVertex = [(x - (r * cos((90 + 36 + k * 72 + yDegree) * rad)), y - (r * sin((90 + 36 + k * 72 + yDegree) * rad)))
               for k in range(5)]

    # 顶点坐标交叉合并
    vertex = [x for y in zip(RVertex, rVertex) for x in y]
    return vertex


# 计算圆的上下左右切点
def circle(x, y, r):
    return (x - r, y - r, x + r, y + r)


class Stamp:
    def __init__(self, edge=5,  # 图片边缘空白的距离
                 H=160,  # 圆心到中层文字下边缘的距离
                 R=250,  # 圆半径
                 border=13,  # 字到圆圈内侧的距离
                 r=90,  # 五星外接圆半径
                 fill=(255, 0, 0, 120),  # 印章颜色， 默认纯红色， 透明度0-255，建议90-180
                 ch_font="fonts/SIMSUN.ttf",  # 字体路径， 默认使用windows自带字体
                 en_font="fonts/SIMSUN.ttf",  # 字体路径， 默认使用windows自带字体
                 words_up="测试专用章有限公司",  # 上部文字
                 angle_up=270,  # 上部文字弧形角度
                 font_size_up=80,  # 上部文字大小
                 font_xratio_up=0.66,  # 上部文字横向变形比例
                 stroke_width_up=2,  # 上部文字粗细，一般取值0,1,2,3

                 words_mid="测试专用章",  # 中部文字
                 angle_mid=72,  # 中部文字弧形角度
                 font_size_mid=60,  # 中部文字大小
                 font_xratio_mid=0.7,  # 中部文字横向变形比例
                 stroke_width_mid=1,  # 中部文字粗细，一般取值0,1,2

                 words_down="0123456789",  # 下部文字
                 angle_down=60,  # 下部文字弧形角度
                 font_size_down=20,  # 下部文字大小
                 font_xratio_down=1,  # 下部文字横向变形比例
                 stroke_width_down=1,  # 下部文字粗细，一般取值0,1,2

                 img_wl_path="wl_images/wl0.webp",  # 纹理图路径
                 img_bg_path='bg_images/bg0.jpg',
                 save_path="make_data",  # 纯印章保存图片路径
                 save_join_path=None,  # 合成印章保存图片路径，默认与 save_path 相同
                 join_size_range=(200, 300),  # 合成印章裁剪图长边范围（像素）
                 shape='circle',  # 印章形状：circle / ellipse
                 ellipse_type=None,  # 椭圆布局：upper_only / upper_mid / mid_only
                 ellipse_Rx=250,  # 椭圆长轴半径
                 ellipse_Ry=160,  # 椭圆短轴半径
                 ellipse_rotate_range=(-180, 180),  # 椭圆印章随机旋转角度范围（度）
                 save_name='stamp'
                 ):

        self.img_wl_path = img_wl_path  # 纹理图路径
        self.img_bg_path = img_bg_path  # 背景图路径
        self.save_path = save_path  # 纯印章保存图片路径
        self.save_join_path = save_join_path if save_join_path is not None else save_path  # 合成印章保存图片路径
        self.join_size_range = join_size_range  # 合成印章裁剪图长边范围
        self.shape = shape  # 印章形状
        self.ellipse_type = ellipse_type  # 椭圆布局
        self.ellipse_Rx = ellipse_Rx  # 椭圆长轴半径
        self.ellipse_Ry = ellipse_Ry  # 椭圆短轴半径
        self.ellipse_rotate_range = ellipse_rotate_range  # 椭圆印章随机旋转角度范围
        self.save_name = save_name

        self.fill = fill  # 印章颜色
        self.ch_font = ch_font  # 字体路径
        self.en_font = en_font  # 字体路径
        self.edge = edge  # 图片边缘空白的距离
        self.H = H  # 圆心到中层文字下边缘的距离
        self.R = R  # 圆半径
        self.r = r  # 五星外接圆半径
        self.border = border  # 字到圆圈内侧的距离

        self.words_up = words_up  # 上部文字
        self.angle_up = angle_up  # 上部文字弧形角度
        self.font_size_up = font_size_up  # 上部文字大小
        self.font_xratio_up = font_xratio_up  # 上部文字横向变形比例
        self.stroke_width_up = stroke_width_up  # 上部文字粗细，一般取值0,1,2,3

        self.words_mid = words_mid  # 中部文字
        self.angle_mid = angle_mid  # 中部文字弧形角度
        self.font_size_mid = font_size_mid  # 中部文字大小
        self.font_xratio_mid = font_xratio_mid  # 中部文字横向变形比例
        self.stroke_width_mid = stroke_width_mid  # 中部文字粗细，一般取值0,1,2,3

        self.words_down = words_down  # 下部文字
        self.angle_down = angle_down  # 下部文字弧形角度
        self.font_size_down = font_size_down  # 下部文字大小
        self.font_xratio_down = font_xratio_down  # 下部文字横向变形比例
        self.stroke_width_down = stroke_width_down  # 下部文字粗细，一般取值0,1,2,3

    def draw_rotated_text(self, image, angle, xy, r, word, fill, font_type, font_size, font_xratio, stroke_width,
                          font_flip=False, *args, **kwargs):
        """
            image:底层图片
            angle：旋转角度
            xy：旋转中心
            r:旋转半径
            word：绘制的文字
            fill：文字颜色
            font_size：字体大小
            font_xratio：x方向缩放比例（印章字体宽度较标准宋体偏窄）
            stroke_width：文字笔画粗细
            font_flip:文字是否垂直翻转（印章下部文字与上部是相反的）
        """
        font = ImageFont.truetype(font_type, font_size, encoding="utf-8")

        # 获取底层图片的size
        width, height = image.size
        max_dim = max(width, height)
        # 创建透明背景的文字层，大小4倍的底层图片
        mask_size = (max_dim * 2, max_dim * 2)
        # 印章通常使用较窄的字体，这里将绘制文字的图层x方向压缩到font_xratio的比例
        mask_resize = (int(max_dim * 2 * font_xratio), max_dim * 2)
        mask = Image.new('L', mask_size, 0)

        # 在上面文字层的中心处写字，字的左上角与中心对齐
        draw = ImageDraw.Draw(mask)

        # 获取当前设置字体的宽高
        bd = draw.textbbox((max_dim, max_dim), word, font=font, align="center", *args, **kwargs)
        font_width = bd[2] - bd[0]
        font_hight = bd[3] - bd[1]
        font_hight = font.size

        # 文字在圆圈上下的方向，需要通过文字所在文字图层的位置修正，保证所看到的文字不会上下颠倒
        if font_flip:
            word_pos = (int(max_dim - font_width / 2), max_dim + r - font_hight)
        else:
            word_pos = (int(max_dim - font_width / 2), max_dim - r)

        # 写字，以xy为中心，r为半径，文字上边中点为圆周点，绘制文字
        draw.text(word_pos, word, 255, font=font, align="center", stroke_width=stroke_width, *args, **kwargs)
        # 调整角度,对于Π*n/2的角度，直接rotate即可，对于非Π*n/2的角度，需要先放大图片以减少旋转带来的锯齿
        if angle % 90 == 0:
            rotated_mask = mask.resize(mask_resize).rotate(angle)
        else:
            bigger_mask = mask.resize((int(max_dim * 8 * font_xratio), max_dim * 8), resample=Image.BICUBIC)
            rotated_mask = bigger_mask.rotate(angle).resize(mask_resize, resample=Image.LANCZOS)

        # 切割文字的图片
        mask_xy = (max_dim * font_xratio - xy[0], max_dim - xy[1])
        b_box = mask_xy + (mask_xy[0] + width, mask_xy[1] + height)
        mask = rotated_mask.crop(b_box)

        # 粘贴到目标图片上
        color_image = Image.new('RGBA', image.size, fill)
        image.paste(color_image, mask)

    def draw_char_at(self, image, char, center, angle, fill, font_type, font_size, font_xratio, stroke_width):
        """在指定位置绘制单个旋转字符，用于椭圆弧线文字。"""
        if not char.strip():
            return
        font = ImageFont.truetype(font_type, font_size, encoding="utf-8")
        mask_size = max(8, int(font_size * 4))
        mask = Image.new('L', (mask_size, mask_size), 0)
        draw = ImageDraw.Draw(mask)
        draw.text((mask_size / 2, mask_size / 2), char, 255, font=font, anchor='mm', stroke_width=stroke_width)

        # 横向压缩
        if font_xratio != 1:
            new_w = max(1, int(mask_size * font_xratio))
            mask = mask.resize((new_w, mask_size), resample=Image.BICUBIC)

        rotated = mask.rotate(angle, resample=Image.BICUBIC, expand=True)
        color = Image.new('RGBA', rotated.size, fill)
        px = int(round(center[0] - rotated.width / 2))
        py = int(round(center[1] - rotated.height / 2))
        image.paste(color, (px, py), rotated)

    def draw_center_text(self, image, text, center_y, base_size, font_xratio, stroke_width):
        """在椭圆中部水平居中绘制一行文字。"""
        if not text:
            return
        max_width = 2 * (self.ellipse_Rx - self.border) - 24
        font_size = calc_fit_font_size(text, self.ch_font, base_size,
                                       max_width / max(font_xratio, 0.1), stroke_width)
        font = ImageFont.truetype(self.ch_font, font_size, encoding="utf-8")
        dummy_draw = ImageDraw.Draw(Image.new('L', (1, 1)))
        bbox = dummy_draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        pad = max(20, int(font_size * 0.6))
        mask_w = max(1, int(text_w + pad * 2))
        mask_h = max(1, int(text_h + pad * 2))
        mask = Image.new('L', (mask_w, mask_h), 0)
        draw = ImageDraw.Draw(mask)
        tx = (mask_w - text_w) / 2 - bbox[0]
        ty = (mask_h - text_h) / 2 - bbox[1]
        draw.text((tx, ty), text, 255, font=font, stroke_width=stroke_width)

        if font_xratio != 1:
            new_w = max(1, int(mask_w * font_xratio))
            mask = mask.resize((new_w, mask_h), resample=Image.BICUBIC)

        px = int(round(image.width / 2 - mask.width / 2))
        py = int(round(center_y - mask.height / 2))
        color = Image.new('RGBA', mask.size, self.fill)
        image.paste(color, (px, py), mask)

    def draw_ellipse_upper_text(self, image, text):
        """标题沿椭圆上环展开。"""
        if not text:
            return
        cx = image.width / 2
        cy = image.height / 2
        font_size = calc_font_size(self.font_size_up, len(text), 16, min_size=16)
        font_xratio = get_xratio(FONT_XRATIO_UP_DICT, len(text))

        # 文字中心所在的内侧椭圆路径
        pad = self.border + font_size * 0.58
        text_rx = max(1, self.ellipse_Rx - pad)
        text_ry = max(1, self.ellipse_Ry - pad)

        points = sample_ellipse_arc(cx, cy, text_rx, text_ry, self.angle_up, len(text), upper=True)
        for char, (center, angle) in zip(text, points):
            self.draw_char_at(image, char, center, angle, self.fill, self.ch_font,
                              font_size, font_xratio, self.stroke_width_up)

    def draw_ellipse_lower_text(self, image, text):
        """下环数字沿椭圆下环展开。"""
        if not text:
            return
        cx = image.width / 2
        cy = image.height / 2
        font_size = self.font_size_down
        pad = self.border + font_size * 0.58
        text_rx = max(1, self.ellipse_Rx - pad)
        text_ry = max(1, self.ellipse_Ry - pad)

        points = sample_ellipse_arc(cx, cy, text_rx, text_ry, self.angle_down, len(text), upper=False)
        for char, (center, angle) in zip(text, points):
            self.draw_char_at(image, char, center, angle, self.fill, self.en_font,
                              font_size, self.font_xratio_down, self.stroke_width_down)

    def apply_ink_texture(self, image):
        """使用纹理图模拟油墨不均匀、局部缺墨/磨损效果。"""
        try:
            tex_src = self.img_wl.convert('L') if getattr(self, 'img_wl', None) is not None \
                else Image.open(self.img_wl_path).convert('L')
        except Exception:
            return image

        # 随机旋转并缩放纹理，增加每张印章的纹理差异（空白区域填充白色）
        tex = tex_src.rotate(random.randint(0, 360), resample=Image.BICUBIC, expand=True, fillcolor=255)
        tex = tex.resize(image.size, resample=Image.BICUBIC)
        tex = tex.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))

        tex_arr = np.asarray(tex, dtype=np.float32) / 255.0
        # 高亮区域保持完整油墨，暗斑/划痕区域降低透明度
        t = np.clip((tex_arr - 0.05) / 0.55, 0.0, 1.0)
        strength = random.uniform(0.22, 0.55)
        factor = np.maximum(0.5, 1.0 - strength * (1.0 - t))

        alpha = np.asarray(image.getchannel('A'), dtype=np.float32)
        new_alpha = np.clip(alpha * factor, 0, 255).astype(np.uint8)
        image.putalpha(Image.fromarray(new_alpha))
        return image

    def draw_circle_stamp(self):
        # 打开纹理图像
        self.img_wl = Image.open(self.img_wl_path)
        # 图像初始设置为None
        self.img = None
        self.join_img = None
        # 创建一张底图,用来绘制文字
        img = Image.new("RGBA", (2 * (self.R + self.edge), 2 * (self.R + self.edge)), (255, 255, 255, 0))
        draw = ImageDraw.Draw(img)

        # 绘制圆弧， R为外边缘，width往圆心算
        draw.arc(circle(self.R + self.edge, self.R + self.edge, self.R), start=0, end=360, fill=self.fill,
                 width=self.border)

        # 绘制多边形
        if random.uniform(0, 1) < 0.5:
            draw.polygon(pentagram(self.R + self.edge, self.R + self.edge, self.r), fill=self.fill,
                         outline=self.fill)

        # 绘制上圈文字
        angle_word = self.angle_up / len(self.words_up)
        angle_word_curr = ((len(self.words_up) - 1) / 2) * angle_word

        for word in self.words_up:
            self.draw_rotated_text(img, angle_word_curr, (self.R + self.edge, self.R + self.edge),
                                   self.R - self.border * 2,
                                   word, self.fill, self.ch_font, self.font_size_up, self.font_xratio_up,
                                   self.stroke_width_up)
            angle_word_curr = angle_word_curr - angle_word

        # 绘制中层文字
        angle_word = self.angle_mid / len(self.words_mid)
        angle_word_curr = -((len(self.words_mid) - 1) / 2) * angle_word

        for word in self.words_mid:
            self.draw_rotated_text(img, 0,
                                   (self.R + self.edge + self.H * tan(angle_word_curr * pi / 180), self.R + self.edge),
                                   self.H,
                                   word, self.fill, self.ch_font, self.font_size_mid, self.font_xratio_mid,
                                   self.stroke_width_mid,
                                   font_flip=True)
            angle_word_curr = angle_word_curr + angle_word

        # 绘制下圈文字
        angle_word = self.angle_down / len(self.words_down)
        angle_word_curr = -((len(self.words_down) - 1) / 2) * angle_word

        for word in self.words_down:
            self.draw_rotated_text(img, angle_word_curr, (self.R + self.edge, self.R + self.edge),
                                   self.R - self.border * 2,
                                   word, self.fill, self.en_font, self.font_size_down, self.font_xratio_down,
                                   self.stroke_width_down,
                                   font_flip=True)
            angle_word_curr = angle_word_curr + angle_word

        # 随机旋转
        if random.uniform(0, 1) < 0.5:
            img = img.rotate(random.randint(0, 360), fillcolor=(255, 255, 255, 0))

        self.img = self.apply_ink_texture(img).filter(ImageFilter.GaussianBlur(0.6))

    def draw_ellipse_stamp(self):
        # 打开纹理图像
        self.img_wl = Image.open(self.img_wl_path)
        self.img = None
        self.join_img = None

        edge = self.edge
        Rx = self.ellipse_Rx
        Ry = self.ellipse_Ry
        width = 2 * (Rx + edge)
        height = 2 * (Ry + edge)
        img = Image.new("RGBA", (width, height), (255, 255, 255, 0))
        draw = ImageDraw.Draw(img)
        cx, cy = width / 2, height / 2

        # 绘制椭圆外框
        draw.ellipse((cx - Rx, cy - Ry, cx + Rx, cy + Ry), outline=self.fill, width=self.border)

        # 上环标题
        if self.ellipse_type in ('upper_only', 'upper_mid'):
            self.draw_ellipse_upper_text(img, self.words_up)

        # 中间文本
        if self.ellipse_type == 'upper_mid':
            self.draw_center_text(img, self.words_mid, cy + Ry * 0.12,
                                  self.font_size_mid, self.font_xratio_mid, self.stroke_width_mid)
        elif self.ellipse_type == 'mid_only':
            self.draw_center_text(img, self.words_mid, cy,
                                  self.font_size_mid, self.font_xratio_mid, self.stroke_width_mid)

        # 下环数字
        if self.words_down:
            self.draw_ellipse_lower_text(img, self.words_down)

        # 随机旋转，模拟真实盖印时椭圆印章的倾斜角度
        angle_low, angle_high = self.ellipse_rotate_range
        if angle_low > angle_high:
            angle_low, angle_high = angle_high, angle_low
        rotate_angle = random.uniform(angle_low, angle_high)
        if abs(rotate_angle) > 1e-6:
            img = img.rotate(rotate_angle, resample=Image.BICUBIC,
                             fillcolor=(255, 255, 255, 0), expand=True)

        # 裁掉旋转后产生的透明空白边缘，留白在小范围内随机
        alpha_bbox = img.split()[3].getbbox()
        if alpha_bbox:
            pad = random.randint(2, 10)
            crop_box = (
                max(0, alpha_bbox[0] - pad),
                max(0, alpha_bbox[1] - pad),
                min(img.width, alpha_bbox[2] + pad),
                min(img.height, alpha_bbox[3] + pad),
            )
            img = img.crop(crop_box)

        self.img = self.apply_ink_texture(img).filter(ImageFilter.GaussianBlur(0.6))

    def draw_stamp(self):
        if self.shape == 'ellipse':
            self.draw_ellipse_stamp()
        else:
            self.draw_circle_stamp()

    def show_stamp(self):
        if self.img:
            self.img.show()

    def join_stamp(self):
        if self.img:
            background = Image.open(self.img_bg_path)
            foreground = self.img

            b_w, b_h = background.size
            f_w, f_h = foreground.size

            # 最终裁剪出的合成图长边在设定范围内随机；短边按印章长宽比计算
            low, high = self.join_size_range
            if low > high:
                low, high = high, low
            long_side = random.randint(low, high)
            aspect = f_w / f_h
            if aspect >= 1:
                target_w = long_side
                target_h = max(1, int(round(long_side / aspect)))
            else:
                target_h = long_side
                target_w = max(1, int(round(long_side * aspect)))

            # 若背景小于目标裁剪尺寸，则等比例放大背景
            if b_w < target_w or b_h < target_h:
                scale = max(target_w / b_w, target_h / b_h)
                b_w, b_h = max(target_w, int(round(b_w * scale))), max(target_h, int(round(b_h * scale)))
                background = background.resize((b_w, b_h))

            # 对印章进行随机缩放，同时保证印章不超过目标裁剪区域
            # 椭圆印章适当提高填充比例，减小周围留白
            scale_low = 0.85 if self.shape == 'ellipse' else 0.4
            scale_factor = random.uniform(scale_low, 1)
            scale_factor = min(scale_factor, target_w / f_w, target_h / f_h)
            f_w, f_h = max(1, int(f_w * scale_factor)), max(1, int(f_h * scale_factor))
            foreground = foreground.resize((f_w, f_h))

            # 在背景上随机选取裁剪区域
            crop_x = random.randint(0, b_w - target_w)
            crop_y = random.randint(0, b_h - target_h)

            # 将印章粘贴在裁剪区域内的随机位置，保证印章完整落在裁剪区域内
            paste_x = random.randint(crop_x, crop_x + target_w - f_w)
            paste_y = random.randint(crop_y, crop_y + target_h - f_h)

            background.paste(im=foreground, box=(paste_x, paste_y), mask=foreground)
            self.join_img = background.crop((crop_x, crop_y, crop_x + target_w, crop_y + target_h))

    def save_stamp(self):
        if self.img:
            # 先合成到白色背景，避免透明区域在缩放后变黑
            seal_img = Image.new("RGB", self.img.size, (255, 255, 255))
            seal_img.paste(self.img, (0, 0), self.img.split()[3])
            # 纯印章尺寸与对应合成印章尺寸保持一致
            if self.join_img is not None:
                seal_img = seal_img.resize(self.join_img.size, resample=Image.LANCZOS)
            seal_img.save(os.path.join(self.save_path, self.save_name + '.jpg'))

    def save_join_stamp(self):
        if self.join_img:
            self.join_img.convert("RGB").save(os.path.join(self.save_join_path, self.save_name + '.jpg'))


# 上部文字横向变形比例（按字数），超出范围时取最近边界值
FONT_XRATIO_UP_DICT = {
    '1': 0.85, '2': 0.78, '3': 0.7, '4': 0.685, '5': 0.67, '6': 0.655, '7': 0.64,
    '8': 0.625, '9': 0.61, '10': 0.595, '11': 0.58, '12': 0.565, '13': 0.55,
    '14': 0.535, '15': 0.5, '16': 0.5, '17': 0.5, '18': 0.5, '19': 0.5, '20': 0.5
}
# 中部小标题横向变形比例（按字数）
FONT_XRATIO_MID_DICT = {
    '1': 0.85, '2': 0.78, '3': 0.7, '4': 0.65, '5': 0.6, '6': 0.54, '7': 0.5,
    '8': 0.5, '9': 0.5
}


def get_xratio(xratio_dict, length):
    """按文字长度获取横向缩放比例，兼容字典未覆盖的长度。"""
    key = str(length)
    if key in xratio_dict:
        return xratio_dict[key]
    lengths = sorted(int(k) for k in xratio_dict.keys())
    if length <= lengths[0]:
        return xratio_dict[str(lengths[0])]
    return xratio_dict[str(lengths[-1])]


def calc_font_size(base_size, text_len, max_len, min_size=14):
    """文字过长时按比例缩小字号，避免超出印章圆环。"""
    if text_len <= max_len:
        return base_size
    return max(min_size, int(base_size * max_len / text_len))


def calc_fit_font_size(text, font_path, base_size, max_width, stroke_width, min_size=12):
    """根据最大宽度自适应缩小字号，主要用于椭圆中间一行文字。"""
    size = max(min_size, int(base_size))
    while size > min_size:
        font = ImageFont.truetype(font_path, size, encoding="utf-8")
        draw = ImageDraw.Draw(Image.new('L', (1, 1)))
        bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
        width = bbox[2] - bbox[0]
        if width <= max_width:
            break
        new_size = max(min_size, int(size * max_width / width))
        if new_size == size:
            break
        size = new_size
    return size


def sample_ellipse_arc(cx, cy, rx, ry, span_deg, count, upper=True):
    """
    在椭圆上半部分或下半部分按弧长等距采样 count 个点，并计算每个点处字符的旋转角度。
    返回列表元素为 ((x, y), angle_deg)。
    """
    if count <= 0:
        return []

    half_span = span_deg * pi / 360.0
    if upper:
        t_start = -pi / 2 - half_span
        t_end = -pi / 2 + half_span
    else:
        # 下环从左到右排列，因此参数角从大到小
        t_start = pi / 2 + half_span
        t_end = pi / 2 - half_span
    steps = max(400, count * 40)

    ts = [t_start + (t_end - t_start) * i / steps for i in range(steps + 1)]
    pts = [(cx + rx * cos(t), cy + ry * sin(t)) for t in ts]

    cumulative = [0.0]
    for i in range(1, len(pts)):
        cumulative.append(cumulative[-1] + hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = cumulative[-1]
    if total <= 0:
        default_y = cy - ry if upper else cy + ry
        return [((cx, default_y), 0.0)] * count

    result = []
    for k in range(count):
        target = total * (k + 0.5) / count
        idx = bisect_left(cumulative, target)
        idx = min(max(idx, 1), len(cumulative) - 1)
        seg_len = cumulative[idx] - cumulative[idx - 1]
        alpha = 0.0 if seg_len <= 0 else (target - cumulative[idx - 1]) / seg_len
        t = ts[idx - 1] + (ts[idx] - ts[idx - 1]) * alpha

        x = cx + rx * cos(t)
        y = cy + ry * sin(t)
        if upper:
            # 上环字符顶部朝外
            nx = cos(t) / rx
            ny = sin(t) / ry
        else:
            # 下环字符顶部朝向圆心
            nx = -cos(t) / rx
            ny = -sin(t) / ry
        angle_deg = degrees(atan2(-nx, -ny))
        result.append(((x, y), angle_deg))
    return result


def weighted_choice(ratio_dict, name='ratio'):
    """按权重字典随机选择一个键。"""
    keys = list(ratio_dict.keys())
    weights = [max(0.0, float(ratio_dict[k])) for k in keys]
    if not keys or sum(weights) <= 0:
        raise ValueError(f'{name} 权重配置无效: {ratio_dict}')
    return random.choices(keys, weights=weights, k=1)[0]


def get_random_number(char_len=(3, 8)):
    """随机生成下环数字字符串。"""
    low, high = char_len
    if low > high:
        low, high = high, low
    length = random.randint(low, high)
    return ''.join(random.choices('0123456789', k=length))


def random_stamp_color(color_name):
    """生成带随机色相/明度/透明度变化的印章颜色。"""
    if color_name == 'blue':
        # 蓝色系：偏蓝到深蓝/靛蓝
        hue = random.uniform(0.56, 0.64)  # 约 202°~230°
        sat = random.uniform(0.72, 1.0)
        val = random.uniform(0.55, 0.92)
    else:
        # 红色系：正红到朱红/暗红
        hue = random.uniform(-0.015, 0.04) % 1.0  # 约 355°~14°
        sat = random.uniform(0.75, 1.0)
        val = random.uniform(0.75, 1.0)
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    alpha = random.randint(200, 240)
    return int(r * 255), int(g * 255), int(b * 255), alpha


# 纯印章与合成印章的保存文件夹名称
SEAL_DIR_NAME = 'seals'
IMAGE_DIR_NAME = 'images'

# 子进程内共享的运行时数据
_WORKER = {}


def init_worker(config):
    """Pool 工作进程初始化：创建输出目录、构造 Stamp 对象。"""
    seals_path = os.path.join(config['make_path'], SEAL_DIR_NAME)
    images_path = os.path.join(config['make_path'], IMAGE_DIR_NAME)
    os.makedirs(seals_path, exist_ok=True)
    os.makedirs(images_path, exist_ok=True)

    stamp = Stamp()
    stamp.save_path = seals_path
    stamp.save_join_path = images_path

    _WORKER['stamp'] = stamp
    _WORKER['config'] = config


def render_one(task):
    """生成单个印章，返回结果信息供主进程统计。"""
    index, title = task
    stamp = _WORKER['stamp']
    config = _WORKER['config']

    try:
        shape = weighted_choice(config['shape_ratio'], 'shape_ratio')
        stamp.shape = shape

        ############# 公共随机参数 #############
        color_name = weighted_choice(config['color_ratio'], 'color_ratio')
        stamp.fill = random_stamp_color(color_name)
        stamp.edge = random.randint(4, 6)
        stamp.img_wl_path = random.choice(config['wl_image_path_list'])
        stamp.ch_font = random.choice(config['font_path_list'])
        stamp.img_bg_path = random.choice(config['bg_image_path_list'])
        stamp.join_size_range = config['join_size_range']
        stamp.ellipse_rotate_range = config['ellipse_rotate_range']
        stamp.save_name = str(index)
        stamp.words_up = ''
        stamp.words_mid = ''
        stamp.words_down = ''
        stamp.ellipse_type = None

        ellipse_type = None

        ############# 圆形印章 #############
        if shape == 'circle':
            mid_title = random.choice(config['mid_list'])
            words_down = get_random_number(config['down_num'])

            stamp.R = random.randint(245, 255)
            stamp.r = random.randint(85, 95)
            stamp.border = random.randint(12, 14)

            stamp.words_up = title
            stamp.angle_up = random.randint(265, 275)
            stamp.font_size_up = calc_font_size(random.randint(77, 83), len(title), 20)
            stamp.font_xratio_up = get_xratio(FONT_XRATIO_UP_DICT, len(title))
            stamp.stroke_width_up = random.randint(1, 3)

            stamp.words_mid = mid_title
            stamp.angle_mid = random.randint(67, 77)
            stamp.font_size_mid = calc_font_size(random.randint(57, 63), len(mid_title), 9)
            stamp.font_xratio_mid = get_xratio(FONT_XRATIO_MID_DICT, len(mid_title))

            stamp.words_down = words_down
            stamp.angle_down = random.randint(59, 61)
            stamp.font_size_down = random.randint(18, 22)

            label_text = f'{title}#{mid_title}#{words_down}'

        ############# 椭圆印章 #############
        else:
            ellipse_type = weighted_choice(config['ellipse_type_ratio'], 'ellipse_type_ratio')
            stamp.ellipse_type = ellipse_type
            stamp.ellipse_Rx = random.randint(240, 260)
            aspect_low, aspect_high = config['ellipse_aspect_range']
            aspect = random.uniform(aspect_low, aspect_high)
            stamp.ellipse_Ry = max(80, int(round(stamp.ellipse_Rx / aspect)))
            stamp.border = random.randint(12, 16)

            # 上环文字参数
            stamp.angle_up = random.randint(200, 230)
            stamp.font_size_up = random.randint(52, 62)
            stamp.font_xratio_up = get_xratio(FONT_XRATIO_UP_DICT, len(title))
            stamp.stroke_width_up = random.randint(1, 3)

            # 下环随机数字
            words_down = get_random_number(config['down_num'])
            stamp.words_down = words_down
            stamp.angle_down = random.randint(55, 75)
            stamp.font_size_down = random.randint(16, 20)
            stamp.font_xratio_down = 1
            stamp.stroke_width_down = 1

            if ellipse_type == 'upper_only':
                stamp.words_up = title
                mid_title = ''
                label_text = f'{title}#{words_down}'
            elif ellipse_type == 'upper_mid':
                stamp.words_up = title
                mid_title = random.choice(config['mid_list'])
                stamp.words_mid = mid_title
                stamp.font_size_mid = random.randint(30, 38)
                stamp.font_xratio_mid = random.uniform(0.82, 0.95)
                stamp.stroke_width_mid = random.randint(1, 2)
                label_text = f'{title}#{mid_title}#{words_down}'
            else:  # mid_only：无上环，中间一行印章标题
                mid_title = title
                stamp.words_mid = title
                stamp.font_size_mid = random.randint(52, 64)
                stamp.font_xratio_mid = random.uniform(0.82, 0.95)
                stamp.stroke_width_mid = random.randint(1, 2)
                label_text = f'{title}#{words_down}'
        ########################################

        stamp.draw_stamp()
        stamp.join_stamp()
        stamp.save_stamp()
        stamp.save_join_stamp()

        return {
            'ok': True, 'index': index, 'title': title, 'shape': shape, 'ellipse_type': ellipse_type,
            'color': color_name, 'mid': mid_title, 'down': words_down, 'label': label_text, 'error': None
        }
    except Exception as e:
        return {
            'ok': False, 'index': index, 'title': title, 'shape': None, 'ellipse_type': None,
            'color': None, 'mid': None, 'down': None, 'label': '', 'error': repr(e)
        }


def run_generate(title_txt_path,
                 mid_txt_path,
                 make_path='make_data',
                 down_num=(3, 8),
                 process_num=4,
                 join_size_range=(200, 300),
                 shape_ratio={'circle': 0.5, 'ellipse': 0.5},
                 ellipse_type_ratio={'upper_only': 0.4, 'upper_mid': 0.3, 'mid_only': 0.3},
                 ellipse_aspect_range=(1.3, 1.7),
                 ellipse_rotate_range=(-180, 180),
                 color_ratio={'red': 0.65, 'blue': 0.35},
                 wl_path='wl_images',
                 bg_path='bg_images',
                 font_path='fonts'):
    """读取标题 txt 和小标题 txt，使用多进程批量生成圆形/椭圆印章。"""
    titles = load_lines(title_txt_path)
    mid_list = load_lines(mid_txt_path)

    join_low, join_high = join_size_range
    if join_low > join_high:
        join_low, join_high = join_high, join_low
    if join_low <= 0:
        raise ValueError(f'合成印章裁剪范围必须大于0: {join_size_range}')
    join_size_range = (join_low, join_high)

    valid_shapes = {'circle', 'ellipse'}
    if not any(k in valid_shapes and float(v) > 0 for k, v in shape_ratio.items()):
        raise ValueError(f'shape_ratio 配置无效: {shape_ratio}')

    valid_ellipse_types = {'upper_only', 'upper_mid', 'mid_only'}
    if not any(k in valid_ellipse_types and float(v) > 0 for k, v in ellipse_type_ratio.items()):
        raise ValueError(f'ellipse_type_ratio 配置无效: {ellipse_type_ratio}')

    aspect_low, aspect_high = ellipse_aspect_range
    if aspect_low > aspect_high:
        aspect_low, aspect_high = aspect_high, aspect_low
    if aspect_low <= 1:
        raise ValueError(f'椭圆长宽比范围必须大于1: {ellipse_aspect_range}')
    ellipse_aspect_range = (aspect_low, aspect_high)

    rotate_low, rotate_high = ellipse_rotate_range
    if rotate_low > rotate_high:
        rotate_low, rotate_high = rotate_high, rotate_low
    ellipse_rotate_range = (rotate_low, rotate_high)

    valid_colors = {'red', 'blue'}
    if not any(k in valid_colors and float(v) > 0 for k, v in color_ratio.items()):
        raise ValueError(f'color_ratio 配置无效: {color_ratio}')

    os.makedirs(make_path, exist_ok=True)

    try:
        wl_image_path_list = get_files_list(wl_path)
    except FileNotFoundError:
        wl_image_path_list = []

    # 没有纹理图片时自动生成程序化纹理，保证脚本可以直接运行
    if not wl_image_path_list:
        os.makedirs(wl_path, exist_ok=True)
        from generateTextures import generate_procedural_texture
        for i in range(4):
            tex = generate_procedural_texture(400, 500, seed=2024 + i)
            tex_path = os.path.join(wl_path, f'wl_auto_{i}.png')
            tex.save(tex_path)
            wl_image_path_list.append(tex_path)
        print(f'未找到纹理图片，已自动生成 {len(wl_image_path_list)} 张到: {wl_path}')

    bg_image_path_list = get_files_list(bg_path)
    font_path_list = get_files_list(font_path)

    if not bg_image_path_list:
        raise ValueError(f'背景图片目录为空: {bg_path}')
    if not font_path_list:
        raise ValueError(f'字体目录为空: {font_path}')

    # 进程数不超过任务数，避免空闲进程
    process_num = max(1, min(int(process_num), len(titles)))

    config = {
        'make_path': make_path,
        'mid_list': mid_list,
        'down_num': down_num,
        'join_size_range': join_size_range,
        'shape_ratio': shape_ratio,
        'ellipse_type_ratio': ellipse_type_ratio,
        'ellipse_aspect_range': ellipse_aspect_range,
        'ellipse_rotate_range': ellipse_rotate_range,
        'color_ratio': color_ratio,
        'wl_image_path_list': wl_image_path_list,
        'bg_image_path_list': bg_image_path_list,
        'font_path_list': font_path_list,
    }

    tasks = list(enumerate(titles))
    total = len(tasks)

    ctx = get_context()
    success = 0
    results = []
    print(f'开始生成印章：共 {total} 个标题，使用 {process_num} 个进程')

    with ctx.Pool(processes=process_num, initializer=init_worker,
                  initargs=(config,)) as pool:
        for done, result in enumerate(pool.imap_unordered(render_one, tasks, chunksize=1), start=1):
            results.append(result)
            if result['ok']:
                success += 1
                shape_name = '圆形' if result['shape'] == 'circle' else f"椭圆-{result['ellipse_type']}"
                print(f"[{done}/{total}] 成功 {SEAL_DIR_NAME}/{result['index']}.jpg "
                      f"类型={shape_name} 颜色={result['color']} 标题={result['title']} "
                      f"小标题={result['mid']} 数字={result['down']}")
            else:
                print(f"[{done}/{total}] 失败 {result['index']} 标题={result['title']} 错误={result['error']}")

    # 按标题原始顺序写入 labels.txt，每行格式：文件名,标签（不重复，不带目录路径）
    results.sort(key=lambda r: r['index'])
    labels_path = os.path.join(make_path, 'labels.txt')
    with open(labels_path, 'w', encoding='utf-8') as f:
        for r in results:
            if not r['ok']:
                continue
            f.write(f"{r['index']}.jpg,{r['label']}\n")

    print(f'生成完成：成功 {success}/{total}，标签文件：{labels_path}')


if __name__ == '__main__':
    # ==================== 配置区 ====================
    title_txt_path = 'dicts/titles.txt'      # 印章标题文件，每行一个标题
    mid_txt_path = 'dicts/mid_titles.txt'    # 小标题文件，每行一个候选小标题
    make_path = 'make_data'                  # 生成数据保存路径
    down_num = (3, 8)                        # 下圈数字个数范围
    join_size_range = (200, 300)             # 合成印章裁剪图长边范围（像素），随机取值
    process_num = min(8, max(1, (os.cpu_count() or 4) - 1))  # 并发进程数，可按需调整

    # 圆章 / 椭圆章生成比例
    shape_ratio = {'circle': 0.5, 'ellipse': 0.5}
    # 椭圆三种布局比例
    ellipse_type_ratio = {
        'upper_only': 0.4,  # 标题沿上环展开
        'upper_mid': 0.3,   # 标题沿上环展开 + 中间一行文本
        'mid_only': 0.3,    # 无上环，中间一行印章标题
    }
    # 椭圆长轴 / 短轴比例范围
    ellipse_aspect_range = (1.3, 1.7)
    # 椭圆印章随机旋转角度范围（度），默认全角度随机；如需仅小角度倾斜可改为 (-45, 45)
    ellipse_rotate_range = (-180, 180)
    # 印章颜色比例：红章 / 蓝章
    color_ratio = {'red': 0.65, 'blue': 0.35}

    wl_path = 'wl_images'                    # 纹理图片路径，为空时会自动生成纹理
    bg_path = 'bg_images'                    # 背景图片路径
    font_path = 'fonts'                      # 字体文件路径
    # ================================================

    run_generate(
        title_txt_path=title_txt_path,
        mid_txt_path=mid_txt_path,
        make_path=make_path,
        down_num=down_num,
        join_size_range=join_size_range,
        shape_ratio=shape_ratio,
        ellipse_type_ratio=ellipse_type_ratio,
        ellipse_aspect_range=ellipse_aspect_range,
        ellipse_rotate_range=ellipse_rotate_range,
        color_ratio=color_ratio,
        process_num=process_num,
        wl_path=wl_path,
        bg_path=bg_path,
        font_path=font_path,
    )
