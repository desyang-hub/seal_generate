# -*- coding: utf-8 -*-
"""
sealGenerateTxt.py

在 sealGenerate.py 基础上改造：
1. 上环文字直接读取标题 txt（每行一个印章标题），一个标题生成一个印章；
2. 中部小标题从指定小标题 txt 中随机选取一行；
3. 下环数字保持随机生成；
4. 使用 multiprocessing.Pool 多进程并发生成，提升批量生成效率；
5. 输出结构：纯印章保存到 {make_path}/seals/{index}.jpg，
   合成印章保存到 {make_path}/images/{index}.jpg，二者文件名同名且尺寸一致；
   合成印章裁剪图边长在 join_size_range（如 200~300）内随机；
   同时生成 {make_path}/labels.txt，每行格式为：文件名,标签（每个印章仅一行，不带目录路径）。

运行：
    python sealGenerateTxt.py
"""

import os
import random
from math import pi, cos, sin, tan
from multiprocessing import get_context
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
                 join_size_range=(200, 300),  # 合成印章裁剪图边长范围（像素）
                 save_name='stamp'
                 ):

        self.img_wl_path = img_wl_path  # 纹理图路径
        self.img_bg_path = img_bg_path  # 背景图路径
        self.save_path = save_path  # 纯印章保存图片路径
        self.save_join_path = save_join_path if save_join_path is not None else save_path  # 合成印章保存图片路径
        self.join_size_range = join_size_range  # 合成印章裁剪图边长范围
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

    def draw_stamp(self):
        # 打开纹理图像（目前未实际使用纹理效果）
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

        self.img = img.filter(ImageFilter.GaussianBlur(0.6))

    def show_stamp(self):
        if self.img:
            self.img.show()

    def join_stamp(self):
        if self.img:
            background = Image.open(self.img_bg_path)
            foreground = self.img

            b_w, b_h = background.size
            f_w, f_h = foreground.size

            # 最终裁剪出的合成图边长在设定范围内随机
            low, high = self.join_size_range
            if low > high:
                low, high = high, low
            target = random.randint(low, high)

            # 若背景小于目标裁剪尺寸，则等比例放大背景
            if b_w < target or b_h < target:
                scale = max(target / b_w, target / b_h)
                b_w, b_h = max(target, int(b_w * scale)), max(target, int(b_h * scale))
                background = background.resize((b_w, b_h))

            # 对印章进行随机缩放，同时保证印章不超过目标裁剪区域
            scale_factor = random.uniform(0.4, 1)
            max_f = max(f_w, f_h)
            if max_f * scale_factor > target:
                scale_factor = target / max_f
            f_w, f_h = max(1, int(f_w * scale_factor)), max(1, int(f_h * scale_factor))
            foreground = foreground.resize((f_w, f_h))

            # 在背景上随机选取 target x target 的裁剪区域
            crop_x = random.randint(0, b_w - target)
            crop_y = random.randint(0, b_h - target)

            # 将印章粘贴在裁剪区域内的随机位置，保证印章完整落在裁剪区域内
            paste_x = random.randint(crop_x, crop_x + target - f_w)
            paste_y = random.randint(crop_y, crop_y + target - f_h)

            background.paste(im=foreground, box=(paste_x, paste_y), mask=foreground)
            self.join_img = background.crop((crop_x, crop_y, crop_x + target, crop_y + target))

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


def get_random_number(char_len=(3, 8)):
    """随机生成下环数字字符串。"""
    low, high = char_len
    if low > high:
        low, high = high, low
    length = random.randint(low, high)
    return ''.join(random.choices('0123456789', k=length))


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
        # 小标题：从给定列表随机选择
        mid_title = random.choice(config['mid_list'])
        # 下环数字：随机生成
        words_down = get_random_number(config['down_num'])

        ############# 设置随机参数 #############
        red_color = (255 - random.randint(0, 10), 0 + random.randint(0, 10), 0 + random.randint(0, 10),
                     180 + random.randint(-10, 10))
        stamp.fill = red_color
        stamp.edge = random.randint(4, 6)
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

        stamp.img_wl_path = random.choice(config['wl_image_path_list'])
        stamp.ch_font = random.choice(config['font_path_list'])
        stamp.img_bg_path = random.choice(config['bg_image_path_list'])
        stamp.join_size_range = config['join_size_range']
        stamp.save_name = str(index)
        ########################################

        stamp.draw_stamp()
        stamp.join_stamp()
        stamp.save_stamp()
        stamp.save_join_stamp()

        return {
            'ok': True, 'index': index, 'title': title,
            'mid': mid_title, 'down': words_down, 'error': None
        }
    except Exception as e:
        return {
            'ok': False, 'index': index, 'title': title,
            'mid': None, 'down': None, 'error': repr(e)
        }


def run_generate(title_txt_path,
                 mid_txt_path,
                 make_path='make_data',
                 down_num=(3, 8),
                 process_num=4,
                 join_size_range=(200, 300),
                 wl_path='wl_images',
                 bg_path='bg_images',
                 font_path='fonts'):
    """读取标题 txt 和小标题 txt，使用多进程批量生成印章。"""
    titles = load_lines(title_txt_path)
    mid_list = load_lines(mid_txt_path)

    join_low, join_high = join_size_range
    if join_low > join_high:
        join_low, join_high = join_high, join_low
    if join_low <= 0:
        raise ValueError(f'合成印章裁剪范围必须大于0: {join_size_range}')
    join_size_range = (join_low, join_high)

    os.makedirs(make_path, exist_ok=True)

    wl_image_path_list = get_files_list(wl_path)
    bg_image_path_list = get_files_list(bg_path)
    font_path_list = get_files_list(font_path)

    if not wl_image_path_list:
        raise ValueError(f'纹理图片目录为空: {wl_path}')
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
                print(f"[{done}/{total}] 成功 {SEAL_DIR_NAME}/{result['index']}.jpg "
                      f"标题={result['title']} 小标题={result['mid']} 数字={result['down']}")
            else:
                print(f"[{done}/{total}] 失败 {result['index']} 标题={result['title']} 错误={result['error']}")

    # 按标题原始顺序写入 labels.txt，每行格式：文件名,标签（不重复，不带目录路径）
    results.sort(key=lambda r: r['index'])
    labels_path = os.path.join(make_path, 'labels.txt')
    with open(labels_path, 'w', encoding='utf-8') as f:
        for r in results:
            if not r['ok']:
                continue
            label_text = f"{r['title']}#{r['mid']}#{r['down']}"
            f.write(f"{r['index']}.jpg,{label_text}\n")

    print(f'生成完成：成功 {success}/{total}，标签文件：{labels_path}')


if __name__ == '__main__':
    # ==================== 配置区 ====================
    title_txt_path = 'dicts/titles.txt'      # 印章标题文件，每行一个标题
    mid_txt_path = 'dicts/mid_titles.txt'    # 小标题文件，每行一个候选小标题
    make_path = 'make_data'                  # 生成数据保存路径
    down_num = (3, 8)                        # 下圈数字个数范围
    join_size_range = (200, 300)             # 合成印章裁剪图边长范围（像素），随机取值
    process_num = min(8, max(1, (os.cpu_count() or 4) - 1))  # 并发进程数，可按需调整

    wl_path = 'wl_images'                    # 纹理图片路径（未实际使用）
    bg_path = 'bg_images'                    # 背景图片路径
    font_path = 'fonts'                      # 字体文件路径
    # ================================================

    run_generate(
        title_txt_path=title_txt_path,
        mid_txt_path=mid_txt_path,
        make_path=make_path,
        down_num=down_num,
        join_size_range=join_size_range,
        process_num=process_num,
        wl_path=wl_path,
        bg_path=bg_path,
        font_path=font_path,
    )
