import argparse
import math
from pathlib import Path
import subprocess
import tempfile
import time
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont


WIDTH = 720
HEIGHT = 1280
FPS = 24
DURATION = 40
SAMPLE_RATE = 22050
SIZE = (WIDTH, HEIGHT)
CYAN = (138, 255, 239)
GOLD = (255, 216, 146)
PINK = (236, 133, 240)
ROOT = Path(__file__).resolve().parent
FONT_ROOT = Path("/usr/share/fonts/truetype/dejavu")


def mix(first, second, amount):
    return tuple(int(left * (1 - amount) + right * amount) for left, right in zip(first, second))


def smoothstep(amount):
    amount = max(0.0, min(1.0, amount))
    return amount * amount * (3 - 2 * amount)


def star(draw, center_x, center_y, radius, color, slender=0.18):
    points = []
    for index in range(8):
        angle = index * math.pi / 4 - math.pi / 2
        length = radius if index % 2 == 0 else radius * slender
        points.append((center_x + math.cos(angle) * length, center_y + math.sin(angle) * length))
    draw.polygon(points, fill=color)


def curved(points, subdivisions=10, closed=False):
    source = list(points)
    padded = source[-1:] + source + source[:2] if closed else source[:1] + source + source[-1:]
    result = []
    for index in range(len(padded) - 3):
        first, second, third, fourth = padded[index:index + 4]
        for step in range(subdivisions):
            amount = step / subdivisions
            square = amount * amount
            cube = square * amount
            result.append(tuple(0.5 * ((2 * second[axis]) + (-first[axis] + third[axis]) * amount
                                    + (2 * first[axis] - 5 * second[axis] + 4 * third[axis] - fourth[axis]) * square
                                    + (-first[axis] + 3 * second[axis] - 3 * third[axis] + fourth[axis]) * cube)
                                for axis in range(2)))
    if not closed:
        result.append(source[-1])
    return result


def bloom(image, emission, power=1.0):
    small = emission.resize((180, 320), Image.Resampling.BILINEAR)
    near = small.filter(ImageFilter.GaussianBlur(3)).resize(SIZE, Image.Resampling.BILINEAR)
    far = small.resize((90, 160)).filter(ImageFilter.GaussianBlur(5)).resize(SIZE, Image.Resampling.BILINEAR)
    if power != 1:
        near = near.point(lambda value: int(value * power))
        far = far.point(lambda value: int(value * power))
    return ImageChops.screen(ImageChops.screen(image, near), far)


def light(image, center_x, center_y, radius, color, strength=1.0, stretch=1.0):
    low_width, low_height = 180, 320
    coord_y, coord_x = np.mgrid[0:low_height, 0:low_width].astype(np.float32)
    distance = ((coord_x * 4 - center_x) / radius) ** 2 + ((coord_y * 4 - center_y) / (radius * stretch)) ** 2
    field = np.exp(-distance * 2.8) * strength
    pixels = np.clip(field[:, :, None] * np.array(color, dtype=np.float32), 0, 255).astype(np.uint8)
    overlay = Image.fromarray(pixels).resize(SIZE, Image.Resampling.BILINEAR)
    return ImageChops.screen(image, overlay)


def chrome_polygon(image, points, tint=0, edge=True):
    left = max(0, int(min(point[0] for point in points)) - 2)
    top = max(0, int(min(point[1] for point in points)) - 2)
    right = min(WIDTH, int(max(point[0] for point in points)) + 3)
    bottom = min(HEIGHT, int(max(point[1] for point in points)) + 3)
    if right <= left or bottom <= top:
        return
    local_size = (right - left, bottom - top)
    mask = Image.new("L", local_size)
    local_points = [(point[0] - left, point[1] - top) for point in points]
    ImageDraw.Draw(mask).polygon(local_points, fill=255)
    coord_y, coord_x = np.mgrid[0:local_size[1], 0:local_size[0]].astype(np.float32)
    phase = coord_y / max(1, local_size[1] - 1) + coord_x / max(1, local_size[0] - 1) * 0.17
    stops = np.array([0, 0.12, 0.30, 0.43, 0.49, 0.52, 0.65, 0.83, 1.18])
    colors = np.array([(202, 237, 245), (73, 102, 137), (198, 199, 230), (34, 45, 78),
                       (7, 17, 38), (219, 255, 246), (80, 137, 155), (111, 84, 139), (16, 24, 48)])
    pixels = np.stack([np.interp(phase, stops, colors[:, channel]) for channel in range(3)], axis=2)
    if tint:
        pixels[:, :, 0] *= 1 - tint * 0.24
        pixels[:, :, 1] *= 1 + tint * 0.10
    image.paste(Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)), (left, top), mask)
    if edge:
        ImageDraw.Draw(image).line(points + points[:1], fill=(162, 228, 233), width=2, joint="curve")


def chrome_ring(image, center_x, center_y, radius_x, radius_y, thickness):
    left = max(0, int(center_x - radius_x - 2))
    top = max(0, int(center_y - radius_y - 2))
    right = min(WIDTH, int(center_x + radius_x + 3))
    bottom = min(HEIGHT, int(center_y + radius_y + 3))
    mask = Image.new("L", (right - left, bottom - top))
    draw = ImageDraw.Draw(mask)
    outer = (center_x - radius_x - left, center_y - radius_y - top,
             center_x + radius_x - left, center_y + radius_y - top)
    inner = (outer[0] + thickness, outer[1] + thickness, outer[2] - thickness, outer[3] - thickness)
    draw.ellipse(outer, fill=255)
    draw.ellipse(inner, fill=0)
    metallic = Image.new("RGB", SIZE)
    chrome_polygon(metallic, [(left, top), (right, top), (right, bottom), (left, bottom)], edge=False)
    image.paste(metallic.crop((left, top, right, bottom)), (left, top), mask)
    outline = ImageDraw.Draw(image)
    outline.ellipse((center_x - radius_x, center_y - radius_y, center_x + radius_x, center_y + radius_y),
                    outline=(187, 245, 255), width=2)
    outline.ellipse((center_x - radius_x + thickness, center_y - radius_y + thickness,
                     center_x + radius_x - thickness, center_y + radius_y - thickness),
                    outline=(255, 220, 175), width=2)
    outline.arc((center_x - radius_x + 5, center_y - radius_y + 5,
                 center_x + radius_x - 5, center_y + radius_y - 5), 190, 279, fill=(247, 255, 250), width=4)


def sigil(image, emission, center_x, center_y, radius, angle=0, squash=1.0, color=GOLD):
    draw = ImageDraw.Draw(image)
    glow = ImageDraw.Draw(emission)

    def position(length, radians):
        return (center_x + math.cos(radians) * length, center_y + math.sin(radians) * length * squash)

    for scale, width, shade in [(1, 2, color), (0.96, 1, mix(color, (45, 45, 90), 0.35)),
                                (0.79, 2, CYAN), (0.75, 1, color), (0.56, 1, mix(color, CYAN, 0.5))]:
        bounds = (center_x - radius * scale, center_y - radius * scale * squash,
                  center_x + radius * scale, center_y + radius * scale * squash)
        draw.ellipse(bounds, outline=shade, width=width)
        glow.ellipse(bounds, outline=shade, width=3)
    for index in range(96):
        radians = angle + index * math.tau / 96
        length = 0.045 if index % 4 == 0 else 0.019
        endpoints = [position(radius * 0.96, radians), position(radius * (0.96 - length), radians)]
        draw.line(endpoints, fill=color, width=2 if index % 4 == 0 else 1)
    for index in range(12):
        radians = -angle * 0.7 + index * math.tau / 12
        glyph_x, glyph_y = position(radius * 0.85, radians)
        glyph_size = radius * 0.025
        tangent_x, tangent_y = -math.sin(radians), math.cos(radians) * squash
        normal_x, normal_y = math.cos(radians), math.sin(radians) * squash
        glyph = [(glyph_x + tangent_x * glyph_size * across + normal_x * glyph_size * outward,
                  glyph_y + tangent_y * glyph_size * across + normal_y * glyph_size * outward)
                 for across, outward in [(-1, -1), (-1, 1), (0, 0.2), (1, 1), (1, -1)]]
        draw.line(glyph, fill=color, width=2)
        if index % 3 == 0:
            draw.line([position(radius * 0.57, radians), position(radius * 0.72, radians)], fill=color, width=1)
    for offset in range(3):
        radians = angle * 0.4 + offset * math.tau / 3 - math.pi / 2
        triangle = [position(radius * 0.70, radians + vertex * math.tau / 3) for vertex in range(3)]
        draw.line(triangle + triangle[:1], fill=mix(color, (40, 50, 90), 0.48), width=1)
    for index in range(4):
        spark_x, spark_y = position(radius, angle + index * math.pi / 2)
        star(draw, spark_x, spark_y, max(5, radius * 0.027), (255, 250, 212))
        glow.ellipse((spark_x - 6, spark_y - 6, spark_x + 6, spark_y + 6), fill=color)


def crystal(image, center_x, base_y, height, width, lean=0, tint=0.6):
    peak = (center_x + lean, base_y - height)
    shoulder = base_y - height * 0.78
    middle = (center_x + width * 0.10, base_y - height * 0.10)
    chrome_polygon(image, [(center_x - width * 0.50, base_y), (center_x - width * 0.43, shoulder),
                           peak, middle], tint=tint)
    chrome_polygon(image, [peak, (center_x + width * 0.42, shoulder + height * 0.10),
                           (center_x + width * 0.50, base_y), middle], tint=1)
    ImageDraw.Draw(image).line([peak, middle, (center_x + width * 0.50, base_y)], fill=(181, 255, 247), width=2)


def pyramid(image, center_x, center_y, width, height):
    peak = (center_x, center_y - height)
    chrome_polygon(image, [(center_x - width / 2, center_y), peak, (center_x + width * 0.12, center_y + width * 0.16)])
    chrome_polygon(image, [peak, (center_x + width / 2, center_y - width * 0.12),
                           (center_x + width * 0.12, center_y + width * 0.16)], tint=0.6)
    draw = ImageDraw.Draw(image)
    draw.line([(center_x - width / 2, center_y + 14), (center_x + width * 0.12, center_y + width * 0.16 + 14),
               (center_x + width / 2, center_y - width * 0.12 + 14)], fill=GOLD, width=2)


def moon(image, center_x, center_y, radius, hue, seed):
    random = np.random.default_rng(seed)
    diameter = int(radius * 2 + 4)
    coord_y, coord_x = np.mgrid[0:diameter, 0:diameter].astype(np.float32)
    local_x = (coord_x - diameter / 2) / radius
    local_y = (coord_y - diameter / 2) / radius
    distance = local_x ** 2 + local_y ** 2
    normal = np.sqrt(np.clip(1 - distance, 0, 1))
    illumination = np.clip(normal * 0.60 - local_x * 0.62 - local_y * 0.32, 0.02, 1)
    bands = 0.93 + 0.07 * np.sin(local_y * 41 + np.sin(local_x * 8) * 2)
    dust = random.uniform(0.94, 1.04, (diameter, diameter))
    pixels = np.clip(illumination[:, :, None] * bands[:, :, None] * dust[:, :, None]
                     * np.array(hue)[None, None, :] + 10, 0, 255).astype(np.uint8)
    alpha = (np.clip((1 - distance) * radius, 0, 1) * 255).astype(np.uint8)
    sprite = Image.fromarray(pixels).convert("RGBA")
    sprite.putalpha(Image.fromarray(alpha))
    image.paste(sprite, (int(center_x - diameter / 2), int(center_y - diameter / 2)), sprite)
    ImageDraw.Draw(image).arc((center_x - radius, center_y - radius, center_x + radius, center_y + radius),
                             177, 300, fill=mix(hue, (255, 255, 255), 0.4), width=2)


def background(shot):
    random = np.random.default_rng(7394 + shot * 111)
    low_width, low_height = 180, 320
    coord_y, coord_x = np.mgrid[0:low_height, 0:low_width].astype(np.float32)
    coord_x /= low_width
    coord_y /= low_height
    clouds = np.zeros((low_height, low_width), dtype=np.float32)
    for columns, rows, weight in [(5, 9, 0.53), (12, 20, 0.25), (30, 52, 0.14), (70, 110, 0.08)]:
        noise = Image.fromarray(random.integers(0, 256, (rows, columns), dtype=np.uint8))
        noise = noise.resize((low_width, low_height), Image.Resampling.BICUBIC)
        clouds += np.asarray(noise).astype(np.float32) / 255 * weight
    curl = np.sin(coord_x * 8 + coord_y * 5 + clouds * 7) * 0.11
    diagonal = np.exp(-((coord_x - 0.26 - coord_y * 0.54 + curl) / 0.25) ** 2)
    other = np.exp(-((coord_x - 0.97 + coord_y * 0.72 - curl) / 0.30) ** 2)
    structure = np.clip((clouds - 0.22) * 2.0, 0, 1.3) ** 1.6
    pixels = np.zeros((low_height, low_width, 3), dtype=np.float32)
    pixels[:] = (6, 7, 24)
    pixels += coord_y[:, :, None] * np.array([23, 7, 39], dtype=np.float32)
    pixels += (diagonal * structure)[:, :, None] * np.array([15, 93, 100], dtype=np.float32)
    pixels += (other * structure)[:, :, None] * np.array([109, 25, 125], dtype=np.float32)
    pixels += (np.maximum(clouds - 0.50, 0) ** 2)[:, :, None] * np.array([140, 90, 170])
    if shot in (4, 7):
        dawn = np.exp(-((coord_y - 0.67) / 0.24) ** 2)
        pixels += dawn[:, :, None] * np.array([91, 36, 55])
    if shot == 2:
        pixels *= 0.72
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).resize(SIZE, Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(image)
    emission = Image.new("RGB", SIZE)
    glow = ImageDraw.Draw(emission)
    for index in range(1750):
        star_x = float(random.uniform(2, WIDTH - 2))
        star_y = float(random.uniform(0, HEIGHT))
        intensity = float(random.uniform(0.25, 0.9))
        color = mix((64, 103, 144), (233, 245, 255), intensity)
        if index % 11 == 0:
            color = mix(color, GOLD, 0.35)
        if index < 35:
            radius = float(random.uniform(2, 4))
            star(draw, star_x, star_y, radius, color)
            glow.ellipse((star_x - 3, star_y - 3, star_x + 3, star_y + 3), fill=color)
        else:
            draw.point((star_x, star_y), fill=color)
            if index % 8 == 0:
                draw.point((star_x + 1, star_y), fill=mix(color, (7, 9, 30), 0.5))
    return bloom(image, emission, 0.7)


def portal(image, center_x, center_y, radius_x, radius_y, seed):
    random = np.random.default_rng(seed)
    width, height = int(radius_x * 2), int(radius_y * 2)
    coord_y, coord_x = np.mgrid[0:height, 0:width].astype(np.float32)
    local_x = (coord_x - radius_x) / radius_x
    local_y = (coord_y - radius_y) / radius_y
    distance = np.sqrt(local_x ** 2 + local_y ** 2)
    angle = np.arctan2(local_y, local_x)
    turbulence = Image.fromarray(random.integers(0, 255, (38, 29), dtype=np.uint8))
    turbulence = turbulence.resize((width, height), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(6))
    turbulence = np.asarray(turbulence).astype(np.float32) / 255
    swirl = 0.5 + 0.5 * np.sin(angle * 3 + distance * 12 + np.sin(local_y * 8) * 1.5 + turbulence * 4)
    core = np.exp(-distance ** 2 * 3)
    pixels = np.zeros((height, width, 3), dtype=np.float32)
    pixels[:] = (15, 16, 54)
    pixels += (swirl * (0.35 + core))[:, :, None] * np.array([62, 61, 118])
    pixels += core[:, :, None] * np.array([107, 116, 111])
    pixels += (np.sin(angle * 2 - distance * 10) ** 12 * core)[:, :, None] * np.array([26, 70, 68])
    filaments = np.exp(-(np.sin(angle * 2 + distance * 11 + turbulence * 2) / 0.14) ** 2) * core
    pixels += filaments[:, :, None] * np.array([42, 62, 71])
    pixels += (np.maximum(turbulence - 0.35, 0) * core)[:, :, None] * np.array([85, 19, 83])
    texture = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(texture)
    for index in range(210):
        star_x = int(random.integers(0, width))
        star_y = int(random.integers(0, height))
        draw.point((star_x, star_y), fill=(200, 231, 239))
    alpha = Image.fromarray((np.clip((1 - distance) * 80, 0, 1) * 255).astype(np.uint8))
    image.paste(texture, (int(center_x - radius_x), int(center_y - radius_y)), alpha)


def cloud_bank(image, horizon, seed, tint=(70, 65, 122)):
    random = np.random.default_rng(seed)
    noise = Image.fromarray(random.integers(0, 255, (24, 45), dtype=np.uint8))
    noise = np.asarray(noise.resize((180, 320), Image.Resampling.BICUBIC)).astype(np.float32) / 255
    coord_y, coord_x = np.mgrid[0:320, 0:180].astype(np.float32)
    height_field = horizon + 85 * np.sin(coord_x / 18) + noise * 110
    opacity = np.clip((coord_y * 4 - height_field) / 180, 0, 1)
    pixels = np.zeros((320, 180, 4), dtype=np.uint8)
    for channel in range(3):
        pixels[:, :, channel] = np.clip(tint[channel] + noise * 29 - coord_y * 0.06, 0, 255).astype(np.uint8)
    pixels[:, :, 3] = (opacity * 235).astype(np.uint8)
    cloud = Image.fromarray(pixels).resize(SIZE, Image.Resampling.BILINEAR)
    image.paste(cloud, (0, 0), cloud)


def terrain(image, top=1080):
    chrome_polygon(image, [(-40, top + 100), (100, top - 6), (350, top - 62), (640, top + 22),
                           (770, top + 160), (720, HEIGHT), (0, HEIGHT)], tint=0.6)
    chrome_polygon(image, [(0, top + 100), (350, top - 62), (220, HEIGHT), (0, HEIGHT)], tint=0.5)
    chrome_polygon(image, [(350, top - 62), (470, HEIGHT), (220, HEIGHT)], tint=1)
    chrome_polygon(image, [(350, top - 62), (640, top + 22), (720, HEIGHT), (470, HEIGHT)], tint=0.1)
    ImageDraw.Draw(image).line([(0, top + 85), (350, top - 62), (720, top + 90)], fill=GOLD, width=2)


def build_scene(shot):
    image = background(shot)
    emission = Image.new("RGB", SIZE)
    glow = ImageDraw.Draw(emission)
    if shot == 0:
        image = light(image, 360, 450, 440, (64, 124, 177), 0.6)
        portal(image, 360, 460, 252, 328, 71)
        chrome_ring(image, 360, 460, 286, 358, 28)
        draw = ImageDraw.Draw(image)
        for offset in (-1, 1):
            draw.arc((34, 68, 686, 850), 12 if offset == 1 else 192,
                     165 if offset == 1 else 345, fill=(129, 111, 170), width=1)
        for angle in (-0.9, 0.85, 2.15, 3.95):
            center_x = 360 + math.cos(angle) * 310
            center_y = 460 + math.sin(angle) * 385
            pyramid(image, center_x, center_y, 38, 52)
        cloud_bank(image, 880, 91, (27, 33, 68))
        terrain(image, 1110)
        crystal(image, 40, 1200, 330, 95, lean=30)
        crystal(image, 690, 1250, 250, 100, lean=-30)
    elif shot == 1:
        image = light(image, 440, 430, 380, (38, 116, 123), 0.5)
        draw = ImageDraw.Draw(image)
        for index in range(14):
            points = [(float(coord_x), float(240 + index * 9 + 90 * math.sin(coord_x / 260 + index * 0.06)))
                      for coord_x in range(-20, 761, 12)]
            color = mix((31, 97, 122), (151, 82, 184), index / 14)
            draw.line(points, fill=color, width=3)
            ImageDraw.Draw(emission).line(points, fill=color, width=5)
        moon(image, 146, 185, 78, (179, 235, 237), 84)
        moon(image, 564, 230, 45, (244, 196, 220), 85)
        pyramid(image, 135, 615, 205, 205)
        pyramid(image, 548, 553, 222, 245)
        pyramid(image, 350, 375, 104, 130)
        cloud_bank(image, 765, 98, (33, 44, 74))
        chrome_polygon(image, [(332, 730), (388, 730), (850, 1280), (-130, 1280)], tint=0.4)
        chrome_polygon(image, [(344, 730), (376, 730), (560, 1280), (160, 1280)], tint=0.8)
        draw = ImageDraw.Draw(image)
        for index in range(1, 12):
            amount = (index / 12) ** 2
            road_y = 730 + amount * 550
            road_half = 28 + amount * 462
            draw.line([(360 - road_half, road_y), (360 + road_half, road_y)], fill=(99, 174, 185), width=2)
        for offset in (-1, 1):
            rail = [(360 + offset * 29, 730), (360 + offset * 490, 1280)]
            draw.line(rail, fill=GOLD, width=4)
            glow.line(rail, fill=GOLD, width=6)
            for index in range(1, 7):
                amount = (index / 7) ** 2
                post_x = 360 + offset * (29 + 461 * amount)
                post_y = 730 + amount * 550
                draw.line([(post_x, post_y), (post_x, post_y - 18 - amount * 60)], fill=CYAN, width=3)
    elif shot == 2:
        image = light(image, 350, 540, 450, (89, 69, 125), 0.6)
        for index in range(4):
            center_x = 90 + index * 185
            ImageDraw.Draw(image).line([(center_x, 0), (center_x - 160, 1280)], fill=(43, 38, 75), width=1)
        moon(image, 560, 175, 28, (204, 196, 229), 22)
    elif shot == 3:
        image = light(image, 360, 500, 480, (48, 94, 120), 0.7)
        for index, values in enumerate([(25, 1040, 405, 92, 35), (170, 970, 290, 88, -18),
                                        (264, 1020, 415, 86, 15), (478, 1000, 500, 100, -26),
                                        (586, 1090, 385, 90, 20), (714, 1060, 535, 90, -18)]):
            crystal(image, *values, tint=0.6 + index * 0.04)
        cloud_bank(image, 995, 43, (33, 54, 82))
        terrain(image, 1190)
        crystal(image, 48, 1350, 820, 192, 32)
        crystal(image, 690, 1390, 920, 188, -15)
        for center_x, center_y in [(97, 775), (615, 875), (202, 971)]:
            star(ImageDraw.Draw(image), center_x, center_y, 13, (229, 255, 246))
            glow.ellipse((center_x - 9, center_y - 9, center_x + 9, center_y + 9), fill=CYAN)
    elif shot == 4:
        image = light(image, 360, 780, 580, (170, 74, 118), 0.6, 0.6)
        moon(image, 565, 225, 68, (237, 211, 244), 58)
        draw = ImageDraw.Draw(image)
        for index in range(3):
            draw.ellipse((35 - index * 30, 520 - index * 38, 710 + index * 35, 760 + index * 16),
                         outline=(130, 113, 176), width=2)
        buildings = [(63, 765, 256, 61), (155, 705, 360, 66), (255, 650, 380, 58),
                     (355, 710, 255, 53), (463, 670, 400, 75), (590, 745, 315, 69), (686, 805, 220, 58)]
        for center_x, base_y, height, width in buildings:
            chrome_polygon(image, [(center_x - width / 2, base_y - height), (center_x + width / 2, base_y - height - 25),
                                   (center_x + width / 2, base_y), (center_x, base_y + 70),
                                   (center_x - width / 2, base_y)])
            chrome_polygon(image, [(center_x - width / 2, base_y - height), (center_x, base_y - height + 10),
                                   (center_x, base_y + 70), (center_x - width / 2, base_y)], tint=1)
            draw = ImageDraw.Draw(image)
            draw.line([(center_x + width * 0.26, base_y - height + 25), (center_x + width * 0.26, base_y - 16)],
                      fill=GOLD, width=3)
            glow.line([(center_x + width * 0.26, base_y - height + 25), (center_x + width * 0.26, base_y - 16)],
                      fill=GOLD, width=5)
            for index in range(5):
                center_y = base_y - height + 45 + index * 25
                draw.line([(center_x - 8, center_y), (center_x + 6, center_y - 5)], fill=CYAN, width=2)
            pyramid(image, center_x, base_y - height - 45, width * 0.70, 45)
        cloud_bank(image, 770, 53, (87, 68, 118))
        chrome_ring(image, 360, 1115, 257, 51, 15)
        draw = ImageDraw.Draw(image)
        draw.ellipse((120, 1070, 600, 1140), fill=(29, 50, 70), outline=GOLD, width=3)
        draw.arc((168, 1081, 552, 1129), 0, 360, fill=(81, 172, 183), width=2)
        glow.arc((110, 1064, 610, 1166), 0, 360, fill=CYAN, width=5)
    elif shot == 5:
        image = light(image, 380, 450, 550, (46, 116, 136), 0.55)
        draw = ImageDraw.Draw(image)
        for index in range(3):
            radius = 265 + index * 18
            draw.arc((360 - radius, 465 - radius * 1.15, 360 + radius, 465 + radius * 1.15),
                     8 + index * 12, 302 + index * 5, fill=(71, 117, 139), width=1)
        cloud_bank(image, 1040, 66, (42, 48, 86))
        terrain(image, 1230)
        crystal(image, 120, 1320, 370, 175, 50)
        crystal(image, 625, 1350, 260, 130, -30)
    elif shot == 6:
        image = light(image, 360, 690, 440, (62, 155, 165), 0.7)
        portal(image, 360, 680, 158, 370, 444)
        arch = [(202, 1050), (202, 450), (260, 330), (360, 270), (460, 330), (518, 450), (518, 1050)]
        draw = ImageDraw.Draw(image)
        draw.line(arch, fill=GOLD, width=10, joint="curve")
        glow.line(arch, fill=GOLD, width=17, joint="curve")
        for offset in (-1, 1):
            center_x = 360 + offset * 246
            chrome_polygon(image, [(center_x - 43, 1060), (center_x - 43, 410), (center_x, 275),
                                   (center_x + 43, 410), (center_x + 43, 1060), (center_x, 1100)])
            chrome_polygon(image, [(center_x - 43, 410), (center_x, 275), (center_x, 1100),
                                   (center_x - 43, 1060)], tint=1)
            draw = ImageDraw.Draw(image)
            draw.line([(center_x + offset * 15, 448), (center_x + offset * 15, 994)], fill=CYAN, width=3)
            glow.line([(center_x + offset * 15, 448), (center_x + offset * 15, 994)], fill=CYAN, width=8)
            for index in range(6):
                center_y = 500 + index * 73
                draw.line([(center_x - 8, center_y - 8), (center_x + 8, center_y),
                           (center_x - 8, center_y + 8)], fill=GOLD, width=2)
        for center_x, center_y, width in [(360, 150, 130), (250, 205, 56), (470, 205, 56)]:
            pyramid(image, center_x, center_y + 50, width, width * 0.72)
        chrome_polygon(image, [(0, 1100), (202, 1050), (518, 1050), (720, 1100), (720, 1280), (0, 1280)], tint=0.5)
        spill = Image.new("RGB", SIZE)
        ImageDraw.Draw(spill).polygon([(218, 1040), (502, 1040), (710, 1280), (20, 1280)], fill=(47, 80, 73))
        image = ImageChops.screen(image, spill)
    else:
        image = light(image, 360, 775, 600, (239, 139, 133), 0.75, 0.70)
        rays = Image.new("RGB", SIZE)
        draw = ImageDraw.Draw(rays)
        for index in range(19):
            angle = math.pi + index * math.pi / 18
            endpoint = (360 + math.cos(angle) * 1400, 835 + math.sin(angle) * 1400)
            draw.line([(360, 835), endpoint], fill=(39, 27, 42), width=10 + index % 3 * 6)
        rays = rays.filter(ImageFilter.GaussianBlur(7))
        image = ImageChops.screen(image, rays)
        moon(image, 360, 785, 145, (255, 216, 177), 333)
        chrome_ring(image, 360, 495, 286, 352, 26)
        chrome_ring(image, 360, 495, 306, 373, 7)
        cloud_bank(image, 850, 89, (100, 66, 103))
        terrain(image, 1150)
        for center_x, base_y, height, width in [(36, 1270, 260, 95), (680, 1300, 295, 100)]:
            crystal(image, center_x, base_y, height, width)
    return bloom(image, emission, 0.85)


def traveller(height, view="back", raised=False):
    supersample = 2 if height < 700 else 1
    unit = height * supersample
    origin_x, origin_y = unit * 0.50, unit * 1.52
    sprite = Image.new("RGBA", (int(unit * 1.13), int(unit * 1.57)))
    draw = ImageDraw.Draw(sprite)

    def position(point):
        return (origin_x + point[0] * unit, origin_y + point[1] * unit)

    def polygon(points, color):
        draw.polygon([position(point) for point in points], fill=color)

    def line(points, color, width=0.004):
        draw.line([position(point) for point in points], fill=color, width=max(1, int(width * unit)), joint="curve")

    polygon([(-0.12, -0.12), (-0.13, 0.022), (-0.035, 0.022), (-0.027, -0.12)], (9, 18, 29))
    polygon([(0.045, -0.12), (0.040, 0.025), (0.145, 0.025), (0.13, -0.12)], (9, 18, 29))
    line([(-0.14, 0.023), (-0.025, 0.023)], (183, 162, 115))
    line([(0.04, 0.025), (0.15, 0.025)], (183, 162, 115))
    cloak = [(-0.145, -0.76), (-0.225, -0.69), (-0.27, -0.43), (-0.345, -0.03),
             (-0.205, -0.075), (-0.12, -0.032), (0.01, -0.065), (0.115, -0.035),
             (0.295, -0.06), (0.23, -0.40), (0.19, -0.70), (0.11, -0.77)]
    polygon(cloak, (9, 32, 45))
    polygon([(-0.145, -0.76), (-0.225, -0.69), (-0.345, -0.03), (-0.205, -0.075),
             (-0.10, -0.55), (0.02, -0.70)], (23, 69, 77))
    polygon([(-0.10, -0.62), (-0.205, -0.075), (-0.12, -0.032), (-0.02, -0.06), (0.01, -0.65)], (12, 45, 56))
    polygon([(0.10, -0.70), (0.19, -0.70), (0.23, -0.40), (0.295, -0.06),
             (0.16, -0.10), (0.10, -0.40)], (17, 46, 60))
    polygon([(-0.015, -0.67), (-0.12, -0.032), (0.01, -0.065), (0.075, -0.45)], (6, 24, 38))
    line(cloak + cloak[:1], (84, 174, 172), 0.003)
    line([(-0.213, -0.68), (-0.28, -0.31), (-0.33, -0.047)], (173, 205, 175), 0.003)
    line([(-0.32, -0.038), (-0.205, -0.084), (-0.12, -0.043), (0.01, -0.076),
          (0.115, -0.047), (0.28, -0.072)], GOLD, 0.0035)
    for offset in (-0.11, 0.035, 0.14):
        line([(offset * 0.6, -0.58), (offset, -0.17)], (44, 95, 98), 0.002)
    for side in (-1, 1):
        line([(side * 0.19, -0.59), (side * 0.22, -0.37), (side * 0.255, -0.13)], (118, 150, 131), 0.0015)
        for index in range(7):
            stitch_y = -0.56 + index * 0.057
            stitch_x = side * (0.19 + index * 0.009)
            line([(stitch_x, stitch_y - 0.007), (stitch_x + side * 0.008, stitch_y),
                  (stitch_x, stitch_y + 0.007)], (169, 173, 132), 0.0015)
    line([(-0.23, -0.64), (-0.11, -0.59), (-0.025, -0.63)], (73, 119, 118), 0.003)
    hood = [(-0.146, -0.74), (-0.174, -0.85), (-0.13, -0.975), (-0.025, -1.045),
            (0.065, -1.00), (0.144, -0.89), (0.16, -0.76), (0.09, -0.69), (-0.045, -0.70)]
    polygon(hood, (12, 37, 48))
    polygon([(-0.146, -0.74), (-0.174, -0.85), (-0.13, -0.975), (-0.025, -1.045),
             (-0.045, -0.94), (-0.096, -0.80), (-0.045, -0.70)], (30, 78, 83))
    line(hood + hood[:1], GOLD, 0.006)
    line([(-0.151, -0.84), (-0.11, -0.963), (-0.028, -1.018)], (147, 250, 227), 0.003)
    if view == "front":
        face = [(-0.03, -0.995), (0.079, -0.94), (0.12, -0.80), (0.058, -0.736),
                (-0.075, -0.765), (-0.104, -0.85)]
        polygon(face, (3, 9, 23))
        line(face + face[:1], (229, 193, 126), 0.004)
        line([(-0.13, -0.70), (0.01, -0.60), (0.15, -0.70)], GOLD, 0.004)
        diamond_x, diamond_y = position((0.01, -0.62))
        star(draw, diamond_x, diamond_y, unit * 0.024, (248, 227, 166), 0.45)
    elif view == "profile":
        face = [(0.072, -0.977), (0.155, -0.913), (0.142, -0.857), (0.213, -0.817),
                (0.154, -0.799), (0.151, -0.754), (0.078, -0.724), (0.018, -0.80)]
        polygon(face, (3, 10, 24))
        line([(0.073, -0.977), (0.158, -0.912), (0.143, -0.857)], GOLD, 0.004)
        line([(-0.13, -0.70), (0.05, -0.62), (0.15, -0.70)], (160, 148, 111), 0.004)
    else:
        line([(-0.026, -1.018), (-0.067, -0.83), (-0.035, -0.728)], (56, 105, 105), 0.004)
        line([(-0.13, -0.715), (0.01, -0.65), (0.14, -0.715)], GOLD, 0.003)
        diamond_x, diamond_y = position((-0.015, -0.43))
        star(draw, diamond_x, diamond_y, unit * 0.025, (157, 160, 126), 0.35)
        for offset in (-1, 1):
            tiny_x, tiny_y = position((-0.015 + offset * 0.047, -0.40))
            star(draw, tiny_x, tiny_y, unit * 0.009, (130, 150, 128))
    staff_tip = (0.35, -1.43) if raised else (0.32, -1.17)
    staff_bottom = (0.18, -0.17) if raised else (0.20, 0.035)
    line([staff_bottom, staff_tip], (84, 72, 64), 0.016)
    line([staff_bottom, staff_tip], GOLD, 0.007)
    line([(staff_bottom[0] - 0.005, staff_bottom[1]), (staff_tip[0] - 0.005, staff_tip[1])], (214, 255, 233), 0.002)
    if raised:
        polygon([(0.12, -0.72), (0.22, -0.83), (0.29, -1.01), (0.37, -0.98),
                 (0.31, -0.73), (0.20, -0.55)], (22, 59, 67))
        line([(0.19, -0.72), (0.30, -1.00), (0.36, -0.98)], GOLD, 0.004)
        polygon([(0.30, -1.01), (0.31, -1.05), (0.36, -1.06), (0.37, -1.01)], (65, 93, 93))
    else:
        polygon([(0.15, -0.70), (0.22, -0.61), (0.29, -0.62), (0.31, -0.55),
                 (0.20, -0.49), (0.13, -0.55)], (22, 59, 67))
        line([(0.20, -0.50), (0.30, -0.55), (0.29, -0.62)], GOLD, 0.004)
        polygon([(0.27, -0.62), (0.28, -0.65), (0.32, -0.64), (0.33, -0.59)], (65, 93, 93))
    tip_x, tip_y = position(staff_tip)
    crown_radius = unit * 0.043
    draw.ellipse((tip_x - crown_radius, tip_y - crown_radius,
                  tip_x + crown_radius, tip_y + crown_radius), outline=GOLD, width=max(1, int(unit * 0.003)))
    star(draw, tip_x, tip_y, unit * 0.075, (255, 226, 167), 0.20)
    star(draw, tip_x, tip_y, unit * 0.052, (243, 255, 244), 0.18)
    if supersample > 1:
        sprite = sprite.resize((int(sprite.width / supersample), int(sprite.height / supersample)), Image.Resampling.LANCZOS)
    return sprite, (origin_x / supersample, origin_y / supersample), (staff_tip[0] * height, staff_tip[1] * height)


def leviathan():
    sprite = Image.new("RGBA", SIZE)
    mask = Image.new("L", SIZE)
    body_points = [(74, 486), (93, 411), (167, 364), (273, 356), (378, 389), (476, 438),
                   (549, 415), (598, 339), (668, 304), (637, 390), (683, 431), (622, 469),
                   (551, 456), (467, 516), (383, 555), (296, 580), (208, 565), (124, 548), (82, 523)]
    silhouette = curved(body_points, 8, closed=True)
    draw = ImageDraw.Draw(sprite)
    draw.polygon(silhouette, fill=(7, 19, 41))
    ImageDraw.Draw(mask).polygon(silhouette, fill=255)
    draw.line(silhouette + silhouette[:1], fill=(105, 220, 220), width=3, joint="curve")
    draw.line(curved([(81, 514), (180, 548), (295, 562), (415, 533), (500, 486)]), fill=(171, 121, 171), width=3)
    draw.polygon(curved([(296, 503), (347, 533), (376, 602), (344, 670), (312, 637), (287, 555)], closed=True),
                 fill=(13, 34, 55))
    draw.line(curved([(300, 515), (327, 562), (344, 652)]), fill=(108, 204, 206), width=2)
    draw.polygon([(346, 382), (366, 305), (406, 399)], fill=(20, 46, 66))
    draw.line([(347, 381), (366, 305), (406, 399)], fill=GOLD, width=2)
    random = np.random.default_rng(889)
    for index in range(460):
        star_x = int(random.integers(65, 685))
        star_y = int(random.integers(350, 580))
        if mask.getpixel((star_x, star_y)):
            color = mix((31, 78, 103), (212, 239, 237), float(random.uniform(0.1, 0.8)))
            draw.ellipse((star_x, star_y, star_x + 1, star_y + 1), fill=color)
    constellation = [(214, 421), (284, 397), (342, 431), (400, 453), (459, 478)]
    draw.line(constellation, fill=(70, 124, 144), width=1)
    for star_x, star_y in constellation:
        star(draw, star_x, star_y, 5, (223, 232, 211))
    for index in range(4):
        draw.line(curved([(99, 504 + index * 9), (145, 517 + index * 8), (217, 515 + index * 7)]),
                  fill=(68, 111, 128), width=1)
    draw.ellipse((147, 444, 171, 456), fill=(234, 215, 148))
    draw.ellipse((154, 445, 162, 455), fill=(246, 255, 236))
    draw.line(curved([(149, 450), (122, 452), (100, 463)]), fill=GOLD, width=2)
    for index in range(3):
        draw.line(curved([(88, 518 + index * 5), (60, 550 + index * 10), (32, 568 + index * 16)]),
                  fill=(87, 145, 161), width=2)
    return sprite


def tracked_text(draw, text, font, center_x, top, spacing, fill):
    lengths = [draw.textlength(letter, font=font) for letter in text]
    cursor = center_x - (sum(lengths) + spacing * (len(text) - 1)) / 2
    for letter, length in zip(text, lengths):
        draw.text((cursor, top), letter, font=font, fill=fill, anchor="lt")
        cursor += length + spacing


def title_overlay():
    mask = Image.new("L", SIZE)
    draw = ImageDraw.Draw(mask)
    font = ImageFont.truetype(str(FONT_ROOT / "DejaVuSerif.ttf"), 69)
    tracked_text(draw, "ASTRAL AGE", font, 360, 1134, 3, 255)
    mask = mask.filter(ImageFilter.MaxFilter(3))
    pixels = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    stops = [1133, 1145, 1157, 1164, 1167, 1170, 1184, 1200]
    colors = [(243, 251, 255), (194, 222, 239), (112, 144, 180), (77, 94, 135),
              (247, 255, 245), (247, 223, 190), (165, 119, 155), (96, 86, 143)]
    for channel in range(3):
        column = np.interp(np.arange(HEIGHT), stops, [color[channel] for color in colors])
        pixels[:, :, channel] = column[:, None].astype(np.uint8)
    pixels[:, :, 3] = np.asarray(mask)
    overlay = Image.fromarray(pixels)
    draw = ImageDraw.Draw(overlay)
    for scanline in range(1135, 1190, 3):
        line_mask = Image.new("L", SIZE)
        ImageDraw.Draw(line_mask).line([(0, scanline), (720, scanline)], fill=45)
        alpha = ImageChops.multiply(line_mask, mask)
        darkness = Image.new("RGBA", SIZE, (8, 15, 42, 0))
        darkness.putalpha(alpha)
        overlay = Image.alpha_composite(overlay, darkness)
    draw = ImageDraw.Draw(overlay)
    draw.line([(100, 1210), (284, 1210)], fill=(167, 161, 151, 220), width=1)
    draw.line([(436, 1210), (620, 1210)], fill=(167, 161, 151, 220), width=1)
    star(draw, 360, 1210, 9, GOLD)
    small_font = ImageFont.truetype(str(FONT_ROOT / "DejaVuSans.ttf"), 12)
    tracked_text(draw, "THE STARBEARER'S PASSAGE", small_font, 360, 1238, 3, (204, 219, 224, 255))
    return overlay


class Film:
    def __init__(self):
        self.scenes = []
        for shot in range(8):
            print(f"Preparing tableau {shot + 1}/8", flush=True)
            self.scenes.append(build_scene(shot))
        designs = [(430, "back", False), (367, "back", False), (1100, "profile", False),
                   (380, "back", True), (330, "back", False), (265, "back", True),
                   (400, "back", False), (493, "front", True)]
        self.travellers = [traveller(*design) for design in designs]
        self.creature = leviathan()
        self.title = title_overlay()
        random = np.random.default_rng(321)
        self.motes = random.random((90, 4))
        coord_y, coord_x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
        distance = ((coord_x - 360) / 480) ** 2 + ((coord_y - 610) / 850) ** 2
        vignette = np.clip(1 - distance * 0.18, 0.53, 1)
        self.vignette = Image.fromarray((vignette * 255).astype(np.uint8)).convert("RGB")
        self.grain = [Image.fromarray(np.clip(random.normal(128, 1.6, (HEIGHT, WIDTH)), 120, 136)
                                     .astype(np.uint8)).convert("RGB") for index in range(6)]

    def put_traveller(self, image, emission, shot, center_x, foot_y, local):
        sprite, origin, star_offset = self.travellers[shot]
        image.paste(sprite, (int(center_x - origin[0]), int(foot_y - origin[1])), sprite)
        star_x, star_y = center_x + star_offset[0], foot_y + star_offset[1]
        pulse = 0.82 + 0.18 * math.sin(local * 1.9)
        radius = 17 + 7 * pulse
        glow = ImageDraw.Draw(emission)
        glow.ellipse((star_x - radius, star_y - radius, star_x + radius, star_y + radius), fill=(213, 192, 136))
        glow.line([(star_x - 64 * pulse, star_y), (star_x + 64 * pulse, star_y)], fill=(82, 121, 115), width=3)
        draw = ImageDraw.Draw(image)
        star(draw, star_x, star_y, 23 + pulse * 7, (255, 251, 217))
        draw.line([(star_x - 45, star_y), (star_x + 45, star_y)], fill=(195, 240, 229), width=1)
        return star_x, star_y

    def render_scene(self, shot, local):
        image = self.scenes[shot].copy()
        emission = Image.new("RGB", SIZE)
        draw = ImageDraw.Draw(image)
        glow = ImageDraw.Draw(emission)
        progress = smoothstep(local / 5)
        turn = local * 0.055
        if shot == 0:
            sigil(image, emission, 360, 460, 249, turn, 1.30)
            self.put_traveller(image, emission, shot, 327, 1113, local)
        elif shot == 1:
            sigil(image, emission, 350, 423, 77, -turn, 0.35)
            bob = math.sin(local * 3.3) * 2.5
            self.put_traveller(image, emission, shot, 350 + progress * 10, 1158 - progress * 22 + bob, local)
        elif shot == 2:
            sigil(image, emission, 340, 511, 266, turn * 1.15)
            sigil(image, emission, 340, 511, 293, -turn * 0.35, color=(145, 170, 183))
            self.put_traveller(image, emission, shot, 318, 1608, local)
            for index in range(30):
                angle = local * 0.3 + index * 0.71
                radius = 130 + index * 6
                star_x = 350 + math.cos(angle) * radius
                star_y = 520 + math.sin(angle) * radius * 1.13
                star(draw, star_x, star_y, 2 + index % 3, GOLD)
                glow.ellipse((star_x - 3, star_y - 3, star_x + 3, star_y + 3), fill=GOLD)
        elif shot == 3:
            sigil(image, emission, 360, 345, 164, -turn, color=GOLD)
            staff_x, staff_y = 351 + 380 * 0.35, 1146 - 380 * 1.43
            glow.line([(staff_x, staff_y), (360, 345)], fill=(111, 215, 197), width=15)
            draw.line([(staff_x, staff_y), (360, 345)], fill=(218, 255, 227), width=3)
            for index in range(7):
                amount = (index / 7 + local * 0.17) % 1
                mote_x = staff_x * (1 - amount) + 360 * amount
                mote_y = staff_y * (1 - amount) + 345 * amount
                star(draw, mote_x, mote_y, 5, GOLD)
            self.put_traveller(image, emission, shot, 351, 1146, local)
        elif shot == 4:
            sigil(image, emission, 359, 815, 205, turn * 0.6, 0.24, (207, 177, 208))
            self.put_traveller(image, emission, shot, 342, 1105 + math.sin(local) * 4, local)
            for index in range(7):
                angle = index * math.tau / 7 + local * 0.15
                spark_x = 360 + math.cos(angle) * 300
                spark_y = 650 + math.sin(angle) * 90
                star(draw, spark_x, spark_y, 6, GOLD)
        elif shot == 5:
            shift_x = int(-16 + progress * 32)
            shift_y = int(math.sin(local * 0.6) * 10)
            image.paste(self.creature, (shift_x, shift_y), self.creature)
            glow.ellipse((132 + shift_x, 428 + shift_y, 181 + shift_x, 474 + shift_y), fill=(162, 220, 167))
            self.put_traveller(image, emission, shot, 350, 1200, local)
            for index in range(35):
                angle = index * 0.19 + local * 0.06
                radius = 80 + index * 10
                mote_x = 365 + math.cos(angle) * radius
                mote_y = 461 + math.sin(angle) * radius * 0.83
                star(draw, mote_x, mote_y, 2.0 + (index % 4), (144, 212, 221))
        elif shot == 6:
            sigil(image, emission, 360, 644, 150, -turn * 1.2, 1.65)
            sigil(image, emission, 360, 195, 70, turn, 0.35)
            self.put_traveller(image, emission, shot, 345 + progress * 13, 1170 - progress * 28, local)
            star(draw, 360, 488, 21 + 3 * math.sin(local), (254, 244, 211))
            glow.ellipse((340, 468, 380, 508), fill=GOLD)
        else:
            sigil(image, emission, 360, 495, 251, turn, 1.28)
            staff_x, staff_y = self.put_traveller(image, emission, shot, 348, 1102, local)
            for index in range(12):
                angle = index * math.tau / 12 + 0.10
                inner = 32 + 8 * math.sin(local)
                outer = 75 + (index % 3) * 22 + 10 * math.sin(local * 1.3)
                points = [(staff_x + math.cos(angle) * inner, staff_y + math.sin(angle) * inner),
                          (staff_x + math.cos(angle) * outer, staff_y + math.sin(angle) * outer)]
                draw.line(points, fill=(231, 237, 203), width=2)
                glow.line(points, fill=(127, 153, 127), width=4)
        for index, values in enumerate(self.motes):
            mote_x = (values[0] * WIDTH + math.sin(local * 0.22 + index) * 7 + local * (values[2] - 0.5) * 5) % WIDTH
            mote_y = (values[1] * HEIGHT - local * (4 + values[3] * 5)) % HEIGHT
            intensity = 0.45 + 0.4 * math.sin(local * 1.2 + index) ** 2
            color = mix((48, 81, 113), CYAN if index % 2 else GOLD, intensity)
            if index % 5 == 0:
                star(draw, mote_x, mote_y, 2.5, color)
            else:
                draw.point((mote_x, mote_y), fill=color)
        image = bloom(image, emission)
        zoom = 1.005 + progress * (0.025 if shot == 2 else 0.042)
        crop_width, crop_height = WIDTH / zoom, HEIGHT / zoom
        left = (WIDTH - crop_width) / 2 + math.sin(local * 0.22) * 2
        top = (HEIGHT - crop_height) * 0.45
        image = image.transform(SIZE, Image.Transform.EXTENT, (left, top, left + crop_width, top + crop_height),
                                Image.Resampling.BICUBIC)
        if shot in (0, 7):
            shade = Image.new("RGBA", SIZE)
            shade_draw = ImageDraw.Draw(shade)
            for row in range(1070, HEIGHT):
                shade_draw.line([(0, row), (WIDTH, row)], fill=(6, 9, 28, int(min(205, (row - 1070) * 1.2))))
            image = Image.alpha_composite(image.convert("RGBA"), shade)
            image = Image.alpha_composite(image, self.title).convert("RGB")
        return image

    def frame(self, frame_index):
        seconds = frame_index / FPS
        shot = min(7, int(seconds / 5))
        cut = round(seconds / 5) * 5
        if 0 < cut < DURATION and abs(seconds - cut) < 0.2:
            before = int(cut / 5) - 1
            first = self.render_scene(before, seconds - before * 5)
            second = self.render_scene(before + 1, seconds - (before + 1) * 5)
            image = Image.blend(first, second, smoothstep((seconds - cut + 0.2) / 0.4))
        else:
            image = self.render_scene(shot, seconds - shot * 5)
        image = ImageChops.multiply(image, self.vignette)
        image = ImageChops.add(image, self.grain[frame_index % len(self.grain)], offset=-128)
        return image


def synthesize_audio(destination):
    sample_count = DURATION * SAMPLE_RATE
    audio = np.zeros((sample_count, 2), dtype=np.float64)
    chords = [
        (55.0, [110.0, 164.8138, 220.0, 261.6256, 329.6276, 493.8833]),
        (43.6535, [130.8128, 174.6141, 220.0, 261.6256, 349.2282, 440.0]),
        (65.4064, [130.8128, 195.9977, 261.6256, 329.6276, 391.9954, 587.3295]),
        (49.0, [146.8324, 195.9977, 246.9417, 293.6648, 391.9954, 440.0]),
        (36.7081, [146.8324, 174.6141, 220.0, 261.6256, 329.6276, 440.0]),
        (43.6535, [130.8128, 174.6141, 220.0, 261.6256, 349.2282, 440.0]),
        (41.2034, [123.4708, 164.8138, 195.9977, 246.9417, 329.6276, 493.8833]),
        (55.0, [110.0, 164.8138, 220.0, 261.6256, 329.6276, 493.8833]),
    ]
    random = np.random.default_rng(4080)
    for chord_index, (bass, frequencies) in enumerate(chords):
        start = int(chord_index * 5 * SAMPLE_RATE)
        length = min(int(7.3 * SAMPLE_RATE), sample_count - start)
        seconds = np.arange(length, dtype=np.float64) / SAMPLE_RATE
        envelope = (1 - np.exp(-seconds / 0.85)) ** 2
        envelope *= np.minimum(1, np.maximum(0, (7.3 - seconds) / 2.3))
        for note_index, frequency in enumerate(frequencies):
            phase = random.uniform(0, math.tau)
            for channel in range(2):
                detune = 1 + (-1 if channel == 0 else 1) * 0.00075
                oscillation = math.tau * frequency * detune * seconds + phase
                pad = np.sin(oscillation + np.sin(seconds * 0.71) * 0.025)
                pad += np.sin(oscillation * 2 + 0.2) * 0.16
                pad += np.sin(oscillation * 3 + 0.4) * 0.045
                tremolo = 0.91 + np.sin(seconds * 0.55 + note_index + channel * 0.6) * 0.09
                audio[start:start + length, channel] += pad * envelope * tremolo * 0.023
        for pulse_index in range(4):
            offset = int((chord_index * 5 + pulse_index * 1.25) * SAMPLE_RATE)
            length = min(int(1.7 * SAMPLE_RATE), sample_count - offset)
            seconds = np.arange(length, dtype=np.float64) / SAMPLE_RATE
            envelope = (1 - np.exp(-seconds * 11)) * np.exp(-seconds * 2.4)
            pulse = np.sin(math.tau * bass * seconds) * envelope * 0.052
            audio[offset:offset + length] += pulse[:, None]
        for bell_index in range(4):
            offset = int((chord_index * 5 + bell_index * 1.25 + 0.38) * SAMPLE_RATE)
            length = min(int(4.2 * SAMPLE_RATE), sample_count - offset)
            seconds = np.arange(length, dtype=np.float64) / SAMPLE_RATE
            frequency = frequencies[[2, 4, 3, 5][bell_index]] * 2
            envelope = (1 - np.exp(-seconds * 36)) * np.exp(-seconds * 1.42)
            bell = np.sin(math.tau * frequency * seconds) * envelope
            bell += np.sin(math.tau * frequency * 2.003 * seconds) * np.exp(-seconds * 3.5) * 0.20
            bell *= 0.035
            pan = 0.5 + 0.3 * math.sin(chord_index + bell_index * 1.3)
            audio[offset:offset + length, 0] += bell * (1 - pan)
            audio[offset:offset + length, 1] += bell * pan
    dry = audio.copy()
    for delay, gain in [(0.375, 0.19), (0.75, 0.12), (1.125, 0.075), (1.50, 0.045)]:
        offset = int(delay * SAMPLE_RATE)
        audio[offset:, 0] += dry[:-offset, 1] * gain
        audio[offset:, 1] += dry[:-offset, 0] * gain
    timeline = np.arange(sample_count, dtype=np.float64) / SAMPLE_RATE
    fade = np.minimum(1, timeline / 1.8) * np.minimum(1, (DURATION - timeline) / 3.0)
    audio *= fade[:, None]
    peak = float(np.max(np.abs(audio)))
    audio *= 0.82 / max(peak, 0.001)
    with wave.open(str(destination), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes((audio * 32767).astype("<i2").tobytes())
    print(f"Original score: {DURATION}s stereo, {SAMPLE_RATE}Hz, peak 0.820", flush=True)


def render_video(film):
    with tempfile.TemporaryDirectory(prefix="astral-age-audio-") as temporary:
        audio_path = Path(temporary) / "starbearer.wav"
        synthesize_audio(audio_path)
        command = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
                   "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "720x1280",
                   "-framerate", str(FPS), "-i", "pipe:0", "-i", str(audio_path),
                   "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-crf", "20",
                   "-preset", "medium", "-pix_fmt", "yuv420p", "-threads", "2",
                   "-c:a", "aac", "-b:a", "128k", "-ar", str(SAMPLE_RATE), "-ac", "2",
                   "-t", str(DURATION), "-movflags", "+faststart", str(ROOT / "video.mp4")]
        started = time.monotonic()
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            for frame_index in range(DURATION * FPS):
                encoder.stdin.write(film.frame(frame_index).tobytes())
                if (frame_index + 1) % 120 == 0:
                    elapsed = time.monotonic() - started
                    print(f"Encoded {frame_index + 1}/960 frames in {elapsed:.1f}s", flush=True)
            encoder.stdin.close()
            result = encoder.wait()
            if result:
                raise RuntimeError(f"FFmpeg exited with status {result}")
        except BaseException:
            encoder.stdin.close()
            encoder.terminate()
            encoder.wait()
            raise
    print(f"Wrote {ROOT / 'video.mp4'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Synthesize ASTRAL AGE, an original eight-tableau cosmic film.")
    parser.add_argument("--preview-dir", type=Path, help="Write eight midpoint PNGs outside the entry, without encoding.")
    options = parser.parse_args()
    if options.preview_dir:
        preview_dir = options.preview_dir.resolve()
        if preview_dir == ROOT or ROOT in preview_dir.parents:
            parser.error("Preview images must be outside the entry repository.")
        preview_dir.mkdir(parents=True, exist_ok=True)
    film = Film()
    if options.preview_dir:
        sheet = Image.new("RGB", (1440, 1280))
        for shot in range(8):
            frame = film.frame(int((shot * 5 + 2.5) * FPS))
            frame.save(preview_dir / f"shot-{shot + 1}.png")
            sheet.paste(frame.resize((360, 640), Image.Resampling.LANCZOS), ((shot % 4) * 360, (shot // 4) * 640))
        sheet.save(preview_dir / "contact.png")
        print(f"Preview sheet: {preview_dir / 'contact.png'}", flush=True)
    else:
        render_video(film)


if __name__ == "__main__":
    main()
