#!/usr/bin/env python3
"""NASA Deep Zoom. Run with the Python from .venv.
  python cr.py h
  python cr.py Orion
  python cr.py --manifest https://example.org/photo/manifest.dzi --name Photo
  python cr.py --output Carina_full.png --workers 6
"""
from __future__ import annotations

import argparse
import math
import struct
import zlib
import re
import sys
import time
from tempfile import NamedTemporaryFile, TemporaryDirectory
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

try:
    import requests
    from PIL import Image, UnidentifiedImageError
except ImportError as exc:
    dependency_error = str(exc)
else:
    dependency_error = None

USER_AGENT = "Mozilla/5.0 (compatible; RomanDZIStitch/1.0; +https://stsci-opo.org/)"


def parse_manifest(url: str, timeout: int = 30) -> tuple[int, int, int, int, str, int]:
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    response.raise_for_status()
    root = ET.fromstring(response.content)

    image_attrs = root.attrib
    size_node = next((node for node in root.iter() if node.tag.rsplit("}", 1)[-1] == "Size"), None)
    if size_node is None:
        raise ValueError("В manifest.dzi не найден элемент Size")

    width = int(size_node.attrib["Width"])
    height = int(size_node.attrib["Height"])
    tile_size = int(image_attrs["TileSize"])
    overlap = int(image_attrs.get("Overlap", "0"))
    image_format = image_attrs.get("Format", "jpg").lower()

    if width <= 0 or height <= 0 or tile_size <= 0:
        raise ValueError("В manifest.dzi указаны некорректные размеры")
    if not re.fullmatch(r"[a-z0-9]+", image_format):
        raise ValueError(f"Неожиданный формат тайлов: {image_format!r}")

    max_level = math.ceil(math.log2(max(width, height))) if max(width, height) > 1 else 0
    return width, height, tile_size, overlap, image_format, max_level


def tile_is_valid(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except (OSError, UnidentifiedImageError):
        return False


def download_tile(args: tuple[int, int, int, str, str, Path, int]) -> tuple[int, int, bool, str | None]:
    x, y, level, extension, base_url, tile_dir, timeout = args
    path = tile_dir / f"{x}_{y}.{extension}"
    if tile_is_valid(path):
        return x, y, False, None

    url = f"{base_url}/{level}/{x}_{y}.{extension}"
    last_error = None
    for attempt in range(5):
        try:
            response = requests.get(
                url,
                headers={"User-Agent": USER_AGENT},
                timeout=(15, timeout),
            )
            response.raise_for_status()
            temp_path = path.with_suffix(path.suffix + ".part")
            temp_path.write_bytes(response.content)
            if not tile_is_valid(temp_path):
                temp_path.unlink(missing_ok=True)
                raise ValueError("сервер вернул файл, который не распознаётся как изображение")
            temp_path.replace(path)
            return x, y, True, None
        except Exception as exc:  # noqa: BLE001 - retry network and decoding failures
            last_error = str(exc)
            time.sleep(min(2 ** attempt, 12))

    return x, y, False, f"{x}_{y}: {last_error}"


LIMIT = 50_000_000
ASPECT = 3456 / 2234
DEFAULT_URL = "https://stsci-opo.org/STScI-01M8T3MQVVB82KNJ2RBHKEM0ND/manifest.dzi"

# https://science.nasa.gov/mission/roman-space-telescope/first-images/
# Stable folder name, NASA title, sourceUrl from the Deep Zoom viewer, aliases.
CATALOG = {
    "Carina": ("Carina Nebula Complex", DEFAULT_URL, ("Киль", "Карина", "Carina Nebula")),
    "LMC": ("Large Magellanic Cloud Core", "https://stsci-opo.org/STScI-01M84PD57MCHYM3B4JF4878WPS/manifest.dzi",
            ("БМО", "Большое Магелланово Облако", "Large Magellanic Cloud")),
    "FornaxA": ("Ghostly Galaxy Fornax A", "https://stsci-opo.org/STScI-01M89HW1PJ88FH3T7X9EATNR95/manifest.dzi",
                ("Fornax", "Печь А", "NGC 1316")),
    "Abell3128": ("Abell 3128 Galaxy Cluster", "https://stsci-opo.org/STScI-01M8G3A09A2C9YBP30DJNDAQNK/manifest.dzi",
                  ("Abell", "Абель 3128", "A3128")),
    "MilkyWay": ("Milky Way Core", "https://stsci-opo.org/STScI-01M8S7KHFSSGZG3Y26GBBRKDS8/manifest.dzi",
                 ("Млечный путь", "Галактический центр", "MW")),
    "Orion": ("Orion Nebula", "https://stsci-opo.org/STScI-01M8PTVR3M16AVNEX6S6D1HV45/manifest.dzi", ("Орион", "M42")),
}


def catalog_key(value):
    return "".join(c for c in value.casefold() if c.isalnum())


def show_catalog():
    print("NASA Roman • Первые снимки Deep Zoom")
    for key, (title, _, aliases) in CATALOG.items():
        print(f"  {key:12} {title}")
    print("\nСкачать: python3 cr.py Orion   •   Справка: python3 cr.py -h")
    print("Проверить ссылки без скачивания тайлов: python3 cr.py --check")


def check_catalog():
    errors = 0
    for key, (_, url, _) in CATALOG.items():
        try:
            w, h, tile, _, _, level = parse_manifest(url, timeout=12)
            count = math.ceil(w/tile) * math.ceil(h/tile)
            print(f"{key:12} {w} × {h}, тайлов {count}, холст {w*h*4/2**30:.1f} ГиБ", flush=True)
        except Exception as exc:
            errors += 1
            print(f"{key}: {exc}", file=sys.stderr)
    return int(bool(errors))


def wallpaper_box(image):
    """Largest centered-on-ties screen rectangle avoiding black mosaic gaps."""
    step = max(1, math.ceil(max(image.size) / 1400))
    preview = image.reduce(step) if step > 1 else image
    gray = preview.convert("L")
    w, h = gray.size
    # Ignore tiny dark details within the photograph.
    from PIL import ImageFilter
    mask = gray.point(lambda v: 255 if v > 5 else 0)
    if min(w, h) > 30:
        mask = mask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    data = mask.tobytes()
    heights = [0] * (w + 1)
    best = (0, -float("inf"))
    box = None
    for y in range(h):
        stack = [-1]
        for x in range(w + 1):
            heights[x] = heights[x] + 1 if x < w and data[y*w+x] else 0
            while len(stack) > 1 and heights[stack[-1]] > heights[x]:
                depth = heights[stack.pop()]
                left = (stack[-1] + 1) * step
                right = min(image.width, x * step)
                top = (y + 1 - depth) * step
                bottom = min(image.height, (y + 1) * step)
                size = min(bottom - top, (right - left) / ASPECT)
                if size < best[0]:
                    continue
                cx = min(right - size*ASPECT/2, max(left + size*ASPECT/2, image.width/2))
                cy = min(bottom - size/2, max(top + size/2, image.height/2))
                score = size, -math.hypot(cx-image.width/2, cy-image.height/2)
                if score > best:
                    best, box = score, (cx, cy, size)
            stack.append(x)
    if box is None or best[0] < min(image.height, image.width/ASPECT)*0.3:
        return (0, 0, image.width, image.height)
    cx, cy, size = box
    if step > 1 and mask.getextrema()[0] == 0:
        size -= 4 * step
    return (round(cx-size*ASPECT/2), round(cy-size/2),
            round(cx+size*ASPECT/2), round(cy+size/2))


def save_png(image, path):
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as f:
        temp = Path(f.name)
    try:
        image.save(temp, format="PNG", compress_level=6)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def wallpaper(image, folder, name):
    box = wallpaper_box(image)
    width, height = box[2]-box[0], box[3]-box[1]
    w = min(6400, width)
    with TemporaryDirectory(dir=folder) as scratch:
        temp = Path(scratch) / "screen.png"
        while True:
            h = max(1, round(w * height / width))
            with image.resize((w, h), Image.Resampling.LANCZOS, box=box, reducing_gap=3) as small:
                small.save(temp, compress_level=7)
            size = temp.stat().st_size
            if size <= LIMIT:
                path = folder / f"{name}_wallpaper_{w}.png"
                temp.replace(path)
                print(f"Обои: {path} ({w} × {h}, {size/1e6:.2f} МБ)")
                return path
            w = max(1, int(w * math.sqrt(LIMIT / size) * 0.99))


def paths(args, parser):
    base = Path(__file__).resolve().parent
    if args.output:
        old = Path(args.output).expanduser().resolve()
        name = old.stem.removesuffix("_full")
        base = old.parent
    else:
        url = urlparse(args.manifest).path
        name = args.name or ("Carina" if args.manifest == DEFAULT_URL else
                             (Path(url).parent.name if Path(url).stem == "manifest" else Path(url).stem))
        if args.root:
            base = Path(args.root).expanduser().resolve()
    if not name.strip() or name in (".", "..") or Path(name).name != name or name.startswith("."):
        parser.error("Укажи название фотографии без пути через --name")
    folder = base if args.output and base.name == name else base / name
    tiles = Path(args.tile_dir).expanduser() if args.tile_dir else folder / f"{name}_full_tiles"
    return name, folder, tiles


def png_chunk(stream, tag, data):
    stream.write(struct.pack(">I", len(data)))
    stream.write(tag)
    stream.write(data)
    stream.write(struct.pack(">I", zlib.crc32(data, zlib.crc32(tag))))


def stitch_strips(output, tile_dir, width, height, tile_size, overlap, extension):
    """Write an RGB PNG one tile row at a time. Only the wallpaper uses a reduced copy."""
    columns, rows = math.ceil(width / tile_size), math.ceil(height / tile_size)
    step = 1
    while max(width, height) > 16000 * step and tile_size % (step * 2) == 0:
        step *= 2
    preview = Image.new("RGB", (math.ceil(width / step), math.ceil(height / step)))
    with TemporaryDirectory(dir=output.parent) as scratch:
        temp = Path(scratch) / "full.png"
        with temp.open("wb") as stream:
            stream.write(b"\x89PNG\r\n\x1a\n")
            png_chunk(stream, b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            encoder = zlib.compressobj(3)
            for y in range(rows):
                top = y * tile_size
                bh = min(tile_size, height - top)
                with Image.new("RGB", (width, bh)) as band:
                    for x in range(columns):
                        left = x * tile_size
                        bw = min(tile_size, width - left)
                        sx, sy = min(overlap, left), min(overlap, top)
                        path = tile_dir / f"{x}_{y}.{extension}"
                        with Image.open(path) as tile:
                            if tile.width < sx+bw or tile.height < sy+bh:
                                raise ValueError(f"Неполный тайл {path}")
                            band.paste(tile.convert("RGB").crop((sx, sy, sx+bw, sy+bh)), (left, 0))
                    with band.reduce(step) as reduced:
                        preview.paste(reduced, (0, top // step))
                    raw = memoryview(band.tobytes())
                    stride = width * 3
                    for pos in range(0, len(raw), stride):
                        block = encoder.compress(b"\0") + encoder.compress(raw[pos:pos+stride])
                        if block:
                            png_chunk(stream, b"IDAT", block)
                    del raw
                print(f"  Собрано строк тайлов: {y+1}/{rows}", flush=True)
            png_chunk(stream, b"IDAT", encoder.flush())
            png_chunk(stream, b"IEND", b"")
        temp.replace(output)
    return preview


def main() -> int:
    parser = argparse.ArgumentParser(description="Скачать и склеить тайлы NASA/STScI Deep Zoom",
                                     epilog="Снимки: " + ", ".join(CATALOG))
    parser.add_argument("photo", nargs="?", help="Имя снимка, например Orion. Список: h")
    parser.add_argument("--list", action="store_true", help="Показать каталог без загрузки")
    parser.add_argument("--check", action="store_true", help="Проверить DZI и показать размеры")
    parser.add_argument(
        "--manifest",
        default=None,
        help="URL файла manifest.dzi (по умолчанию: изображение Carina Nebula Complex)",
    )
    names = parser.add_mutually_exclusive_group()
    names.add_argument("--name", help="Название фотографии и папки")
    names.add_argument("--output", help="Старый синтаксис: путь вида /папка/Имя_full.png")
    parser.add_argument("--root", help="Где создавать папки фотографий (по умолчанию рядом со скриптом)")
    parser.add_argument("--workers", type=int, default=6, help="Параллельные загрузки, по умолчанию 6")
    parser.add_argument("--timeout", type=int, default=60, help="Таймаут загрузки одного тайла в секундах")
    parser.add_argument("--tile-dir", default=None, help="Каталог тайлов; по умолчанию создаётся рядом с результатом")
    args = parser.parse_args()

    if args.list or (args.photo or "").casefold() in ("h", "list", "help"):
        show_catalog()
        return 0
    if dependency_error:
        parser.error(f"{dependency_error}. Используй .venv/bin/python cr.py вместо python3 cr.py")
    if args.check:
        return check_catalog()
    if args.photo:
        if args.manifest:
            parser.error("Укажи либо имя из каталога, либо --manifest")
        for key, (title, url, aliases) in CATALOG.items():
            if catalog_key(args.photo) in map(catalog_key, (key, title, *aliases)):
                args.manifest = url
                if not args.name and not args.output:
                    args.name = key
                break
        else:
            parser.error(f"Снимок «{args.photo}» не найден. Доступны: {', '.join(CATALOG)}")
    if args.manifest is None:
        args.manifest = DEFAULT_URL

    if args.output and args.root:
        parser.error("С --output папка уже указана в пути")
    name, folder, tile_dir = paths(args, parser)
    output_path = folder / f"{name}_full.png"
    if args.workers < 1 or args.workers > 24:
        parser.error("--workers должен быть в диапазоне от 1 до 24")

    try:
        width, height, tile_size, overlap, extension, max_level = parse_manifest(args.manifest)
    except Exception as exc:
        print(f"Не удалось прочитать manifest.dzi: {exc}", file=sys.stderr)
        return 1

    # Deep Zoom dimensions at the highest level are the original image dimensions.
    level_width, level_height = width, height
    columns = math.ceil(level_width / tile_size)
    rows = math.ceil(level_height / tile_size)
    total = columns * rows

    folder.mkdir(parents=True, exist_ok=True)
    tile_dir.mkdir(parents=True, exist_ok=True)
    source_file = tile_dir / ".source"
    if source_file.exists() and source_file.read_text() != args.manifest:
        parser.error("Здесь уже другая фотография. Выбери другое имя через --name")
    if not source_file.exists() and any(tile_dir.iterdir()) and args.manifest != DEFAULT_URL and not args.tile_dir:
        parser.error("Источник старых тайлов неизвестен. Выбери новое имя или явно укажи --tile-dir")
    source_file.write_text(args.manifest)
    base_url = args.manifest.split("?")[0].rsplit(".", 1)[0] + "_files"

    print(f"Изображение: {width:,} × {height:,} пикселей ({width * height:,} пикселей)".replace(",", " "))
    print(f"Deep Zoom: уровень {max_level}, тайл {tile_size}px, overlap {overlap}px")
    print(f"Сетка: {columns} × {rows} = {total:,} тайлов".replace(",", " "))
    print(f"Каталог тайлов: {tile_dir.resolve()}")
    print("Загрузка тайлов...")

    jobs = [
        (x, y, max_level, extension, base_url, tile_dir, args.timeout)
        for y in range(rows)
        for x in range(columns)
    ]
    downloaded = 0
    reused = 0
    failures: list[str] = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(download_tile, job) for job in jobs]
        for completed, future in enumerate(as_completed(futures), start=1):
            x, y, was_downloaded, error = future.result()
            if error:
                failures.append(error)
            elif was_downloaded:
                downloaded += 1
            else:
                reused += 1
            if completed % 100 == 0 or completed == total:
                print(f"  {completed}/{total}: скачано {downloaded}, уже было {reused}, ошибок {len(failures)}")

    if failures:
        print("Не удалось получить некоторые тайлы:", file=sys.stderr)
        for error in failures[:30]:
            print(f"  {error}", file=sys.stderr)
        if len(failures) > 30:
            print(f"  ... и ещё {len(failures) - 30}", file=sys.stderr)
        print("Запусти команду ещё раз после устранения проблем: уже скачанные тайлы сохраняются.", file=sys.stderr)
        return 2


    estimated_gib = width * height * 4 / (1024 ** 3)
    if estimated_gib > 7:
        print("Сборка полосами с записью полного PNG на диск...")
        try:
            with stitch_strips(output_path, tile_dir, width, height, tile_size, overlap, extension) as preview:
                print(f"Полное изображение: {output_path}")
                wallpaper(preview, folder, name)
        except Exception as exc:
            print(f"Ошибка при сборке или сохранении: {exc}", file=sys.stderr)
            return 3
        return 0
    print(f"Склейка в памяти (ориентировочно {estimated_gib:.1f} GiB RAM)...")

    try:
        canvas = Image.new("RGB", (width, height))
        for y in range(rows):
            for x in range(columns):
                tile_path = tile_dir / f"{x}_{y}.{extension}"
                with Image.open(tile_path) as source:
                    tile = source.convert("RGB")
                    crop_left = overlap if x > 0 else 0
                    crop_top = overlap if y > 0 else 0
                    crop_right = tile.width - (overlap if x < columns - 1 else 0)
                    crop_bottom = tile.height - (overlap if y < rows - 1 else 0)
                    core = tile.crop((crop_left, crop_top, crop_right, crop_bottom))
                    canvas.paste(core, (x * tile_size, y * tile_size))
            print(f"  Собрано строк тайлов: {y + 1}/{rows}")

        save_png(canvas, output_path)
        print(f"Полное изображение: {output_path}")
        wallpaper(canvas, folder, name)
        canvas.close()
    except Exception as exc:  # noqa: BLE001
        print(f"Ошибка при сборке или сохранении: {exc}", file=sys.stderr)
        return 3

    print(f"Готово: {output_path}")
    print(f"Размер файла: {output_path.stat().st_size / (1024 ** 3):.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
