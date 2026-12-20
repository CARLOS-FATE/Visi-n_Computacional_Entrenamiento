# split_by_original.py
"""
Rehace la partición train/valid/test agrupando por foto original.

Problema que corrige (export v3 de Roboflow):
  * Roboflow nombra cada imagen como <original>.rf.<hash>.jpg y en train hay
    3 versiones aumentadas de cada foto. 7 imágenes de valid/test son copias
    idénticas de imágenes de train, así que la validación medía memoria.
  * data.yaml declaraba nc: 5, pero el export tiene 6 clases: la 0
    ('Zapatos_de_seguridad') y la 5 ('zapatos_de_seguridad') son la misma.
    Ultralytics descarta entera toda imagen con clase >= nc, por lo que la
    mitad de train (78 de 147) y 3 de 11 imágenes de valid no se usaban.

Qué hace:
  1. Agrupa todas las imágenes de dataset/{train,valid,test} por foto original
     (texto antes de '.rf.') y quita las copias exactas (mismo MD5).
  2. Reparte los originales en train/valid/test (por defecto 70/15/15) con una
     semilla fija, buscando que valid y test tengan casco, chaleco y zapatos.
  3. Train recibe todas las versiones aumentadas de sus originales; valid y
     test reciben una sola versión por original, para no contar tres veces la
     misma foto.
  4. Reescribe la clase 5 como 0 y escribe data_grouped.yaml con nc: 5.

No modifica dataset/: escribe en dataset_grouped/.

Uso:
    python split_by_original.py            # crea dataset_grouped/ y data_grouped.yaml
    python split_by_original.py --dry-run  # solo muestra el reparto
"""
import argparse
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / 'dataset'
DST = HERE / 'dataset_grouped'
YAML_OUT = HERE / 'data_grouped.yaml'
SPLITS = ('train', 'valid', 'test')
NAMES = ['zapatos_de_seguridad', 'casco', 'chaleco', 'guantes', 'trabajador']
CLASS_REMAP = {5: 0}  # 'zapatos_de_seguridad' duplicado -> 'Zapatos_de_seguridad'
MUST_HAVE_IN_EVAL = {0, 1, 2}  # zapatos, casco, chaleco


def original_name(path):
    return path.name.split('.rf.')[0]


def read_labels(label_path):
    rows = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if parts:
                cls = int(parts[0])
                rows.append([str(CLASS_REMAP.get(cls, cls))] + parts[1:])
    return rows


def collect():
    """Devuelve {original: [(img_path, label_path), ...]} sin copias exactas."""
    groups = defaultdict(list)
    seen = set()
    duplicates = 0
    for split in SPLITS:
        for img in sorted((SRC / split / 'images').iterdir()):
            digest = hashlib.md5(img.read_bytes()).hexdigest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            label = SRC / split / 'labels' / (img.stem + '.txt')
            groups[original_name(img)].append((img, label))
    return groups, duplicates


def classes_of(versions):
    return {int(r[0]) for _, lbl in versions for r in read_labels(lbl)}


def split_originals(groups, ratios, seed, max_tries=1000):
    names = sorted(groups)
    n_valid = max(1, round(len(names) * ratios[1]))
    n_test = max(1, round(len(names) * ratios[2]))
    for attempt in range(max_tries):
        rng = random.Random(seed + attempt)
        shuffled = names[:]
        rng.shuffle(shuffled)
        valid = shuffled[:n_valid]
        test = shuffled[n_valid:n_valid + n_test]
        train = shuffled[n_valid + n_test:]
        ok = all(
            MUST_HAVE_IN_EVAL <= set().union(*(classes_of(groups[o]) for o in part))
            for part in (valid, test)
        )
        if ok:
            return {'train': train, 'valid': valid, 'test': test}, seed + attempt
    raise RuntimeError('No se encontró un reparto con todas las clases en valid y test')


def write(parts, groups):
    if DST.exists():
        shutil.rmtree(DST)
    counts = {}
    for split, originals in parts.items():
        (DST / split / 'images').mkdir(parents=True)
        (DST / split / 'labels').mkdir(parents=True)
        n = 0
        for orig in originals:
            versions = sorted(groups[orig], key=lambda v: v[0].name)
            if split != 'train':
                versions = versions[:1]
            for img, lbl in versions:
                shutil.copy2(img, DST / split / 'images' / img.name)
                rows = read_labels(lbl)
                (DST / split / 'labels' / (img.stem + '.txt')).write_text(
                    ''.join(' '.join(r) + '\n' for r in rows))
                n += 1
        counts[split] = n
    YAML_OUT.write_text(
        '# Generado por split_by_original.py: partición por foto original, sin fugas.\n'
        f'path: {DST.as_posix()}\n'
        'train: train/images\nval: valid/images\ntest: test/images\n\n'
        f'nc: {len(NAMES)}\nnames: {NAMES}\n',
        encoding='utf-8')
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--valid', type=float, default=0.15)
    ap.add_argument('--test', type=float, default=0.15)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    groups, duplicates = collect()
    total_imgs = sum(len(v) for v in groups.values())
    print(f'Fotos originales: {len(groups)} | imágenes únicas: {total_imgs} '
          f'| copias exactas quitadas: {duplicates}')

    ratios = (1 - args.valid - args.test, args.valid, args.test)
    parts, used_seed = split_originals(groups, ratios, args.seed)
    for split in SPLITS:
        cls = set().union(*(classes_of(groups[o]) for o in parts[split]))
        print(f'  {split}: {len(parts[split])} originales | clases: '
              f'{sorted(NAMES[c] for c in cls)}')
    print(f'Semilla usada: {used_seed}')

    leaks = set(parts['train']) & (set(parts['valid']) | set(parts['test']))
    assert not leaks, leaks

    if args.dry_run:
        return
    counts = write(parts, groups)
    print(f'Imágenes escritas: {counts}')
    print(f'Dataset en {DST}\nConfiguración en {YAML_OUT}')


if __name__ == '__main__':
    main()
