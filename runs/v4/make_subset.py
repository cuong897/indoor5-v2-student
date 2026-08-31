"""Cut a tiny train/val split so the training loop can be smoke-tested in minutes.

Only for exercising the plumbing (preflight, history.csv, the guard, the
checkpoint writes). The mAP it produces is meaningless.

Run:  python runs/v4/make_subset.py --n_train 240 --n_val 120
"""
import argparse
import json
import os
import random


def cut(src, dst, n, seed):
    with open(src, 'r', encoding='utf-8') as f:
        data = json.load(f)
    images = data.get('images', [])
    random.Random(seed).shuffle(images)
    images = images[:n]
    keep = {img['id'] for img in images}
    out = dict(data)
    out['images'] = images
    out['annotations'] = [a for a in data.get('annotations', []) if a['image_id'] in keep]
    with open(dst, 'w', encoding='utf-8') as f:
        json.dump(out, f)
    print('%s -> %s  (%d images, %d boxes)' % (src, dst, len(images), len(out['annotations'])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n_train', type=int, default=240)
    p.add_argument('--n_val', type=int, default=120)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_dir', default='./runs/v4/subset')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cut('./public/annotations/train.json', os.path.join(args.out_dir, 'train.json'),
        args.n_train, args.seed)
    cut('./public/annotations/val.json', os.path.join(args.out_dir, 'val.json'),
        args.n_val, args.seed)


if __name__ == '__main__':
    main()
