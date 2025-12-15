#!/usr/bin/env python3
import argparse
import os
import re
import time
import shutil


def parse_epoch_from_log(log_path: str) -> int:
    if not os.path.exists(log_path):
        return -1
    cur = -1
    try:
        with open(log_path, 'r') as f:
            for line in f:
                # heuristic: look for 'epoch' followed by number
                m = re.search(r"epoch\s*(\d+)", line, re.IGNORECASE)
                if m:
                    cur = max(cur, int(m.group(1)))
    except Exception:
        pass
    return cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True, help='trainer output fold dir, e.g., .../fold_0')
    ap.add_argument('--milestones', default='30,50,80,150', help='comma separated epoch numbers')
    ap.add_argument('--interval', type=float, default=30.0, help='polling seconds')
    args = ap.parse_args()

    milestones = sorted({int(x) for x in args.milestones.split(',') if x.strip()})
    pending = set(milestones)
    log_path = None
    # try discover a training_log_*.txt in run_dir
    for fn in os.listdir(args.run_dir):
        if fn.startswith('training_log_') and fn.endswith('.txt'):
            log_path = os.path.join(args.run_dir, fn)
            break

    latest_ckpt = os.path.join(args.run_dir, 'checkpoint_latest.pth')
    if log_path is None:
        print('WARNING: training log not found, will only watch checkpoint timestamp.')

    last_seen_epoch = -1
    while pending:
        if log_path:
            cur_epoch = parse_epoch_from_log(log_path)
        else:
            cur_epoch = last_seen_epoch
        # copy for all milestones reached
        for m in sorted(list(pending)):
            if cur_epoch >= m and os.path.exists(latest_ckpt):
                dst = os.path.join(args.run_dir, f'checkpoint_epoch{m:03d}.pth')
                try:
                    shutil.copy2(latest_ckpt, dst)
                    print(f'Saved milestone checkpoint: {dst}')
                    pending.remove(m)
                except Exception as e:
                    print(f'Copy failed for epoch {m}: {e}')
        last_seen_epoch = max(last_seen_epoch, cur_epoch)
        time.sleep(args.interval)


if __name__ == '__main__':
    main()


