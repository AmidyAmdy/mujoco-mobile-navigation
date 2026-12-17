import argparse
import csv
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from mobile_navigation.simulation.scene import load, cell
from mobile_navigation.simulation.metrics import trial
from mobile_navigation.astar import astar


def jobs(n, seed, *, modes=('field', 'astar')):
    rng = random.Random(seed)
    for name in ('easy', 'medium', 'deadend'):
        grid = load(name)[3].tolist()
        for i in range(1, n+1):
            for _ in range(1000):
                def draw(a,b):
                    return round(rng.uniform(a,b), 3)
                if name == 'deadend':
                    # Вход в тупик на x = -0.55 м. Вся модель стартует за этой линией.
                    start = (draw(-.35, .10), draw(-.15, .15))
                    goal = (draw(1.3,2.5), draw(-.45,.45))
                else:
                    start = (draw(-2.5,-1.6), draw(-2.4,2.4))
                    goal = (draw(1.5,2.5), draw(-2.4,2.4))
                if math.dist(start, goal) >= 2 and astar(grid,cell(start),cell(goal)):
                    break
            else:
                raise RuntimeError(name)
            yaw = rng.randint(-180,179)
            for mode in modes:
                yield name, i, start, goal, yaw, mode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--out', type=Path, default=Path('results/latest'))
    parser.add_argument(
        '--include-strong-field', action='store_true', help='Add the stronger potential-field mode'
    )
    args = parser.parse_args()
    if args.count < 1:
        parser.error('count must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    modes = ('field', 'astar', 'field-strong') if args.include_strong_field else ('field', 'astar')
    tasks = list(jobs(args.count, args.seed, modes=modes))
    (args.out/'jobs.json').write_text(json.dumps(tasks,indent=1))
    with ProcessPoolExecutor(args.workers) as pool, (args.out/'metrics.csv').open(
            'w',newline='',encoding='utf-8-sig') as file:
        for i,(r, trace) in enumerate(pool.map(trial, tasks)):
            if not i:
                writer = csv.DictWriter(file,fieldnames=r.keys())
                writer.writeheader()
            writer.writerow(r)
            file.flush()
            (args.out/f"{r['scene']}_{r['case']}_{r['mode']}.json").write_text(json.dumps(trace))
            print(i+1, r['scene'], r['mode'], r['status'], flush=True)
    from .report import build
    build(args.out)


if __name__ == '__main__':
    main()
