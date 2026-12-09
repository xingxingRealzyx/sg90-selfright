"""Rank PPO checkpoints on held-out source-solver episodes before Bullet transfer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import CASES, evaluate_trial
from shared import load_policy


def score(path, seed, n):
    policy=load_policy(path)
    counts={}
    for case in CASES:
        counts[case]=0
        for i in range(n):
            result,_=evaluate_trial(HERE/'train.xml',policy,case,seed+i,6.,False)
            if result['outcome']=='success':
                counts[case]+=1
    return {'checkpoint':str(path.relative_to(ROOT)), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'counts':counts,'worst_case':min(counts.values()),'total':sum(counts.values())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directories',type=Path,nargs='+');p.add_argument('--seed',type=int,default=78120)
    p.add_argument('--trials',type=int,default=4);p.add_argument('--workers',type=int,default=5)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    inputs=sorted(p.resolve() for directory in args.directories for p in directory.glob('actor_*.npz'))
    if not inputs: raise ValueError('No checkpoints')
    with ProcessPoolExecutor(args.workers) as pool:
        scores=list(pool.map(partial(score,seed=args.seed,n=args.trials),inputs))
    scores.sort(key=lambda r:(r['total'],r['worst_case'],int(Path(r['checkpoint']).stem.split('_')[-1])),reverse=True)
    results={'source':'MuJoCo native, using identical CAD collision meshes and mass properties to mjlab',
             'selection_seed_start':args.seed,'trials_per_case':args.trials,
             'rule':'Most successes over 8 source scenarios, then highest worst-case count, then latest PPO iteration.',
             'candidates':scores}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,indent=2)+'\n')
    print([(r['checkpoint'],r['total'],r['worst_case']) for r in scores])

if __name__=='__main__': main()
